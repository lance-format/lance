// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Fold producer markers and member facts in bounded spill order.
use super::super::external_merge::{Entry, GUARDED, LIVE, PayloadMerge, VERIFIED};
use super::*;

/// Reduce one complete, unordered partition. Pass the scheduled partition even
/// for empty input so a lost partition can be distinguished from an empty one.
/// No output is returned before the input is verified. Drain through the final
/// [`CleanupMergeOutput::Complete`] and discard partial output on error.
pub fn merge_partition<'a>(
    header: &'a CleanupPlanHeader,
    summary: &'a CleanupScanSummary,
    partition: u32,
    merge_config: PayloadMergeConfig,
    mut records: BoxStream<'a, Result<CleanupRecord>>,
) -> BoxStream<'a, Result<CleanupMergeOutput>> {
    stream::once(async move {
        summary.validate(header)?;
        merge_config.validate()?;
        let mut merge = PayloadMerge::default();
        merge.config = merge_config;
        if partition >= header.partitions().get() {
            return Err(Error::invalid_input("Unknown cleanup partition"));
        }
        let mut fingerprint = Fingerprint::default();
        while let Some(record) = records.try_next().await? {
            let Some(part) = record.partition(header)? else {
                return Err(Error::invalid_input(
                    "Unexpected scan control in cleanup partition",
                ));
            };
            if part != partition {
                return Err(Error::invalid_input("Wrong cleanup partition"));
            }
            let Body::Fact(fact) = record.body else {
                return Err(Error::invalid_input("Missing cleanup fact"));
            };
            fingerprint.add(&fact)?;
            let owner = header.owner(record.owner)?;
            let safety = &summary.owners[&record.owner];
            if let Some(modified) = fact.modified
                && !owner.delete_unverified
                && CleanupInspection::listing_unmodified_since(
                    safety.earliest_retained,
                    safety.latest_deleted,
                )
                .is_some_and(|cutoff| modified > cutoff.max(owner.verification_threshold))
            {
                continue;
            }
            // Member identity is independent of the path spelling used by a
            // particular store. The listed object supplies the deletion path.
            let suffix = match &fact.member {
                Member::Group => "0".to_owned(),
                Member::Sidecars => "1".to_owned(),
                Member::File(_) => {
                    format!("2{}", serde_json::to_string(&(&fact.member, &fact.path))?)
                }
                _ => format!("2{}", serde_json::to_string(&(&fact.member, ""))?),
            };
            let entry = Entry {
                key: format!("{}\0{}", fact.group, suffix),
                path: Path::parse(fact.path)?,
                flags: fact.flags,
                size: fact.size,
            };
            merge.push_grouped(entry, Some(&fact.group)).await?;
        }
        if summary
            .partitions
            .get(&partition)
            .cloned()
            .unwrap_or_default()
            != fingerprint
        {
            return Err(Error::invalid_input(
                "Incomplete or replayed cleanup partition",
            ));
        }
        let (_, entries) = merge.entries().await?;
        let receipt = CleanupMergeSummary {
            plan: header.id,
            partition,
            stages: Default::default(),
        };
        let state = (entries, Group::default(), Some(receipt));
        Ok::<_, Error>(
            stream::try_unfold(state, move |(mut entries, mut group, receipt)| async move {
                let Some(mut receipt) = receipt else {
                    return Ok(None);
                };
                while let Some(entry) = entries.try_next().await? {
                    if let Some(record) = group.reduce(header, summary, partition, entry)? {
                        receipt.stages[record.stage as usize].add_bytes(&record.encode()?)?;
                        return Ok(Some((
                            CleanupMergeOutput::Delete(record),
                            (entries, group, Some(receipt)),
                        )));
                    }
                }
                Ok(Some((
                    CleanupMergeOutput::Complete(receipt),
                    (entries, group, None),
                )))
            })
            .boxed(),
        )
    })
    .try_flatten()
    .boxed()
}

#[derive(Default)]
struct Group {
    key: String,
    flags: u8,
    sidecars: u8,
}
impl Group {
    fn reduce(
        &mut self,
        header: &CleanupPlanHeader,
        summary: &CleanupScanSummary,
        partition: u32,
        mut entry: Entry,
    ) -> Result<Option<CleanupDeleteRecord>> {
        let invalid = || Error::invalid_input("Malformed cleanup merge key");
        let (key, suffix) = entry.key.split_once('\0').ok_or_else(invalid)?;
        if key != self.key {
            self.key = key.to_owned();
            self.flags = 0;
            self.sidecars = 0;
        }
        match suffix {
            "0" => {
                self.flags = entry.flags & (LIVE | VERIFIED);
                return Ok(None);
            }
            "1" => {
                self.sidecars = entry.flags & (LIVE | VERIFIED);
                return Ok(None);
            }
            _ => {}
        }
        let owner = Uuid::parse_str(key.get(..32).ok_or_else(invalid)?).map_err(|_| invalid())?;
        let domain = key.as_bytes().get(32).ok_or_else(invalid)?;
        let safety = summary.owners.get(&owner).ok_or_else(invalid)?;
        let (member, _): (Member, String) =
            serde_json::from_str(suffix.strip_prefix('2').ok_or_else(invalid)?)?;
        let (stage, kind, manifest) = match member {
            Member::Payload(_) => {
                entry.flags |= self.sidecars;
                (DeleteStage::Payloads, CleanupFileKind::Data, None)
            }
            Member::File(kind) => (DeleteStage::DescriptorsAndAux, kind, None),
            Member::Manifest(info) => (
                DeleteStage::Manifests,
                CleanupFileKind::Manifest,
                Some(info),
            ),
            _ => return Err(invalid()),
        };
        if safety.vetoes(*domain, stage) {
            return Ok(None);
        }
        if safety.skip_mem_wal_blobs_orphan_gc
            && stage == DeleteStage::DescriptorsAndAux
            && *domain == b't'
            && let Ok(base) = Path::parse(&header.owner(owner)?.base)
            && entry.path.prefix_matches(&base.join("_blobs"))
        {
            return Ok(None);
        }
        entry.flags |= self.flags;
        if safety.skip_mem_wal_blobs_orphan_gc && *domain == b'p' && stage == DeleteStage::Payloads
        {
            entry.flags |= GUARDED;
        }
        let Some(file) = entry.candidate() else {
            return Ok(None);
        };
        Ok(Some(CleanupDeleteRecord {
            plan: header.id,
            partition,
            owner,
            stage,
            kind,
            manifest,
            path: file.path.to_string(),
            size: file.size_bytes,
            unverified: file.unverified,
        }))
    }
}
impl Safety {
    pub(super) fn vetoes(&self, domain: u8, stage: DeleteStage) -> bool {
        (self.skip_fri && domain == b'r')
            || (self.skip_local && matches!(domain, b'd' | b'p'))
            || (self.skip_descriptors && domain == b'd' && stage == DeleteStage::DescriptorsAndAux)
            || (self.unresolved && stage == DeleteStage::Payloads)
    }
}
