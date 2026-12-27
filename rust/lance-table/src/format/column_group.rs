// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Column-group definitions (complete column-group layout, unstable).
//!
//! A [`ColumnGroupDefinition`] is the single authority for a group's identity
//! (`group_id`, optional `name`/`version`), members (`field_ids`) and data base
//! (`base_id`). [`ColumnManifestRef`](super::ColumnManifestRef) is only a
//! storage pointer to the group's immutable manifest; it carries neither
//! members nor base.
//!
//! This module holds the format plus the pure validation/allocation helpers for
//! definitions, references and the group-id high-water mark. The manifest-level
//! persistence and write paths (publish split, reassembly) live in
//! [`super::column_manifest`] and [`super::manifest`]; the layout feature flags
//! live in [`crate::feature_flags`].

use std::collections::{HashMap, HashSet};

use lance_core::datatypes::Schema;
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result};

use crate::format::{ColumnManifestRef, Manifest, pb};

/// Authoritative definition of one column group in the column-group layout.
///
/// `Default` is the empty anonymous definition with group id 0; it has no
/// members and is not a valid definition until `field_ids` is set.
#[derive(Debug, Clone, Default, PartialEq, Eq, DeepSizeOf)]
pub struct ColumnGroupDefinition {
    /// Allocator-assigned group id, unique within the dataset. Zero is a valid
    /// id; ids are never reused and need not equal the smallest member field id.
    pub group_id: u32,
    /// Group name; empty together with `version` for an anonymous group.
    pub name: String,
    /// Group version; empty together with `name` for an anonymous group.
    pub version: String,
    /// Top-level field ids owned by this group. Non-empty and distinct.
    pub field_ids: Vec<i32>,
    /// Base path holding the group's data files and its group manifest. `None`
    /// means the dataset root.
    pub base_id: Option<u32>,
}

impl ColumnGroupDefinition {
    /// A definition of an anonymous group whose data lives at the dataset root.
    pub fn anonymous(group_id: u32, field_ids: Vec<i32>) -> Self {
        Self {
            group_id,
            name: String::new(),
            version: String::new(),
            field_ids,
            base_id: None,
        }
    }

    /// A definition of a named group whose data lives at the dataset root.
    pub fn named(
        group_id: u32,
        name: impl Into<String>,
        version: impl Into<String>,
        field_ids: Vec<i32>,
    ) -> Self {
        Self {
            group_id,
            name: name.into(),
            version: version.into(),
            field_ids,
            base_id: None,
        }
    }

    /// Whether this group is anonymous (no name and no version).
    pub fn is_anonymous(&self) -> bool {
        self.name.is_empty() && self.version.is_empty()
    }

    /// Check the invariants one definition must hold wherever it came from.
    ///
    /// These are: at least one member field id, distinct member ids, no
    /// reserved negative field id, and a name/version pair that is either both
    /// empty (anonymous) or both non-empty (named). `group_id` 0 is valid.
    ///
    /// Cross-definition rules (unique ids, disjoint members, unique
    /// `(name, version)`, the group id within the high-water mark, and a
    /// registered `is_dataset_root=false` base) need manifest and schema
    /// context and are checked by the manifest layer.
    pub fn validate(&self) -> Result<()> {
        if self.field_ids.is_empty() {
            return Err(Error::invalid_input(format!(
                "column group {} has no field ids",
                self.group_id
            )));
        }
        if self.name.is_empty() != self.version.is_empty() {
            return Err(Error::invalid_input(format!(
                "column group {} sets name {:?} and version {:?}; an anonymous group leaves both \
                 empty and a named group sets both",
                self.group_id, self.name, self.version
            )));
        }
        let mut seen = HashSet::with_capacity(self.field_ids.len());
        for &field_id in &self.field_ids {
            if field_id < 0 {
                return Err(Error::invalid_input(format!(
                    "column group {} lists field id {field_id}, which is not a user schema field id",
                    self.group_id
                )));
            }
            if !seen.insert(field_id) {
                return Err(Error::invalid_input(format!(
                    "column group {} repeats field id {field_id}",
                    self.group_id
                )));
            }
        }
        Ok(())
    }
}

impl From<&ColumnGroupDefinition> for pb::ColumnGroupDefinition {
    fn from(definition: &ColumnGroupDefinition) -> Self {
        Self {
            group_id: Some(definition.group_id),
            name: definition.name.clone(),
            version: definition.version.clone(),
            field_ids: definition.field_ids.clone(),
            base_id: definition.base_id,
        }
    }
}

impl TryFrom<pb::ColumnGroupDefinition> for ColumnGroupDefinition {
    type Error = Error;

    fn try_from(proto: pb::ColumnGroupDefinition) -> Result<Self> {
        // `group_id` is optional on the wire because zero is a valid id:
        // absence is invalid, not zero.
        let group_id = proto.group_id.ok_or_else(|| {
            Error::corrupt_file_named("manifest", "column group definition does not set group_id")
        })?;
        let definition = Self {
            group_id,
            name: proto.name,
            version: proto.version,
            field_ids: proto.field_ids,
            base_id: proto.base_id,
        };
        definition
            .validate()
            .map_err(|error| Error::corrupt_file_named("manifest", error.to_string()))?;
        Ok(definition)
    }
}

/// The group id the allocator hands out next, given the persisted high-water
/// mark.
///
/// `None` means no group id has been allocated in this lineage yet, so the
/// first allocation is zero. `Some(high_water)` continues at `high_water + 1`;
/// exhausting `u32::MAX` is refused instead of wrapping or reusing an id.
pub fn next_column_group_id(max_column_group_id: Option<u32>) -> Result<u32> {
    match max_column_group_id {
        None => Ok(0),
        Some(high_water) => high_water.checked_add(1).ok_or_else(|| {
            Error::invalid_input(format!(
                "cannot allocate a column-group id: the high-water mark {high_water} is at u32::MAX"
            ))
        }),
    }
}

/// Find a definition by its stable group id.
pub fn group_by_id(
    definitions: &[ColumnGroupDefinition],
    group_id: u32,
) -> Option<&ColumnGroupDefinition> {
    definitions
        .iter()
        .find(|definition| definition.group_id == group_id)
}

/// The high-water mark a manifest needs after accounting for its definitions,
/// references and the mark it inherited.
///
/// The result never decreases: it is the maximum of `previous`, every
/// definition's `group_id` and every reference's `group_id`. `None` means no
/// group id has ever been allocated in this lineage.
pub fn column_group_high_water(
    previous: Option<u32>,
    definitions: &[ColumnGroupDefinition],
    refs: &[ColumnManifestRef],
) -> Option<u32> {
    definitions
        .iter()
        .map(|definition| definition.group_id)
        .chain(refs.iter().map(|reference| reference.group_id))
        .chain(previous)
        .max()
}

/// Validate the invariants shared by every definition in one manifest.
///
/// Each definition must be individually valid, group ids must be unique,
/// members must be disjoint, and non-empty `(name, version)` keys must be
/// unique. Whether the member ids exist in the schema is checked separately by
/// [`validate_definitions_against_schema`], because a sharded root carries no
/// field definitions until the group objects are loaded.
pub fn validate_definitions(definitions: &[ColumnGroupDefinition]) -> Result<()> {
    let mut group_ids = HashSet::with_capacity(definitions.len());
    let mut field_ids = HashSet::new();
    let mut business_keys: HashMap<(String, String), u32> = HashMap::new();
    for definition in definitions {
        definition.validate()?;
        if !group_ids.insert(definition.group_id) {
            return Err(Error::invalid_input(format!(
                "duplicate column group id {}",
                definition.group_id
            )));
        }
        for field_id in &definition.field_ids {
            if !field_ids.insert(*field_id) {
                return Err(Error::invalid_input(format!(
                    "field {field_id} is listed in more than one column group"
                )));
            }
        }
        if !definition.is_anonymous() {
            let key = (definition.name.clone(), definition.version.clone());
            if let Some(existing) = business_keys.insert(key.clone(), definition.group_id) {
                return Err(Error::invalid_input(format!(
                    "column group `{}` version `{}` is used by both group {existing} and group {}; \
                     each named group must be unique",
                    key.0, key.1, definition.group_id
                )));
            }
        }
    }
    Ok(())
}

/// Validate that every definition member is a top-level field of `schema`.
///
/// This needs the complete root schema, so sharded roots and projection-scoped
/// manifests defer it until [`Manifest::reassemble_column_groups`] has rebuilt
/// the schema from the group objects.
pub fn validate_definitions_against_schema(
    schema: &Schema,
    definitions: &[ColumnGroupDefinition],
) -> Result<()> {
    if definitions.is_empty() {
        return Ok(());
    }
    let top_level: HashSet<i32> = schema.fields.iter().map(|field| field.id).collect();
    for definition in definitions {
        definition.validate()?;
        for field_id in &definition.field_ids {
            if !top_level.contains(field_id) {
                return Err(Error::invalid_input(format!(
                    "column group {} lists field {field_id} which is not a top-level schema field",
                    definition.group_id
                )));
            }
        }
    }
    Ok(())
}

/// Validate that definitions and references describe the same groups.
///
/// Definitions are the single authority for group identity, membership and
/// data base. Every definition must have exactly one reference with the same
/// `group_id`, and every reference must belong to a definition. A reference set
/// without definitions is invalid: the refs carry only pointers, so no reader
/// may reconstruct members or a base from them. References must also satisfy
/// [`super::column_manifest::validate_ref_pointers`] (unique ids, safe and
/// distinct paths).
pub fn validate_definitions_and_refs(
    definitions: &[ColumnGroupDefinition],
    refs: &[ColumnManifestRef],
) -> Result<()> {
    if definitions.is_empty() {
        if refs.is_empty() {
            return Ok(());
        }
        return Err(Error::corrupt_file_named(
            "manifest",
            format!(
                "manifest carries {} column-manifest references without column-group \
                 definitions; a column-manifest ref is only a storage pointer",
                refs.len()
            ),
        ));
    }
    validate_definitions(definitions)?;
    crate::format::column_manifest::validate_ref_pointers(refs)?;
    if refs.is_empty() {
        return Err(Error::invalid_input(
            "manifest carries column-group definitions without column-manifest references",
        ));
    }
    if definitions.len() != refs.len() {
        return Err(Error::invalid_input(format!(
            "manifest carries {} column-group definitions but {} column-manifest references; \
             they must be one-to-one",
            definitions.len(),
            refs.len()
        )));
    }
    let ref_ids: HashSet<u32> = refs.iter().map(|reference| reference.group_id).collect();
    for definition in definitions {
        if !ref_ids.contains(&definition.group_id) {
            return Err(Error::invalid_input(format!(
                "column-group definition {} has no column-manifest reference",
                definition.group_id
            )));
        }
    }
    Ok(())
}

/// Validate the persisted high-water mark against the group ids in use.
///
/// Every allocated id must be covered by the mark: when any definition or
/// reference is present the mark must exist and be at least the highest id. A
/// manifest with no definitions and no references (an empty LB, or a plain L0
/// table) may carry an absent mark or a preserved one.
pub fn validate_column_group_high_water(
    max_column_group_id: Option<u32>,
    definitions: &[ColumnGroupDefinition],
    refs: &[ColumnManifestRef],
) -> Result<()> {
    let Some(max_observed) = definitions
        .iter()
        .map(|definition| definition.group_id)
        .chain(refs.iter().map(|reference| reference.group_id))
        .max()
    else {
        return Ok(());
    };
    match max_column_group_id {
        Some(high_water) if high_water < max_observed => Err(Error::invalid_input(format!(
            "column-group high-water mark {high_water} is below the highest group id {max_observed}"
        ))),
        Some(_) => Ok(()),
        None => Err(Error::invalid_input(format!(
            "manifest carries column groups up to group id {max_observed} without a \
             column-group high-water mark"
        ))),
    }
}

/// Refuse a rewrite that lowers or drops the group-id high-water mark.
///
/// The mark is never allowed to decrease, including across deletion, restore,
/// an empty LB and `ResetTable`. `None` means no id has been allocated yet, so
/// a first `Some` (even `Some(0)`) is allowed.
pub fn validate_column_group_high_water_not_decreased(
    previous: Option<u32>,
    current: Option<u32>,
) -> Result<()> {
    match (previous, current) {
        (Some(previous), Some(current)) if current < previous => Err(Error::invalid_input(
            format!("column-group high-water mark decreased from {previous} to {current}"),
        )),
        (Some(previous), None) => Err(Error::invalid_input(format!(
            "column-group high-water mark {previous} was dropped"
        ))),
        _ => Ok(()),
    }
}

/// Validate the group state a manifest carries: definitions against references
/// and the high-water mark, plus schema membership when the root already has a
/// complete schema.
///
/// Sharded roots (`schema_directory` non-empty) and projection-scoped
/// manifests omit field definitions, so their member ids are checked by
/// [`Manifest::reassemble_column_groups`] once the schema is rebuilt.
pub fn validate_column_group_state(manifest: &Manifest) -> Result<()> {
    validate_definitions_and_refs(&manifest.column_groups, &manifest.column_manifests)?;
    validate_column_group_high_water(
        manifest.max_column_group_id,
        &manifest.column_groups,
        &manifest.column_manifests,
    )?;
    if manifest.schema_directory.is_empty() && !manifest.schema.fields.is_empty() {
        validate_definitions_against_schema(&manifest.schema, &manifest.column_groups)?;
    }
    Ok(())
}

impl Manifest {
    /// Look up a column-group definition by its stable group id.
    pub fn column_group_by_id(&self, group_id: u32) -> Option<&ColumnGroupDefinition> {
        group_by_id(&self.column_groups, group_id)
    }

    /// The group id the allocator would hand out next for this manifest.
    pub fn next_column_group_id(&self) -> Result<u32> {
        next_column_group_id(self.max_column_group_id)
    }

    /// The high-water mark covering this manifest's inherited mark, definitions
    /// and references.
    pub fn column_group_high_water(&self) -> Option<u32> {
        column_group_high_water(
            self.max_column_group_id,
            &self.column_groups,
            &self.column_manifests,
        )
    }

    /// Raise the group-id high-water mark to include `group_id`; never lowers
    /// it.
    pub fn update_max_column_group_id(&mut self, group_id: u32) {
        self.max_column_group_id = Some(
            self.max_column_group_id
                .map_or(group_id, |current| current.max(group_id)),
        );
    }

    /// The authoritative definitions of this manifest's column groups.
    ///
    /// `column_groups` is the single source of truth for group identity,
    /// membership and data base. When it is non-empty it must agree one-to-one
    /// with the persisted references by `group_id`; a disagreement is an error
    /// rather than a silent preference for either side. References without
    /// definitions are rejected, since a reference carries only a storage
    /// pointer.
    pub fn effective_column_groups(&self) -> Result<Vec<ColumnGroupDefinition>> {
        validate_definitions_and_refs(&self.column_groups, &self.column_manifests)?;
        Ok(self.column_groups.clone())
    }

    /// Look up the effective definition of `group_id`, if the manifest has one.
    ///
    /// Returns an error when the manifest's definitions and references
    /// disagree, so a reader can never observe a half-merged group state.
    pub fn group_by_id(&self, group_id: u32) -> Result<Option<ColumnGroupDefinition>> {
        validate_definitions_and_refs(&self.column_groups, &self.column_manifests)?;
        Ok(self
            .column_groups
            .iter()
            .find(|definition| definition.group_id == group_id)
            .cloned())
    }

    /// The member field ids of `group_id` from its effective definition.
    ///
    /// A reference that has no definition (or a manifest whose definitions and
    /// references disagree) is an error: a reference carries no membership.
    pub fn group_field_ids(&self, group_id: u32) -> Result<Vec<i32>> {
        self.group_by_id(group_id)?
            .map(|definition| definition.field_ids)
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "column group {group_id} is referenced without a column-group definition"
                ))
            })
    }

    /// The data base of `group_id` from its effective definition.
    ///
    /// `None` is the dataset root. A missing definition is an error: defaulting
    /// to the root would silently read or write a group object in the wrong
    /// place.
    pub fn group_base_id(&self, group_id: u32) -> Result<Option<u32>> {
        validate_definitions_and_refs(&self.column_groups, &self.column_manifests)?;
        self.column_groups
            .iter()
            .find(|definition| definition.group_id == group_id)
            .map(|definition| definition.base_id)
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "column group {group_id} is referenced without a column-group definition"
                ))
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{pb, pb_actions};
    use prost::Message;
    use prost::encoding::{WireType, decode_key, decode_varint};

    /// Split an encoded protobuf message into its top-level fields. For
    /// length-delimited fields the payload is returned; for other wire types
    /// the payload is empty because only field presence matters here.
    fn wire_fields(mut bytes: &[u8]) -> Vec<(u32, &[u8])> {
        let mut fields = Vec::new();
        while !bytes.is_empty() {
            let (tag, wire_type) = decode_key(&mut bytes).expect("valid field key");
            let payload = match wire_type {
                WireType::Varint => {
                    decode_varint(&mut bytes).expect("valid varint payload");
                    &[][..]
                }
                WireType::SixtyFourBit => {
                    let (head, tail) = bytes.split_at(8);
                    bytes = tail;
                    head
                }
                WireType::LengthDelimited => {
                    let len = usize::try_from(decode_varint(&mut bytes).expect("valid length"))
                        .expect("length fits in usize");
                    let (head, tail) = bytes.split_at(len);
                    bytes = tail;
                    head
                }
                WireType::ThirtyTwoBit => {
                    let (head, tail) = bytes.split_at(4);
                    bytes = tail;
                    head
                }
                WireType::StartGroup | WireType::EndGroup => panic!("unexpected protobuf group"),
            };
            fields.push((tag, payload));
        }
        fields
    }

    fn wire_tags(bytes: &[u8]) -> Vec<u32> {
        wire_fields(bytes).into_iter().map(|(tag, _)| tag).collect()
    }

    fn valid_proto() -> pb::ColumnGroupDefinition {
        pb::ColumnGroupDefinition {
            group_id: Some(0),
            name: "price".into(),
            version: "v1".into(),
            field_ids: vec![2, 5],
            base_id: Some(3),
        }
    }

    #[test]
    fn named_definition_round_trips_with_all_wire_tags() {
        let proto = valid_proto();
        let definition = ColumnGroupDefinition::try_from(proto.clone()).unwrap();
        assert_eq!(definition.group_id, 0);
        assert_eq!(definition.name, "price");
        assert_eq!(definition.version, "v1");
        assert_eq!(definition.field_ids, vec![2, 5]);
        assert_eq!(definition.base_id, Some(3));
        assert!(!definition.is_anonymous());

        // The definition uses message-local tags 1..=5.
        let encoded = proto.encode_to_vec();
        assert_eq!(wire_tags(&encoded), vec![1, 2, 3, 4, 5]);
        assert_eq!(
            pb::ColumnGroupDefinition::decode(encoded.as_slice()).unwrap(),
            proto
        );
        assert_eq!(pb::ColumnGroupDefinition::from(&definition), proto);
        // Re-encoding the runtime value is the same wire message.
        assert_eq!(
            pb::ColumnGroupDefinition::from(&definition).encode_to_vec(),
            encoded
        );
    }

    #[test]
    fn anonymous_definition_omits_name_version_and_base() {
        let proto = pb::ColumnGroupDefinition {
            group_id: Some(0),
            name: String::new(),
            version: String::new(),
            field_ids: vec![0],
            base_id: None,
        };
        let definition = ColumnGroupDefinition::try_from(proto.clone()).unwrap();
        assert!(definition.is_anonymous());
        assert_eq!(definition.group_id, 0, "group id 0 is a valid id");
        assert_eq!(definition.base_id, None);
        assert_eq!(wire_tags(&proto.encode_to_vec()), vec![1, 4]);
        assert_eq!(pb::ColumnGroupDefinition::from(&definition), proto);

        // Absence of the optional message field is distinct from group id 0.
        let no_group_id = pb::ColumnGroupDefinition {
            group_id: None,
            ..proto
        };
        assert!(!wire_tags(&no_group_id.encode_to_vec()).contains(&1));
        let error = ColumnGroupDefinition::try_from(no_group_id).unwrap_err();
        assert!(error.to_string().contains("group_id"), "{error}");
        assert!(matches!(error, Error::CorruptFile { .. }), "{error:?}");
    }

    #[test]
    fn default_definition_is_anonymous_zero_and_fails_validation_until_populated() {
        let definition = ColumnGroupDefinition::default();
        assert_eq!(definition.group_id, 0);
        assert!(definition.is_anonymous());
        assert!(definition.field_ids.is_empty());
        assert_eq!(definition.base_id, None);
        let error = definition.validate().unwrap_err();
        assert!(error.to_string().contains("no field ids"), "{error}");

        let anonymous = ColumnGroupDefinition::anonymous(0, vec![4, 7]);
        assert_eq!(anonymous.group_id, 0);
        assert!(anonymous.is_anonymous());
        assert_eq!(anonymous.field_ids, vec![4, 7]);
        assert_eq!(anonymous.base_id, None);
        anonymous.validate().unwrap();
    }

    #[test]
    fn rejects_invalid_definitions() {
        let cases: Vec<(pb::ColumnGroupDefinition, &str)> = vec![
            (
                pb::ColumnGroupDefinition {
                    field_ids: vec![],
                    ..valid_proto()
                },
                "no field ids",
            ),
            (
                pb::ColumnGroupDefinition {
                    field_ids: vec![2, 5, 2],
                    ..valid_proto()
                },
                "repeats field id 2",
            ),
            (
                pb::ColumnGroupDefinition {
                    field_ids: vec![-3],
                    ..valid_proto()
                },
                "not a user schema field id",
            ),
            (
                pb::ColumnGroupDefinition {
                    version: String::new(),
                    ..valid_proto()
                },
                "sets name",
            ),
            (
                pb::ColumnGroupDefinition {
                    name: String::new(),
                    ..valid_proto()
                },
                "sets name",
            ),
        ];
        for (proto, expected) in cases {
            let error = ColumnGroupDefinition::try_from(proto).unwrap_err();
            assert!(
                error.to_string().contains(expected),
                "expected {expected:?} in {error}"
            );
        }
    }

    /// The column-group fields start at tag 29, avoiding tag 28 (#12768).
    /// `column_manifests` and `schema_directory` moved to 31 and 32.
    #[test]
    fn manifest_group_fields_use_provisional_tags_and_round_trip() {
        let definition = valid_proto();
        let reference = pb::ColumnManifestRef {
            group_id: Some(0),
            manifest_path: "_column_manifests/00/x.manifest".into(),
            manifest_size: Some(128),
            has_indices: Some(false),
        };
        let manifest = pb::Manifest {
            version: 7,
            column_groups: vec![definition.clone()],
            max_column_group_id: Some(0),
            column_manifests: vec![reference.clone()],
            schema_directory: vec![pb::SchemaFieldDirectory {
                name: "price".into(),
                id: 2,
            }],
            ..Default::default()
        };

        let encoded = manifest.encode_to_vec();
        let tags = wire_tags(&encoded);
        for expected in [29, 30, 31, 32] {
            assert!(
                tags.contains(&expected),
                "manifest missing provisional field {expected}: {tags:?}"
            );
        }
        assert!(
            !tags.contains(&28),
            "field 28 is claimed by #12768, not the column-group layout: {tags:?}"
        );

        let decoded = pb::Manifest::decode(encoded.as_slice()).unwrap();
        assert_eq!(decoded, manifest);
        assert_eq!(decoded.column_groups, vec![definition]);
        // `Some(0)` must survive as presence, not collapse into absence.
        assert_eq!(decoded.max_column_group_id, Some(0));
        assert_eq!(decoded.column_manifests, vec![reference]);
        assert_eq!(decoded.schema_directory.len(), 1);

        // An absent high-water mark emits no field 30.
        let absent = pb::Manifest::default();
        assert!(!wire_tags(&absent.encode_to_vec()).contains(&30));
    }

    /// The retired prototype encoded members (`field_ids`, tag 2) and base
    /// (`base_id`, tag 4) on the reference. Those tags are reserved now: a new
    /// reference never emits them, and a reference without `group_id` is
    /// corrupt even when the old fields are present.
    ///
    /// Prost drops unknown fields on decode, so a mixed reference (new pointer
    /// plus old fields) decodes with the old fields ignored rather than
    /// rejected. Old prototype manifests are refused by their retired feature
    /// flags (and by the missing definitions), so the remaining risk of a
    /// field-only legacy wire shape is tracked as a follow-up raw-wire check.
    #[test]
    fn reserved_ref_fields_are_never_written_and_group_id_is_required() {
        let reference = ColumnManifestRef {
            group_id: 0,
            manifest_path: "_column_manifests/00/x.manifest".into(),
            manifest_size: Some(128),
            has_indices: Some(false),
        };
        let proto = pb::ColumnManifestRef::from(&reference);
        assert_eq!(proto.group_id, Some(0), "group id 0 survives as presence");
        let encoded = proto.encode_to_vec();
        assert_eq!(
            wire_tags(&encoded),
            vec![1, 3, 5, 6],
            "a reference writes only tags 1, 3, 5 and 6"
        );
        let decoded = pb::ColumnManifestRef::decode(encoded.as_slice()).unwrap();
        assert_eq!(ColumnManifestRef::try_from(decoded).unwrap(), reference);

        // Old prototype wire: packed field_ids (tag 2) and base_id (tag 4),
        // with no group_id. The reserved fields are dropped by prost, and the
        // missing `group_id` is corrupt rather than zero.
        let old_wire = [0x12, 0x02, 0x02, 0x05, 0x20, 0x07];
        let old = pb::ColumnManifestRef::decode(old_wire.as_slice()).unwrap();
        assert_eq!(old.group_id, None);
        let error = ColumnManifestRef::try_from(old).unwrap_err();
        assert!(matches!(error, Error::CorruptFile { .. }), "{error:?}");
        assert!(error.to_string().contains("group_id"), "{error}");

        // A reference carrying both the pointer and the old fields decodes as
        // the pointer; the reserved fields are not an authority.
        let mut mixed_wire = vec![0x08, 0x00];
        mixed_wire.extend_from_slice(&old_wire);
        let mixed = pb::ColumnManifestRef::decode(mixed_wire.as_slice()).unwrap();
        let converted = ColumnManifestRef::try_from(mixed).unwrap();
        assert_eq!(converted.group_id, 0);
        assert!(converted.manifest_path.is_empty());

        // Field 28 belongs to type promotion (#12768), not to this layout: a
        // B manifest with an unknown field 28 still decodes as the B layout.
        let mut manifest_wire = pb::Manifest {
            column_groups: vec![valid_proto()],
            max_column_group_id: Some(0),
            column_manifests: vec![proto],
            ..Default::default()
        }
        .encode_to_vec();
        manifest_wire.extend_from_slice(&[0xE2, 0x01, 0x02, 0x08, 0x01]);
        let manifest = pb::Manifest::decode(manifest_wire.as_slice()).unwrap();
        assert_eq!(manifest.column_manifests.len(), 1);
        assert_eq!(manifest.column_groups.len(), 1);
    }

    /// `IndexMetadata.column_group_id` and `content_digest` use tags 17 and 18;
    /// `IndexFile.digest` uses tag 4.
    #[test]
    fn index_segment_owner_and_digests_use_provisional_tags() {
        let digest = vec![0xAB; 32];
        let file = pb::IndexFile {
            path: "index.idx".into(),
            size_bytes: 4096,
            file_metadata_size_bytes: 256,
            digest: Some(digest.clone()),
        };
        let file_bytes = file.encode_to_vec();
        assert_eq!(wire_tags(&file_bytes), vec![1, 2, 3, 4]);
        assert_eq!(pb::IndexFile::decode(file_bytes.as_slice()).unwrap(), file);

        let segment = pb::IndexMetadata {
            uuid: Some(pb::Uuid { uuid: vec![1; 16] }),
            name: "by_a".into(),
            fields: vec![2],
            column_group_id: Some(0),
            content_digest: Some(digest.clone()),
            files: vec![file.clone()],
            ..Default::default()
        };
        let encoded = segment.encode_to_vec();
        let fields = wire_fields(&encoded);
        let tags: Vec<u32> = fields.iter().map(|(tag, _)| *tag).collect();
        assert!(tags.contains(&17), "column_group_id tag 17: {tags:?}");
        assert!(tags.contains(&18), "content_digest tag 18: {tags:?}");
        let nested = fields
            .iter()
            .find(|(tag, _)| *tag == 10)
            .expect("files field present");
        assert_eq!(wire_tags(nested.1), vec![1, 2, 3, 4]);

        let decoded = pb::IndexMetadata::decode(encoded.as_slice()).unwrap();
        assert_eq!(decoded, segment);
        assert_eq!(
            decoded.column_group_id,
            Some(0),
            "group id 0 is valid and distinct from absence"
        );
        assert_eq!(decoded.content_digest, Some(digest));

        // Absent fields stay off the wire.
        let absent = pb::IndexMetadata::default();
        let absent_tags = wire_tags(&absent.encode_to_vec());
        assert!(!absent_tags.contains(&17));
        assert!(!absent_tags.contains(&18));
        let no_digest = pb::IndexFile {
            digest: None,
            ..file
        };
        assert_eq!(wire_tags(&no_digest.encode_to_vec()), vec![1, 2, 3]);
    }

    /// `AddIndexSegment.column_group` uses tag 16, after the existing tags 1-15.
    #[test]
    fn add_index_segment_column_group_uses_tag_16() {
        let message = pb_actions::AddIndexSegment {
            uuid: Some(pb::Uuid { uuid: vec![1; 16] }),
            name: "by_a".into(),
            fields: vec![pb_actions::FieldRef {
                kind: Some(pb_actions::field_ref::Kind::Committed(2)),
            }],
            covered_fragments: Some(pb_actions::FragmentCoverage {
                fragments: vec![pb_actions::Ref {
                    kind: Some(pb_actions::r#ref::Kind::Committed(0)),
                }],
            }),
            column_group: Some(pb_actions::Ref {
                kind: Some(pb_actions::r#ref::Kind::Committed(7)),
            }),
            ..Default::default()
        };
        let encoded = message.encode_to_vec();
        assert!(
            wire_tags(&encoded).contains(&16),
            "AddIndexSegment.column_group must use tag 16: {:?}",
            wire_tags(&encoded)
        );
        let decoded = pb_actions::AddIndexSegment::decode(encoded.as_slice()).unwrap();
        assert_eq!(decoded, message);
        assert_eq!(
            decoded.column_group,
            Some(pb_actions::Ref {
                kind: Some(pb_actions::r#ref::Kind::Committed(7)),
            })
        );

        // The action wrapper keeps tag 14 for AddIndexSegment and carries
        // field 16 inside it.
        let action = pb_actions::Action {
            action: Some(pb_actions::action::Action::AddIndexSegment(message)),
        };
        let action_bytes = action.encode_to_vec();
        let action_fields = wire_fields(&action_bytes);
        let inner = action_fields
            .iter()
            .find(|(tag, _)| *tag == 14)
            .expect("AddIndexSegment action tag 14");
        assert!(wire_tags(inner.1).contains(&16));

        let absent = pb_actions::AddIndexSegment::default();
        assert!(!wire_tags(&absent.encode_to_vec()).contains(&16));
    }

    fn schema(columns: usize) -> Schema {
        use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
        let fields = (0..columns)
            .map(|idx| ArrowField::new(format!("col_{idx}"), DataType::Int32, true))
            .collect::<Vec<_>>();
        Schema::try_from(&ArrowSchema::new(fields)).unwrap()
    }

    fn reference(group_id: u32) -> ColumnManifestRef {
        ColumnManifestRef {
            group_id,
            manifest_path: format!("_column_manifests/00/{group_id}.manifest"),
            manifest_size: Some(64),
            has_indices: Some(false),
        }
    }

    fn manifest_with(schema: Schema) -> Manifest {
        Manifest::new(
            schema,
            std::sync::Arc::new(Vec::new()),
            crate::format::DataStorageFormat::default(),
            HashMap::new(),
        )
    }

    #[test]
    fn next_column_group_id_starts_at_zero_and_refuses_overflow() {
        assert_eq!(next_column_group_id(None).unwrap(), 0);
        assert_eq!(next_column_group_id(Some(0)).unwrap(), 1);
        assert_eq!(next_column_group_id(Some(41)).unwrap(), 42);
        let error = next_column_group_id(Some(u32::MAX)).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains("u32::MAX"), "{error}");

        let mut manifest = manifest_with(schema(1));
        assert_eq!(manifest.max_column_group_id, None);
        assert_eq!(manifest.next_column_group_id().unwrap(), 0);
        manifest.max_column_group_id = Some(0);
        assert_eq!(manifest.next_column_group_id().unwrap(), 1);
        manifest.max_column_group_id = Some(7);
        assert_eq!(manifest.next_column_group_id().unwrap(), 8);
    }

    #[test]
    fn group_by_id_looks_up_zero_and_named_definitions() {
        let definitions = vec![
            ColumnGroupDefinition::anonymous(0, vec![0, 1]),
            ColumnGroupDefinition::named(5, "price", "v1", vec![2]),
        ];
        assert_eq!(
            group_by_id(&definitions, 0).map(|definition| definition.field_ids.clone()),
            Some(vec![0, 1])
        );
        let named = group_by_id(&definitions, 5).unwrap();
        assert_eq!(
            (named.name.as_str(), named.version.as_str()),
            ("price", "v1")
        );
        assert!(group_by_id(&definitions, 4).is_none());

        let mut manifest = manifest_with(schema(3));
        manifest.column_groups = definitions;
        manifest.column_manifests = vec![reference(0), reference(5)];
        manifest.max_column_group_id = Some(5);
        assert_eq!(
            manifest.column_group_by_id(0).unwrap().field_ids,
            vec![0, 1]
        );
        assert_eq!(manifest.column_group_by_id(5).unwrap().version, "v1");
        assert!(manifest.column_group_by_id(6).is_none());
    }

    #[test]
    fn manifest_constructors_inherit_definitions_and_high_water() {
        let mut previous = manifest_with(schema(2));
        previous.column_groups = vec![ColumnGroupDefinition::named(4, "price", "v1", vec![0, 1])];
        previous.column_manifests = vec![reference(4)];
        previous.max_column_group_id = Some(4);

        let next = Manifest::new_from_previous(
            &previous,
            previous.schema.clone(),
            std::sync::Arc::new(Vec::new()),
        );
        assert_eq!(next.column_groups, previous.column_groups);
        assert_eq!(next.max_column_group_id, Some(4));
        assert_eq!(next.next_column_group_id().unwrap(), 5);

        let cloned = previous.shallow_clone(
            Some("source".into()),
            "file:///source".into(),
            1,
            None,
            "tx".into(),
        );
        assert_eq!(cloned.column_groups, previous.column_groups);
        assert_eq!(cloned.max_column_group_id, Some(4));

        let fresh = manifest_with(schema(2));
        assert!(fresh.column_groups.is_empty());
        assert_eq!(fresh.max_column_group_id, None);

        // Raising the mark never lowers it, and the high-water helper keeps the
        // inherited value even when the current definitions use lower ids.
        let mut raised = manifest_with(schema(2));
        raised.column_groups = vec![ColumnGroupDefinition::anonymous(1, vec![0])];
        raised.max_column_group_id = Some(9);
        assert_eq!(raised.column_group_high_water(), Some(9));
        raised.update_max_column_group_id(3);
        assert_eq!(raised.max_column_group_id, Some(9));
        raised.update_max_column_group_id(12);
        assert_eq!(raised.max_column_group_id, Some(12));
        assert_eq!(
            column_group_high_water(Some(9), &raised.column_groups, &[]),
            Some(9)
        );
    }

    #[test]
    fn high_water_mark_must_cover_every_group_id() {
        let definitions = vec![ColumnGroupDefinition::anonymous(0, vec![0])];
        let refs = vec![reference(0)];
        validate_column_group_high_water(Some(0), &definitions, &refs).unwrap();
        validate_column_group_high_water(Some(1), &definitions, &refs).unwrap();
        let error = validate_column_group_high_water(None, &definitions, &refs).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("without a column-group high-water mark"),
            "{error}"
        );

        let higher = vec![ColumnGroupDefinition::anonymous(3, vec![0])];
        let higher_refs = vec![reference(3)];
        let error = validate_column_group_high_water(Some(2), &higher, &higher_refs).unwrap_err();
        assert!(
            error.to_string().contains("below the highest group id 3"),
            "{error}"
        );
        validate_column_group_high_water(Some(3), &higher, &higher_refs).unwrap();

        // References are covered by the mark too; a reference set without
        // definitions is rejected by `validate_definitions_and_refs`, but the
        // high-water check still requires a mark for any observed id.
        let orphan_refs = vec![reference(7)];
        let error = validate_column_group_high_water(None, &[], &orphan_refs).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("without a column-group high-water mark"),
            "{error}"
        );
        validate_column_group_high_water(Some(7), &[], &orphan_refs).unwrap();
        let error = validate_column_group_high_water(Some(6), &[], &orphan_refs).unwrap_err();
        assert!(
            error.to_string().contains("below the highest group id 7"),
            "{error}"
        );

        // An empty LB/L0 may carry an absent or a preserved mark.
        validate_column_group_high_water(None, &[], &[]).unwrap();
        validate_column_group_high_water(Some(0), &[], &[]).unwrap();
        validate_column_group_high_water(Some(9), &[], &[]).unwrap();

        assert_eq!(
            column_group_high_water(None, &higher, &higher_refs),
            Some(3)
        );
        assert_eq!(column_group_high_water(None, &[], &[]), None);

        validate_column_group_high_water_not_decreased(Some(5), Some(5)).unwrap();
        validate_column_group_high_water_not_decreased(Some(5), Some(6)).unwrap();
        validate_column_group_high_water_not_decreased(None, Some(0)).unwrap();
        let error = validate_column_group_high_water_not_decreased(Some(5), Some(4)).unwrap_err();
        assert!(
            error.to_string().contains("decreased from 5 to 4"),
            "{error}"
        );
        let error = validate_column_group_high_water_not_decreased(Some(5), None).unwrap_err();
        assert!(error.to_string().contains("was dropped"), "{error}");
    }

    #[test]
    fn definitions_reject_duplicate_ids_keys_and_overlapping_fields() {
        let cases: Vec<(Vec<ColumnGroupDefinition>, &str)> = vec![
            (
                vec![
                    ColumnGroupDefinition::anonymous(1, vec![0]),
                    ColumnGroupDefinition::anonymous(1, vec![1]),
                ],
                "duplicate column group id 1",
            ),
            (
                vec![
                    ColumnGroupDefinition::anonymous(0, vec![0, 1]),
                    ColumnGroupDefinition::anonymous(1, vec![1, 2]),
                ],
                "field 1 is listed in more than one column group",
            ),
            (
                vec![
                    ColumnGroupDefinition::named(0, "group", "v1", vec![0]),
                    ColumnGroupDefinition::named(1, "group", "v1", vec![1]),
                ],
                "is used by both group 0 and group 1",
            ),
            (
                vec![ColumnGroupDefinition::anonymous(0, Vec::new())],
                "no field ids",
            ),
            (
                vec![ColumnGroupDefinition::named(0, "group", "", vec![0])],
                "sets name",
            ),
            (
                vec![ColumnGroupDefinition::anonymous(0, vec![0, 0])],
                "repeats field id 0",
            ),
        ];
        for (definitions, expected) in cases {
            let error = validate_definitions(&definitions).unwrap_err();
            assert!(
                error.to_string().contains(expected),
                "expected {expected:?} in {error}"
            );
        }
    }

    #[test]
    fn definitions_and_refs_must_match_one_to_one() {
        let definitions = [
            ColumnGroupDefinition::anonymous(0, vec![0, 1]),
            ColumnGroupDefinition::named(3, "price", "v1", vec![2]),
        ];
        let mut named = definitions[1].clone();
        named.base_id = Some(7);
        let definitions = vec![definitions[0].clone(), named];
        let refs = vec![reference(0), reference(3)];
        validate_definitions_and_refs(&definitions, &refs).unwrap();

        // Definitions without references are invalid.
        let error = validate_definitions_and_refs(&definitions, &[]).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("without column-manifest references"),
            "{error}"
        );
        // References without definitions are invalid: a ref carries only a
        // pointer and cannot reconstruct members or the data base.
        let error = validate_definitions_and_refs(&[], &refs).unwrap_err();
        assert!(matches!(error, Error::CorruptFile { .. }), "{error:?}");
        assert!(
            error
                .to_string()
                .contains("without column-group definitions"),
            "{error}"
        );
        validate_definitions_and_refs(&[], &[]).unwrap();

        // Missing reference for one definition (counts still agree).
        let wrong_id = vec![reference(0), reference(4)];
        let error = validate_definitions_and_refs(&definitions, &wrong_id).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("has no column-manifest reference"),
            "{error}"
        );
        // Extra reference.
        let extra = vec![reference(0), reference(3), reference(9)];
        let error = validate_definitions_and_refs(&definitions, &extra).unwrap_err();
        assert!(error.to_string().contains("one-to-one"), "{error}");
        // Duplicate reference id.
        let duplicated = vec![reference(0), reference(0)];
        let error = validate_definitions_and_refs(&definitions, &duplicated).unwrap_err();
        assert!(
            error.to_string().contains("duplicate column group id 0"),
            "{error}"
        );
        // Unsafe and duplicate manifest paths are rejected as pointer errors.
        let mut unsafe_path = refs.clone();
        unsafe_path[0].manifest_path = "../escape.manifest".to_string();
        let error = validate_definitions_and_refs(&definitions, &unsafe_path).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("invalid column-group manifest path"),
            "{error}"
        );
        let mut duplicate_path = refs.clone();
        duplicate_path[1].manifest_path = refs[0].manifest_path.clone();
        let error = validate_definitions_and_refs(&definitions, &duplicate_path).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("duplicate column-group manifest path"),
            "{error}"
        );
        // A mismatched reference id (one definition is unserved).
        let swapped = vec![reference(0), reference(3)];
        let definitions_wrong = vec![
            ColumnGroupDefinition::anonymous(0, vec![0, 1]),
            ColumnGroupDefinition::anonymous(7, vec![2]),
        ];
        let error = validate_definitions_and_refs(&definitions_wrong, &swapped).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("has no column-manifest reference"),
            "{error}"
        );
    }

    #[test]
    fn definition_members_must_be_top_level_schema_fields() {
        let schema = schema(3);
        validate_definitions_against_schema(
            &schema,
            &[ColumnGroupDefinition::anonymous(0, vec![0, 2])],
        )
        .unwrap();
        let error = validate_definitions_against_schema(
            &schema,
            &[ColumnGroupDefinition::anonymous(0, vec![0, 5])],
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("field 5 which is not a top-level schema field"),
            "{error}"
        );
        validate_definitions_against_schema(&schema, &[]).unwrap();

        let mut manifest = manifest_with(schema);
        manifest.column_groups = vec![ColumnGroupDefinition::anonymous(0, vec![5])];
        manifest.column_manifests = vec![reference(0)];
        manifest.max_column_group_id = Some(0);
        let error = validate_column_group_state(&manifest).unwrap_err();
        assert!(
            error.to_string().contains("not a top-level schema field"),
            "{error}"
        );
    }

    #[test]
    fn column_group_state_accepts_empty_layout_and_definitions() {
        let mut empty = manifest_with(schema(2));
        validate_column_group_state(&empty).unwrap();
        assert!(!empty.has_column_groups());
        // An empty state adds no wire fields: an L0 manifest is unchanged.
        let plain_bytes = pb::Manifest::from(&empty).encode_to_vec();
        assert!(!wire_tags(&plain_bytes).contains(&29));
        assert!(!wire_tags(&plain_bytes).contains(&30));

        // An empty LB may preserve a high-water mark; it is still group state.
        empty.max_column_group_id = Some(5);
        empty.reader_feature_flags = crate::feature_flags::FLAG_COLUMN_GROUP_LAYOUT;
        empty.writer_feature_flags = crate::feature_flags::FLAG_COLUMN_GROUP_LAYOUT;
        validate_column_group_state(&empty).unwrap();
        assert!(empty.has_column_groups());
        let encoded = pb::Manifest::from(&empty);
        assert!(encoded.column_groups.is_empty());
        assert_eq!(encoded.max_column_group_id, Some(5));
        let empty_lb_bytes = encoded.encode_to_vec();
        assert!(!wire_tags(&empty_lb_bytes).contains(&29));
        assert!(wire_tags(&empty_lb_bytes).contains(&30));
        let decoded = Manifest::try_from(encoded).unwrap();
        assert!(decoded.column_groups.is_empty());
        assert_eq!(decoded.max_column_group_id, Some(5));

        // Definitions, refs and the high-water mark round-trip together.
        let mut grouped = manifest_with(schema(3));
        grouped.column_groups = vec![
            ColumnGroupDefinition::anonymous(0, vec![0, 1]),
            ColumnGroupDefinition::named(2, "price", "v1", vec![2]),
        ];
        grouped.column_manifests = vec![reference(0), reference(2)];
        grouped.max_column_group_id = Some(2);
        grouped.reader_feature_flags = crate::feature_flags::FLAG_COLUMN_GROUP_LAYOUT;
        grouped.writer_feature_flags = crate::feature_flags::FLAG_COLUMN_GROUP_LAYOUT;
        validate_column_group_state(&grouped).unwrap();
        let encoded = pb::Manifest::from(&grouped);
        assert_eq!(encoded.column_groups.len(), 2);
        assert_eq!(encoded.max_column_group_id, Some(2));
        let decoded = Manifest::try_from(encoded).unwrap();
        assert_eq!(decoded.column_groups, grouped.column_groups);
        assert_eq!(decoded.max_column_group_id, Some(2));
        assert_eq!(decoded.column_manifests, grouped.column_manifests);

        // Missing high-water, missing refs and mismatched members are invalid.
        let mut missing_mark = grouped.clone();
        missing_mark.max_column_group_id = None;
        assert!(validate_column_group_state(&missing_mark).is_err());

        let mut missing_refs = grouped.clone();
        missing_refs.column_manifests.clear();
        let error = validate_column_group_state(&missing_refs).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("definitions without column-manifest references"),
            "{error}"
        );

        // A reference that does not match any definition is invalid: the
        // definition would be unserved.
        let mut mismatched = grouped;
        mismatched.column_manifests[0].group_id = 1;
        let error = validate_column_group_state(&mismatched).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("has no column-manifest reference"),
            "{error}"
        );
    }

    fn keyed_schema(columns: usize) -> Schema {
        let mut schema = schema(columns);
        for field in schema.fields.iter_mut() {
            field.metadata.insert(
                crate::format::column_manifest::COLUMN_GROUP_NAME_KEY.to_string(),
                "legacy".to_string(),
            );
            field.metadata.insert(
                crate::format::column_manifest::COLUMN_GROUP_VERSION_KEY.to_string(),
                "v0".to_string(),
            );
        }
        schema
    }

    #[test]
    fn effective_groups_prefer_definitions_and_reject_conflicts() {
        let mut manifest = manifest_with(keyed_schema(3));
        let mut definition = ColumnGroupDefinition::named(4, "price", "v1", vec![0, 1]);
        definition.base_id = Some(2);
        manifest.column_groups = vec![definition];
        manifest.column_manifests = vec![reference(4)];
        manifest.max_column_group_id = Some(4);

        // The definition, not the schema metadata ("legacy"/"v0"), is the
        // authority for name/version, members and data base.
        let effective = manifest.effective_column_groups().unwrap();
        assert_eq!(effective.len(), 1);
        assert_eq!(
            (effective[0].name.as_str(), effective[0].version.as_str()),
            ("price", "v1")
        );
        assert_eq!(
            manifest.group_by_id(4).unwrap().unwrap().field_ids,
            vec![0, 1]
        );
        assert_eq!(manifest.group_field_ids(4).unwrap(), vec![0, 1]);
        assert_eq!(manifest.group_base_id(4).unwrap(), Some(2));
        assert!(manifest.group_by_id(9).unwrap().is_none());
        let missing = manifest.group_base_id(9).unwrap_err();
        assert!(
            missing
                .to_string()
                .contains("without a column-group definition"),
            "{missing}"
        );
        let missing_members = manifest.group_field_ids(9).unwrap_err();
        assert!(
            missing_members
                .to_string()
                .contains("without a column-group definition"),
            "{missing_members}"
        );

        // A reference whose group_id does not match its definition is refused
        // instead of silently picking one side.
        let mut wrong_ref = manifest.clone();
        wrong_ref.column_manifests[0].group_id = 9;
        let error = wrong_ref.effective_column_groups().unwrap_err();
        assert!(
            error
                .to_string()
                .contains("has no column-manifest reference"),
            "{error}"
        );
        assert!(wrong_ref.group_base_id(4).is_err());
        // Duplicate references are refused even though the counts agree.
        let mut duplicate_ref = manifest.clone();
        duplicate_ref.column_manifests.push(reference(4));
        let error = duplicate_ref.effective_column_groups().unwrap_err();
        assert!(
            error.to_string().contains("duplicate column group id 4"),
            "{error}"
        );
        // A reference without a definition is refused, not synthesized from
        // the schema metadata.
        let mut refs_only = manifest.clone();
        refs_only.column_groups.clear();
        let error = refs_only.effective_column_groups().unwrap_err();
        assert!(matches!(error, Error::CorruptFile { .. }), "{error:?}");
        assert!(
            error
                .to_string()
                .contains("without column-group definitions"),
            "{error}"
        );
        // Definitions without references are invalid, not an empty group set.
        let mut no_refs = manifest;
        no_refs.column_manifests.clear();
        assert!(no_refs.effective_column_groups().is_err());
    }

    #[test]
    fn refs_without_definitions_are_rejected() {
        let mut manifest = manifest_with(keyed_schema(2));
        manifest.column_manifests = vec![reference(3)];
        manifest.max_column_group_id = Some(3);

        // Even with a high-water mark and keyed schema fields, a ref set
        // without definitions carries no membership or base and is refused.
        let error = manifest.effective_column_groups().unwrap_err();
        assert!(matches!(error, Error::CorruptFile { .. }), "{error:?}");
        assert!(
            error
                .to_string()
                .contains("without column-group definitions"),
            "{error}"
        );
        assert!(manifest.group_field_ids(3).is_err());
        assert!(manifest.group_base_id(3).is_err());

        // An empty LB/L0 (no definitions, no refs, possibly a high-water mark)
        // has no effective groups.
        let mut empty = manifest_with(schema(2));
        empty.max_column_group_id = Some(5);
        assert!(empty.effective_column_groups().unwrap().is_empty());
        assert!(empty.group_by_id(0).unwrap().is_none());
        assert!(empty.group_base_id(0).is_err());
    }
}
