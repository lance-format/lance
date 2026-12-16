// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Division of a scan into size-bounded splits of physical rows, planned from
//! the manifest so that every index search and filter evaluation stays on the
//! workers that scan the splits.

use std::collections::HashSet;

use datafusion::common::tree_node::TreeNode;
use datafusion::logical_expr::{Expr, Volatility};
use lance_core::datatypes::OnMissing;
use lance_core::{Error, Result};
use lance_datafusion::planner::Planner;
use lance_table_runtime::fragment::trusted_manifest_physical_rows;
use roaring::RoaringBitmap;

use super::{ExprFilter, FragmentSlice, Scanner};
use crate::dataset::fragment::FileFragment;

/// Most splits [`Scanner::plan_splits`] returns.
const MAX_SPLITS: u64 = 100_000;

/// Caps on the size of each split planned by [`Scanner::plan_splits`].
///
/// With neither cap, each candidate fragment is one split. A cap must be positive.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SplitOptions {
    /// Most physical rows in a split, deleted rows included; `None` sets no row cap.
    pub max_rows: Option<u64>,
    /// Cap on each split's share, prorated by physical rows, of the sizes of
    /// the base data files holding a column the scan projects or filters on;
    /// `None` sets no byte cap. The estimate excludes overlay files, deletion
    /// files and separately stored Blob V2 payloads. Sizes come from the
    /// manifest without file IO. A split holds at least one row, so its
    /// estimate can exceed this cap.
    pub max_bytes: Option<u64>,
}

impl Scanner {
    /// Divide this scan into splits of fragment slices that workers scan independently.
    ///
    /// The splits cover, in manifest order and each physical row once, the
    /// fragments of the [`Self::with_fragments`] scope that
    /// [`crate::Dataset::candidate_fragment_ids`] keeps for the filter. With
    /// [`Self::include_deleted_rows`], scoped fragments with a deletion file
    /// are kept even when pruning rules them out. Consecutive fragments share
    /// a split while they fit the [`SplitOptions`] caps, and a larger fragment
    /// is cut into cap-sized ranges. Beyond that pruning, planning reads only
    /// the manifest, and a data file's length for a fragment whose row count
    /// the manifest cannot vouch for.
    ///
    /// Each worker scans a split with [`Self::with_fragment_slices`] on a scanner
    /// with the same dataset version, filter and columns, and a scope must hold
    /// that version's fragment metadata. Searches, limits, offsets, ordering,
    /// aggregates, row masks, physical row selections, filters or projections
    /// calling functions such as `now()` that can change between planning and
    /// the scans, legacy (v1) storage and candidate fragments that share an ID
    /// are refused, as is a plan of more than 100,000 splits.
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # use lance::dataset::scanner::SplitOptions;
    /// # async fn example(dataset: &Dataset) -> Result<()> {
    /// let mut planner = dataset.scan();
    /// planner.project(&["id"])?.filter("id > 10")?;
    /// let options = SplitOptions {
    ///     max_rows: Some(1 << 20),
    ///     max_bytes: Some(256 << 20),
    /// };
    /// for split in planner.plan_splits(&options).await? {
    ///     // On a worker, opened at the same version:
    ///     let mut scan = dataset.scan();
    ///     scan.project(&["id"])?.filter("id > 10")?;
    ///     scan.with_fragment_slices(&split).await?;
    ///     let batch = scan.try_into_batch().await?;
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub async fn plan_splits(&self, options: &SplitOptions) -> Result<Vec<Vec<FragmentSlice>>> {
        for (name, cap) in [
            ("max_rows", options.max_rows),
            ("max_bytes", options.max_bytes),
        ] {
            if cap == Some(0) {
                return Err(Error::invalid_input(format!(
                    "cannot plan splits with {name}=0; a cap must be positive"
                )));
            }
        }
        let refused = [
            ("nearest", self.nearest.is_some()),
            ("full_text_search", self.full_text_query.is_some()),
            ("minhash_search", self.minhash_query.is_some()),
            ("limit", self.limit.is_some()),
            ("offset", self.offset.is_some()),
            ("order_by", self.ordering.is_some()),
            ("aggregate", self.aggregate.is_some()),
            ("paginate", self.pagination.is_some()),
            (
                "a row mask (row_id_prefilter)",
                self.external_row_mask.is_some(),
            ),
            (
                "a physical row selection (fragment_slices)",
                self.physical_row_addr_prefilter.is_some(),
            ),
        ];
        if let Some((option, _)) = refused.into_iter().find(|(_, set)| *set) {
            return Err(Error::not_supported(format!(
                "cannot plan splits of a scan that sets {option}: scanning the splits \
                 separately would not return the rows of the unsplit scan"
            )));
        }
        let dataset = &self.dataset;
        if !dataset.supports_physical_row_selection() {
            return Err(Error::not_supported(format!(
                "cannot plan splits of dataset {}: legacy storage cannot read fragment slices",
                dataset.uri()
            )));
        }

        // The planner and each worker would fold `now()` at different times.
        let raw_filter = self.get_raw_expr_filter()?;
        for expr in raw_filter
            .iter()
            .chain(self.projection_plan.raw_output_exprs())
        {
            if expr.exists(|node| {
                Ok(matches!(node, Expr::ScalarFunction(f)
                    if f.func.signature().volatility != Volatility::Immutable))
            })? {
                return Err(Error::not_supported(format!(
                    "cannot plan splits of a scan that evaluates {expr}: it calls a function \
                     whose result can change before the workers scan; bind its value as a literal"
                )));
            }
        }

        let mut candidates = match &self.fragments {
            None => dataset.fragment_bitmap().as_ref().clone(),
            Some(fragments) => {
                let mut scope = RoaringBitmap::new();
                for fragment in fragments {
                    let current = dataset.find_fragment(fragment.id).ok_or_else(|| {
                        Error::invalid_input(format!(
                            "cannot plan splits: with_fragments names fragment_id={}, which is \
                             not in version {} of dataset {}",
                            fragment.id,
                            dataset.version().version,
                            dataset.uri()
                        ))
                    })?;
                    let fragment_id = current.id as u32;
                    if !scope.insert(fragment_id) {
                        return Err(Error::invalid_input(format!(
                            "cannot plan splits: with_fragments names fragment_id={fragment_id} \
                             more than once"
                        )));
                    }
                }
                scope
            }
        };
        let filter = self.get_expr_filter()?;
        if !candidates.is_empty()
            && let Some(filter) = &filter
        {
            let mut kept = dataset
                .candidate_fragment_ids(ExprFilter::Datafusion(filter.clone()))
                .await?;
            if self.include_deleted_rows {
                // Index statistics leave out deleted rows, which this scan returns.
                kept.extend(
                    dataset
                        .manifest
                        .fragments
                        .iter()
                        .filter(|fragment| fragment.deletion_file.is_some())
                        .filter_map(|fragment| u32::try_from(fragment.id).ok()),
                );
            }
            candidates &= kept;
        }
        let read_fields = match options.max_bytes {
            None => HashSet::new(),
            Some(_) => {
                dataset
                    .empty_projection()
                    .union_columns(
                        filter.iter().flat_map(Planner::column_names_in_expr),
                        OnMissing::Ignore,
                    )?
                    .union_projection(&self.projection_plan.physical_projection)
                    .field_ids
            }
        };

        let mut fragments = Vec::with_capacity(candidates.len() as usize);
        let mut planned = RoaringBitmap::new();
        for fragment in dataset.manifest.fragments.iter() {
            let Some(fragment_id) = u32::try_from(fragment.id)
                .ok()
                .filter(|id| candidates.contains(*id))
            else {
                continue;
            };
            // Manifests from Lance 0.16 and earlier can reuse an ID, and a
            // slice names its rows by fragment ID.
            if !planned.insert(fragment_id) {
                return Err(Error::invalid_input(format!(
                    "cannot plan splits: version {} of dataset {} has more than one fragment \
                     with fragment_id={fragment_id}",
                    dataset.version().version,
                    dataset.uri()
                )));
            }
            let mut bytes = 0_u64;
            for file in &fragment.files {
                if !file.fields.iter().any(|id| read_fields.contains(id)) {
                    continue;
                }
                let size = file.file_size_bytes.get().ok_or_else(|| {
                    Error::invalid_input(format!(
                        "cannot plan splits with max_bytes: data file {} of fragment_id={} has \
                         no recorded size in the manifest",
                        file.path, fragment_id
                    ))
                })?;
                bytes = bytes.saturating_add(size.get());
            }
            // A count the manifest cannot vouch for is read from a data file,
            // so a missing file size is reported first.
            let rows = match trusted_manifest_physical_rows(dataset.manifest(), fragment) {
                Some(rows) => rows,
                None => {
                    FileFragment::new(dataset.clone(), fragment.clone())
                        .physical_rows()
                        .await?
                }
            };
            fragments.push(FragmentSize {
                fragment_id,
                rows: rows as u64,
                bytes,
            });
        }
        pack(&fragments, *options)
    }
}

/// A candidate fragment's physical rows and estimated scan bytes.
#[derive(Debug, Clone, Copy)]
struct FragmentSize {
    fragment_id: u32,
    rows: u64,
    bytes: u64,
}

/// How a fragment with rows joins the splits.
struct Cut {
    fragment_id: u32,
    rows: u64,
    /// Whether the open split closes before this fragment.
    closes_open: bool,
    /// The fragment's leading `full_ranges` ranges of `range_rows` rows each
    /// become splits of their own. The rest of the fragment joins the open split.
    full_ranges: u64,
    range_rows: u64,
}

/// The cut of each fragment with rows, in order. Counting and building the
/// splits both follow these cuts, so the count is exact.
fn cuts(fragments: &[FragmentSize], options: SplitOptions) -> impl Iterator<Item = Cut> + '_ {
    let capped = options.max_rows.is_some() || options.max_bytes.is_some();
    let max_rows = options.max_rows.unwrap_or(u64::MAX);
    let max_bytes = options.max_bytes.unwrap_or(u64::MAX);
    // Rows and bytes of the open split, which later fragments can still join.
    let mut open = (0_u64, 0_u64);
    fragments
        .iter()
        .filter(|fragment| fragment.rows > 0)
        .map(move |fragment| {
            let FragmentSize {
                fragment_id,
                rows,
                bytes,
            } = *fragment;
            let joined = (open.0.saturating_add(rows), open.1.saturating_add(bytes));
            if capped && joined.0 <= max_rows && joined.1 <= max_bytes {
                open = joined;
                return Cut {
                    fragment_id,
                    rows,
                    closes_open: false,
                    full_ranges: 0,
                    range_rows: rows,
                };
            }
            // Bytes are spread evenly over the fragment's rows.
            let rows_within_bytes = (u128::from(max_bytes) * u128::from(rows))
                .checked_div(u128::from(bytes))
                .unwrap_or(u128::MAX);
            let range_rows = rows_within_bytes.min(u128::from(max_rows)).max(1) as u64;
            let full_ranges = (rows - 1) / range_rows;
            let tail_rows = rows - full_ranges * range_rows;
            let tail_bytes = (u128::from(bytes) * u128::from(tail_rows)).div_ceil(u128::from(rows));
            let cut = Cut {
                fragment_id,
                rows,
                closes_open: open.0 > 0,
                full_ranges,
                range_rows,
            };
            open = (tail_rows, tail_bytes as u64);
            cut
        })
}

/// Pack `fragments`, in scan order, into splits, refusing more than
/// [`MAX_SPLITS`] before building any.
fn pack(fragments: &[FragmentSize], options: SplitOptions) -> Result<Vec<Vec<FragmentSlice>>> {
    let closed = cuts(fragments, options).fold(0_u64, |count, cut| {
        count.saturating_add(u64::from(cut.closes_open) + cut.full_ranges)
    });
    let count = closed.saturating_add(u64::from(fragments.iter().any(|f| f.rows > 0)));
    if count > MAX_SPLITS {
        let cap = |cap: Option<u64>| cap.map_or_else(|| "None".to_string(), |cap| cap.to_string());
        return Err(Error::invalid_input(format!(
            "cannot plan {count} splits with max_rows={}, max_bytes={}: a plan holds at most \
             {MAX_SPLITS} splits, so raise a cap",
            cap(options.max_rows),
            cap(options.max_bytes)
        )));
    }

    let slice = |fragment_id, row_offset, row_count| FragmentSlice {
        fragment_id,
        row_offset,
        row_count,
    };
    let mut splits = Vec::with_capacity(count as usize);
    let mut open = Vec::new();
    for cut in cuts(fragments, options) {
        if cut.closes_open {
            splits.push(std::mem::take(&mut open));
        }
        splits.extend((0..cut.full_ranges).map(|range| {
            vec![slice(
                cut.fragment_id,
                range * cut.range_rows,
                cut.range_rows,
            )]
        }));
        let tail_offset = cut.full_ranges * cut.range_rows;
        open.push(slice(cut.fragment_id, tail_offset, cut.rows - tail_offset));
    }
    if !open.is_empty() {
        splits.push(open);
    }
    Ok(splits)
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;
    use std::sync::Arc;

    use arrow_array::Float32Array;
    use arrow_array::cast::AsArray;
    use arrow_array::types::{Float32Type, UInt64Type};
    use lance_datagen::{Dimension, array, gen_batch};
    use lance_file::version::LanceFileVersion;
    use lance_index::IndexType;
    use lance_index::scalar::minhash_lsh::MinHashQuery;
    use lance_index::scalar::{BuiltinIndexType, FullTextSearchQuery, ScalarIndexParams};
    use lance_io::utils::CachedFileSize;
    use lance_table::format::Fragment;
    use lance_table::format::overlay::{DataOverlayFile, OverlayCoverage};
    use rstest::rstest;

    use super::*;
    use crate::Dataset;
    use crate::dataset::scanner::{
        AggregateExpr, ColumnOrdering, PageRequest, RowAddrMask, RowAddrTreeMap,
    };
    use crate::dataset::{NewColumnTransform, WriteParams};
    use crate::index::DatasetIndexExt;
    use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

    fn slice(fragment_id: u32, row_offset: u64, row_count: u64) -> FragmentSlice {
        FragmentSlice {
            fragment_id,
            row_offset,
            row_count,
        }
    }

    #[rstest]
    #[case::one_split_per_fragment(
        &[(0, 30, 0), (1, 70, 0)],
        None,
        None,
        vec![vec![slice(0, 0, 30)], vec![slice(1, 0, 70)]]
    )]
    #[case::fragments_under_the_cap(
        &[(0, 30, 0), (1, 40, 0)],
        Some(50),
        None,
        vec![vec![slice(0, 0, 30)], vec![slice(1, 0, 40)]]
    )]
    #[case::packs_small_fragments(
        &[(0, 10, 0), (1, 20, 0), (2, 20, 0), (3, 30, 0)],
        Some(50),
        None,
        vec![vec![slice(0, 0, 10), slice(1, 0, 20), slice(2, 0, 20)], vec![slice(3, 0, 30)]]
    )]
    #[case::tail_joins_next_fragment(
        &[(0, 120, 0), (1, 10, 0), (2, 40, 0)],
        Some(50),
        None,
        vec![
            vec![slice(0, 0, 50)],
            vec![slice(0, 50, 50)],
            vec![slice(0, 100, 20), slice(1, 0, 10)],
            vec![slice(2, 0, 40)],
        ]
    )]
    #[case::exact_multiple_of_the_cap(
        &[(0, 100, 0), (1, 10, 0)],
        Some(50),
        None,
        vec![vec![slice(0, 0, 50)], vec![slice(0, 50, 50)], vec![slice(1, 0, 10)]]
    )]
    #[case::skips_zero_row_fragments(
        &[(0, 0, 0), (1, 10, 0), (2, 0, 0), (3, 10, 0)],
        Some(50),
        None,
        vec![vec![slice(1, 0, 10), slice(3, 0, 10)]]
    )]
    // Fragment 0 has 10 bytes per row, so bytes bind first; fragment 2 needs
    // no bytes, so rows bind.
    #[case::both_caps(
        &[(0, 40, 400), (1, 30, 30), (2, 30, 0), (3, 20, 0)],
        Some(50),
        Some(100),
        vec![
            vec![slice(0, 0, 10)],
            vec![slice(0, 10, 10)],
            vec![slice(0, 20, 10)],
            vec![slice(0, 30, 10)],
            vec![slice(1, 0, 30)],
            vec![slice(2, 0, 30), slice(3, 0, 20)],
        ]
    )]
    // A row over the byte cap is a split of its own.
    #[case::row_over_byte_cap(
        &[(0, 2, 300), (1, 1, 1)],
        None,
        Some(100),
        vec![vec![slice(0, 0, 1)], vec![slice(0, 1, 1)], vec![slice(1, 0, 1)]]
    )]
    fn packs_fragments(
        #[case] fragments: &[(u32, u64, u64)],
        #[case] max_rows: Option<u64>,
        #[case] max_bytes: Option<u64>,
        #[case] expected: Vec<Vec<FragmentSlice>>,
    ) {
        let fragments = fragments
            .iter()
            .map(|&(fragment_id, rows, bytes)| FragmentSize {
                fragment_id,
                rows,
                bytes,
            })
            .collect::<Vec<_>>();
        let options = SplitOptions {
            max_rows,
            max_bytes,
        };
        assert_eq!(pack(&fragments, options).unwrap(), expected);
    }

    #[rstest]
    #[case::at_budget(MAX_SPLITS * 10, None)]
    #[case::over_budget(
        MAX_SPLITS * 10 + 1,
        Some("cannot plan 100001 splits with max_rows=10, max_bytes=None")
    )]
    #[case::far_over_budget(1_000_000_000, Some("cannot plan 100000000 splits"))]
    fn refuses_split_count_over_budget(#[case] rows: u64, #[case] expected: Option<&str>) {
        let fragment = FragmentSize {
            fragment_id: 0,
            rows,
            bytes: 0,
        };
        let options = SplitOptions {
            max_rows: Some(10),
            max_bytes: None,
        };
        match (pack(&[fragment], options), expected) {
            (Ok(splits), None) => assert_eq!(splits.len() as u64, MAX_SPLITS),
            (Err(err), Some(expected)) => assert!(
                matches!(err, Error::InvalidInput { .. })
                    && err.to_string().contains(expected)
                    && err.to_string().contains("at most 100000 splits"),
                "{err}"
            ),
            (result, expected) => panic!("planned {result:?}, expected {expected:?}"),
        }
    }

    /// Four 30-row fragments whose zone map lets `id` predicates prune them.
    /// Fragment 0 keeps 10 live rows.
    async fn pruned_fragments() -> Dataset {
        let mut dataset = gen_batch()
            .col("id", array::step::<UInt64Type>())
            .into_ram_dataset(FragmentCount::from(4), FragmentRowCount::from(30))
            .await
            .unwrap();
        dataset.delete("id < 20").await.unwrap();
        dataset
            .create_index(
                &["id"],
                IndexType::ZoneMap,
                None,
                &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
                false,
            )
            .await
            .unwrap();
        dataset
    }

    fn id_scan(dataset: &Dataset, filter: Option<&str>) -> Scanner {
        let mut scanner = dataset.scan();
        scanner.project(&["id", "_rowaddr"]).unwrap();
        if let Some(filter) = filter {
            scanner.filter(filter).unwrap();
        }
        scanner
    }

    fn row_cap(max_rows: Option<u64>) -> SplitOptions {
        SplitOptions {
            max_rows,
            max_bytes: None,
        }
    }

    #[rstest]
    #[case::one_split_per_fragment(
        None,
        None,
        None,
        vec![
            vec![slice(0, 0, 30)],
            vec![slice(1, 0, 30)],
            vec![slice(2, 0, 30)],
            vec![slice(3, 0, 30)],
        ]
    )]
    // Counting only live rows would put fragments 0, 1 and 2 in one split.
    #[case::deleted_rows_count_toward_the_cap(
        None,
        None,
        Some(70),
        vec![vec![slice(0, 0, 30), slice(1, 0, 30)], vec![slice(2, 0, 30), slice(3, 0, 30)]]
    )]
    #[case::pruned_by_zone_map(
        None,
        Some("id >= 75"),
        None,
        vec![vec![slice(2, 0, 30)], vec![slice(3, 0, 30)]]
    )]
    #[case::scope_intersects_candidates(
        Some(vec![3, 0]),
        Some("id >= 75"),
        None,
        vec![vec![slice(3, 0, 30)]]
    )]
    #[case::empty_scope(Some(vec![]), None, None, vec![])]
    #[tokio::test]
    async fn plans_candidate_fragments(
        #[case] scope: Option<Vec<usize>>,
        #[case] filter: Option<&str>,
        #[case] max_rows: Option<u64>,
        #[case] expected: Vec<Vec<FragmentSlice>>,
    ) {
        let dataset = pruned_fragments().await;
        let mut scanner = id_scan(&dataset, filter);
        if let Some(scope) = scope {
            scanner.with_fragments(
                scope
                    .into_iter()
                    .map(|id| dataset.get_fragment(id).unwrap().metadata().clone())
                    .collect(),
            );
        }
        let splits = scanner.plan_splits(&row_cap(max_rows)).await.unwrap();
        assert_eq!(splits, expected);
    }

    async fn row_addrs(scanner: &Scanner) -> Vec<u64> {
        let batch = scanner.try_into_batch().await.unwrap();
        batch["_rowaddr"]
            .as_primitive::<UInt64Type>()
            .values()
            .to_vec()
    }

    #[rstest]
    #[case::unfiltered(None, false)]
    #[case::filtered(Some("id % 3 = 0"), false)]
    #[case::pruned(Some("id >= 50"), false)]
    // The zone map leaves out fragment 0's deleted rows, which this scan returns.
    #[case::deleted_rows(Some("id < 5 OR id >= 50"), true)]
    #[tokio::test]
    async fn splits_return_the_unsplit_scan(
        #[case] filter: Option<&str>,
        #[case] include_deleted_rows: bool,
    ) {
        let dataset = pruned_fragments().await;
        let scan = || {
            let mut scanner = id_scan(&dataset, filter);
            if include_deleted_rows {
                scanner
                    .project(&["id", "_rowid", "_rowaddr"])
                    .unwrap()
                    .include_deleted_rows()
                    .use_scalar_index(false);
            }
            scanner
        };
        let mut expected = row_addrs(&scan()).await;
        expected.sort_unstable();
        assert_eq!(include_deleted_rows, expected.contains(&0));

        let splits = scan().plan_splits(&row_cap(Some(25))).await.unwrap();
        assert!(splits.len() > 1);
        let mut scanned = Vec::new();
        for split in &splits {
            assert!(split.iter().map(|slice| slice.row_count).sum::<u64>() <= 25);
            let mut worker = scan();
            worker.with_fragment_slices(split).await.unwrap();
            scanned.extend(row_addrs(&worker).await);
        }
        scanned.sort_unstable();
        assert_eq!(scanned, expected);
    }

    #[tokio::test]
    async fn counts_bytes_of_read_columns() {
        let mut dataset = gen_batch()
            .col("id", array::step::<UInt64Type>())
            .into_ram_dataset(FragmentCount::from(3), FragmentRowCount::from(100))
            .await
            .unwrap();
        dataset
            .add_columns(
                NewColumnTransform::SqlExpressions(vec![("wide".into(), "id * 2".into())]),
                None,
                None,
            )
            .await
            .unwrap();
        // One fragment's `id` file fits the cap, but not with its `wide` file.
        let max_bytes = dataset
            .manifest
            .fragments
            .iter()
            .map(|fragment| fragment.files[0].file_size_bytes.get().unwrap().get())
            .max();
        let options = SplitOptions {
            max_rows: None,
            max_bytes,
        };
        let plan = async |dataset: &Dataset, columns: &[&str], filter: Option<&str>| {
            let mut scanner = dataset.scan();
            scanner.project(columns).unwrap();
            if let Some(filter) = filter {
                scanner.filter(filter).unwrap();
            }
            scanner.plan_splits(&options).await
        };
        let object_store = dataset.object_store(None).await.unwrap();
        object_store.io_stats_incremental();
        let narrow = plan(&dataset, &["id"], None).await.unwrap();
        let wide = plan(&dataset, &["id", "wide"], None).await.unwrap();
        // Without a filter to prune with, planning reads only the manifest.
        assert_eq!(object_store.io_stats_incremental().read_iops, 0);
        assert_eq!(narrow.len(), 3);
        assert!(wide.len() > narrow.len(), "{wide:?}");
        assert_eq!(
            plan(&dataset, &["id"], Some("wide >= 0")).await.unwrap(),
            wide
        );

        // An overlay is not counted, and only read files need a size.
        let mut manifest = dataset.manifest.as_ref().clone();
        let fragments = Arc::make_mut(&mut manifest.fragments);
        let data_file = fragments[0].files[0].clone();
        fragments[0].overlays.push(DataOverlayFile {
            data_file,
            coverage: OverlayCoverage::Shared(Arc::new(RoaringBitmap::from_iter([0u32]))),
            committed_version: dataset.version().version,
        });
        let file = &mut fragments[1].files[1];
        file.file_size_bytes = CachedFileSize::unknown();
        let path = file.path.clone();
        dataset.manifest = Arc::new(manifest);
        assert_eq!(plan(&dataset, &["id"], None).await.unwrap(), narrow);
        let err = plan(&dataset, &["id", "wide"], None).await.unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. })
                && err
                    .to_string()
                    .contains(&format!("data file {path} of fragment_id=1")),
            "{err}"
        );
    }

    #[rstest]
    #[case::zero_rows(|_: &Dataset| vec![], Some(0), None, "max_rows=0")]
    #[case::zero_bytes(|_: &Dataset| vec![], None, Some(0), "max_bytes=0")]
    #[case::repeated_fragment(
        |dataset: &Dataset| vec![dataset.manifest.fragments[1].clone(); 2],
        None,
        None,
        "fragment_id=1 more than once"
    )]
    #[case::unknown_fragment(
        |_: &Dataset| vec![Fragment::new(7)],
        None,
        None,
        "fragment_id=7, which is not in version"
    )]
    #[tokio::test]
    async fn rejects_invalid_requests(
        #[case] scope: fn(&Dataset) -> Vec<Fragment>,
        #[case] max_rows: Option<u64>,
        #[case] max_bytes: Option<u64>,
        #[case] expected: &str,
    ) {
        let dataset = pruned_fragments().await;
        let options = SplitOptions {
            max_rows,
            max_bytes,
        };
        let mut scanner = dataset.scan();
        let scope = scope(&dataset);
        if !scope.is_empty() {
            scanner.with_fragments(scope);
        }
        let err = scanner.plan_splits(&options).await.unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. }) && err.to_string().contains(expected),
            "{err}"
        );
    }

    /// Manifests from Lance 0.16 and earlier stay readable with a reused fragment ID.
    #[tokio::test]
    async fn rejects_duplicate_fragment_ids() {
        let mut dataset = pruned_fragments().await;
        let mut manifest = dataset.manifest.as_ref().clone();
        Arc::make_mut(&mut manifest.fragments)[2].id = 1;
        dataset.table_state.fragment_bitmap =
            Arc::new(manifest.fragments.iter().map(|f| f.id as u32).collect());
        dataset.manifest = Arc::new(manifest);
        let err = dataset
            .scan()
            .plan_splits(&SplitOptions::default())
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. })
                && err
                    .to_string()
                    .contains("more than one fragment with fragment_id=1"),
            "{err}"
        );
    }

    #[rstest]
    #[case::nearest(LanceFileVersion::Stable, |scanner: &mut Scanner| {
        scanner.nearest("vec", &Float32Array::from(vec![0.0; 4]), 1).unwrap();
    }, "nearest")]
    #[case::full_text_search(LanceFileVersion::Stable, |scanner: &mut Scanner| {
        scanner.full_text_search(FullTextSearchQuery::new("a".into())).unwrap();
    }, "full_text_search")]
    #[case::minhash_search(LanceFileVersion::Stable, |scanner: &mut Scanner| {
        scanner.minhash_search(MinHashQuery::new("a", "id")).unwrap();
    }, "minhash_search")]
    #[case::limit(LanceFileVersion::Stable, |scanner: &mut Scanner| {
        scanner.limit(Some(1), None).unwrap();
    }, "limit")]
    #[case::offset(LanceFileVersion::Stable, |scanner: &mut Scanner| {
        scanner.limit(None, Some(1)).unwrap();
    }, "offset")]
    #[case::order_by(LanceFileVersion::Stable, |scanner: &mut Scanner| {
        scanner.order_by(Some(vec![ColumnOrdering::asc_nulls_first("id".into())])).unwrap();
    }, "order_by")]
    #[case::aggregate(LanceFileVersion::Stable, |scanner: &mut Scanner| {
        scanner.aggregate(AggregateExpr::builder().count_star().build()).unwrap();
    }, "aggregate")]
    #[case::paginate(LanceFileVersion::Stable, |scanner: &mut Scanner| {
        scanner.paginate(PageRequest::new(NonZeroUsize::MIN));
    }, "paginate")]
    #[case::row_mask(LanceFileVersion::Stable, |scanner: &mut Scanner| {
        scanner.with_row_id_prefilter(RowAddrMask::from_allowed(RowAddrTreeMap::new()));
    }, "a row mask")]
    #[case::physical_row_selection(LanceFileVersion::Stable, |scanner: &mut Scanner| {
        scanner.with_physical_row_addr_prefilter(RowAddrTreeMap::new());
    }, "a physical row selection")]
    #[case::time_dependent_filter(LanceFileVersion::Stable, |scanner: &mut Scanner| {
        scanner.filter("id < 5 AND now() IS NOT NULL").unwrap();
    }, "now()")]
    #[case::time_dependent_projection(LanceFileVersion::Stable, |scanner: &mut Scanner| {
        scanner.project_with_transform(&[("id", "id"), ("started_at", "now()")]).unwrap();
    }, "now()")]
    #[case::time_dependent_projection_named_like_a_column(
        LanceFileVersion::Stable,
        |scanner: &mut Scanner| {
            scanner.project_with_transform(&[("id", "now()")]).unwrap();
        },
        "now()"
    )]
    #[case::legacy_storage(LanceFileVersion::Legacy, |_: &mut Scanner| {}, "legacy storage")]
    #[tokio::test]
    async fn refuses_what_splitting_would_change(
        #[case] storage: LanceFileVersion,
        #[case] configure: fn(&mut Scanner),
        #[case] expected: &str,
    ) {
        let dataset = gen_batch()
            .col("id", array::step::<UInt64Type>())
            .col("vec", array::rand_vec::<Float32Type>(Dimension::from(4)))
            .into_ram_dataset_with_params(
                FragmentCount::from(2),
                FragmentRowCount::from(10),
                Some(WriteParams {
                    max_rows_per_file: 10,
                    data_storage_version: Some(storage),
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        let mut scanner = dataset.scan();
        configure(&mut scanner);
        let err = scanner.plan_splits(&row_cap(Some(5))).await.unwrap_err();
        assert!(
            matches!(err, Error::NotSupported { .. }) && err.to_string().contains(expected),
            "{err}"
        );
    }
}
