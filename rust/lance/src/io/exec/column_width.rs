// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Per-column widths measured from the batches a scan has already produced.
//!
//! A schema fixes no width for strings, binary, lists, maps or dictionaries, so
//! [`super::utils::estimated_bytes_per_row`] reports nothing for them. This module
//! measures what they actually cost, using `get_array_memory_size` -- the same
//! quantity DataFusion reads from the other side of a join.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::{DataType, Schema as ArrowSchema};
use futures::{Stream, StreamExt};

use crate::dataset::Dataset;
use crate::session::caches::DSMetadataCache;
use lance_core::cache::{CacheKey, CacheKeySchema, KeyBuilder, LanceCache};
use lance_core::deepsize::DeepSizeOf;

// A shared manifest also covers older snapshots without a transaction UUID.
pub fn same_snapshot(source: &Dataset, target: &Dataset) -> bool {
    std::ptr::eq(source.manifest(), target.manifest())
        || source
            .snapshot_identity()
            .is_some_and(|id| target.snapshot_identity().as_ref() == Some(&id))
}

/// Arrow bytes and rows observed for one column, summed over batches.
///
/// A running total, not an average of per-batch rates: a batch's per-array
/// overhead is fixed, so small batches would skew the average.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ColumnBytes {
    bytes: u64,
    rows: u64,
}

impl ColumnBytes {
    /// Adds what one batch spent on one column.
    pub fn observe(&mut self, bytes: u64, rows: u64) {
        self.bytes += bytes;
        self.rows += rows;
    }

    /// Arrow bytes per row, or `None` when nothing has been observed.
    pub fn bytes_per_row(&self) -> Option<f64> {
        (self.rows > 0).then(|| self.bytes as f64 / self.rows as f64)
    }
}

/// A width measured from data, in Arrow bytes per row.
///
/// A later scan replaces this rather than adding to it; it measured a different
/// slice of the column, not more of this one.
#[derive(Clone, Copy, Debug, DeepSizeOf, PartialEq)]
pub struct MeasuredWidth(pub f64);

/// Cache key for one column's measured width. `DSMetadataCache` supplies the
/// dataset URI prefix.
///
/// Keyed by the manifest generation token as well as the version: a dataset
/// dropped and recreated at the same URI restarts its version history at 1, so a
/// version alone can name the earlier generation's data. Callers without a
/// generation token must not share widths at all. Named by column rather than
/// field id because [`measure`] works on whole top-level columns and the node
/// holds a bare Arrow schema.
///
/// `layout` is the column's Arrow type. One name can carry different types within a
/// version -- a partially projected struct, or a blob read as a descriptor rather
/// than its payload -- and a width measured on one says nothing about the other.
#[derive(Debug)]
pub struct MeasuredWidthKey<'a> {
    pub generation: &'a str,
    pub version: u64,
    pub column: &'a str,
    pub layout: &'a DataType,
}

fn write_layout_key(layout: &DataType, builder: &mut KeyBuilder) {
    match layout {
        DataType::Null => builder.write_variant(0),
        DataType::Boolean => builder.write_variant(1),
        DataType::Int8 => builder.write_variant(2),
        DataType::Int16 => builder.write_variant(3),
        DataType::Int32 => builder.write_variant(4),
        DataType::Int64 => builder.write_variant(5),
        DataType::UInt8 => builder.write_variant(6),
        DataType::UInt16 => builder.write_variant(7),
        DataType::UInt32 => builder.write_variant(8),
        DataType::UInt64 => builder.write_variant(9),
        DataType::Float16 => builder.write_variant(10),
        DataType::Float32 => builder.write_variant(11),
        DataType::Float64 => builder.write_variant(12),
        DataType::Utf8 => builder.write_variant(13),
        DataType::LargeUtf8 => builder.write_variant(14),
        DataType::Utf8View => builder.write_variant(15),
        DataType::Binary => builder.write_variant(16),
        DataType::LargeBinary => builder.write_variant(17),
        DataType::BinaryView => builder.write_variant(18),
        DataType::FixedSizeBinary(len) => {
            builder.write_variant(19);
            builder.write_i32(*len);
        }
        DataType::Date32 => builder.write_variant(20),
        DataType::Date64 => builder.write_variant(21),
        _ => {
            builder.write_variant(255);
            builder.write_str(&format!("{layout:?}"));
        }
    }
}

impl CacheKey for MeasuredWidthKey<'_> {
    type ValueType = MeasuredWidth;

    fn key(&self) -> Cow<'_, str> {
        Cow::Owned(format!(
            "column-width/{}/{:?}",
            self.version,
            (self.generation, self.column, self.layout)
        ))
    }

    fn type_name() -> &'static str {
        "MeasuredWidth"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.io.column-width.measured-width-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u64(self.version);
        builder.write_str(self.generation);
        builder.write_str(self.column);
        write_layout_key(self.layout, builder);
    }
}

#[derive(Clone, Debug)]
enum WidthEntry {
    Single(DataType, f64),
    Multiple(Vec<(DataType, f64)>),
}

/// Widths already measured for the top-level columns a node reports on.
///
/// Resolved once when the node is built, since `partition_statistics` is sync.
/// Empty on a cold cache, which leaves every column to what its schema fixes.
#[derive(Clone, Debug, Default)]
pub struct MeasuredWidths(HashMap<String, WidthEntry>);

impl MeasuredWidths {
    /// The width measured for `field`, if one has been for this exact layout.
    pub fn get(&self, field: &arrow_schema::Field) -> Option<f64> {
        match self.0.get(field.name().as_str())? {
            WidthEntry::Single(layout, width) => (layout == field.data_type()).then_some(*width),
            WidthEntry::Multiple(entries) => entries
                .iter()
                .find(|(layout, _)| layout == field.data_type())
                .map(|(_, width)| *width),
        }
    }

    /// True when nothing has been measured, so every column falls back.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn insert(&mut self, field: &arrow_schema::Field, width: f64) {
        let layout = field.data_type();
        if let Some(entry) = self.0.get_mut(field.name().as_str()) {
            match entry {
                WidthEntry::Single(existing_layout, existing_width) => {
                    if existing_layout == layout {
                        *existing_width = width;
                    } else {
                        let prev = (existing_layout.clone(), *existing_width);
                        *entry = WidthEntry::Multiple(vec![prev, (layout.clone(), width)]);
                    }
                }
                WidthEntry::Multiple(entries) => {
                    if let Some((_, existing_width)) = entries.iter_mut().find(|(l, _)| l == layout)
                    {
                        *existing_width = width;
                    } else {
                        entries.push((layout.clone(), width));
                    }
                }
            }
        } else {
            self.0.insert(
                field.name().clone(),
                WidthEntry::Single(layout.clone(), width),
            );
        }
    }
}

impl FromIterator<(arrow_schema::Field, f64)> for MeasuredWidths {
    fn from_iter<I: IntoIterator<Item = (arrow_schema::Field, f64)>>(widths: I) -> Self {
        let mut result = Self::default();
        for (field, width) in widths {
            result.insert(&field, width);
        }
        result
    }
}

/// The Arrow bytes each column of `batch` occupies, paired with its row count.
pub fn measure(batch: &RecordBatch) -> Vec<(u64, u64)> {
    let rows = batch.num_rows() as u64;
    batch
        .columns()
        .iter()
        .map(|column| (column.get_array_memory_size() as u64, rows))
        .collect()
}

/// Wraps a batch stream so what it decodes is measured and recorded on completion.
///
/// Records only when `representative`: a read that filtered, ranged or
/// index-selected its rows measured a sample, and a width published from one is
/// reused by later full scans. A scan abandoned early or failed records nothing
/// either, so a recorded width always describes a whole column.
pub fn measuring<S, E>(
    stream: S,
    cache: Arc<DSMetadataCache>,
    version: u64,
    generation: Option<Arc<str>>,
    schema: Arc<ArrowSchema>,
    representative: bool,
) -> impl Stream<Item = Result<RecordBatch, E>>
where
    S: Stream<Item = Result<RecordBatch, E>> + Send + Unpin + 'static,
    E: Send + 'static,
{
    let totals = vec![ColumnBytes::default(); schema.fields().len()];
    futures::stream::unfold(Some((stream, totals)), move |state| {
        let cache = cache.clone();
        let generation = generation.clone();
        let schema = schema.clone();
        async move {
            let (mut inner, mut totals) = state?;
            match inner.next().await {
                Some(Ok(batch)) => {
                    for (total, (bytes, rows)) in totals.iter_mut().zip(measure(&batch)) {
                        total.observe(bytes, rows);
                    }
                    Some((Ok(batch), Some((inner, totals))))
                }
                Some(Err(error)) => Some((Err(error), None)),
                None => {
                    // A read that selected rows saw a sample, not the column. Its
                    // width would be published as the column's and reused by a full
                    // scan, which is how a narrow filtered read under-reports a wide
                    // column by orders of magnitude.
                    if representative && let Some(generation) = generation.as_deref() {
                        record(&cache, version, generation, &schema, &totals).await;
                    }
                    None
                }
            }
        }
    })
}

/// Writes what a completed scan measured into the dataset's cache, keeping the
/// larger of an existing and an incoming width. A column that produced no rows
/// records nothing rather than recording a zero.
pub async fn record(
    cache: &LanceCache,
    version: u64,
    generation: &str,
    schema: &ArrowSchema,
    totals: &[ColumnBytes],
) {
    for (field, total) in schema.fields().iter().zip(totals) {
        let Some(width) = total.bytes_per_row() else {
            continue;
        };
        let key = MeasuredWidthKey {
            generation,
            version,
            column: field.name(),
            layout: field.data_type(),
        };
        // Two observations of one column can disagree -- partitions of a read, or
        // successive reads of different rows -- and a plain insert lets whichever
        // finished last speak for the column. Keep the larger: an over-reported
        // side is merely not collected, while an under-reported one is collected
        // and holds memory proportional to the data it actually carries.
        let width = match cache.get_with_key(&key).await {
            Some(seen) => width.max(seen.0),
            None => width,
        };
        cache
            .insert_with_key(&key, Arc::new(MeasuredWidth(width)))
            .await;
    }
}

/// Reads back the widths already measured for `fields` of this dataset version.
/// A field whose layout differs from the measured one misses, which is correct:
/// the width described the other layout.
pub async fn resolve<'a>(
    cache: &LanceCache,
    version: u64,
    generation: Option<&str>,
    fields: impl Iterator<Item = &'a arrow_schema::Field>,
) -> MeasuredWidths {
    let Some(generation) = generation else {
        return MeasuredWidths::default();
    };
    let mut widths = MeasuredWidths::default();
    for field in fields {
        let key = MeasuredWidthKey {
            generation,
            version,
            column: field.name(),
            layout: field.data_type(),
        };
        if let Some(measured) = cache.get_with_key(&key).await {
            widths.insert(field, measured.0);
        }
    }
    widths
}

#[cfg(test)]
mod tests {
    use crate::session::Session;
    use std::sync::Arc;

    use arrow_array::{Int32Array, StringArray};
    use arrow_schema::{DataType, Field, Schema};

    use super::*;

    fn test_batch() -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("name", DataType::Utf8, false),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(StringArray::from(vec!["a", "bb", "ccc"])),
            ],
        )
        .unwrap()
    }

    /// The point of measuring: a string column has a real width, and it is the one
    /// the batch actually occupies rather than anything the schema could predict.
    #[test]
    fn a_string_column_is_measured_from_the_batch() {
        let batch = test_batch();

        let measured = measure(&batch);

        assert_eq!(measured.len(), 2, "one entry per column");
        let (name_bytes, rows) = measured[1];
        assert_eq!(rows, 3);
        assert_eq!(name_bytes, batch.column(1).get_array_memory_size() as u64);
        assert!(name_bytes > 0, "a string column must not measure as free");
    }

    /// Batches of different sizes must combine into one width over their total rows.
    /// The rates here differ on purpose -- 10 B/row then 2 B/row -- so that an
    /// unweighted average of the two, 6.0, cannot pass for the right answer.
    #[test]
    fn widths_accumulate_across_batches_by_total_rows() {
        let mut column = ColumnBytes::default();
        column.observe(1000, 100);
        column.observe(600, 300);

        assert_eq!(column.bytes_per_row(), Some(4.0));
    }

    /// A width belongs to the version and the field it was measured on. Reading it
    /// back for any other one must miss: a later version may have rewritten the
    /// column, and a different field is simply different data.
    #[tokio::test]
    async fn a_measured_width_is_scoped_to_its_version_and_field() {
        let cache = lance_core::cache::LanceCache::with_capacity(1024 * 1024);
        let name = arrow_schema::Field::new("name", DataType::Utf8, false);
        let key = MeasuredWidthKey {
            generation: "etag-a",
            version: 3,
            column: name.name(),
            layout: name.data_type(),
        };
        cache
            .insert_with_key(&key, std::sync::Arc::new(MeasuredWidth(12.5)))
            .await;

        let hit = cache.get_with_key(&key).await;
        assert_eq!(hit.map(|width| width.0), Some(12.5));

        for miss in [
            MeasuredWidthKey {
                generation: "etag-b",
                version: 3,
                column: name.name(),
                layout: name.data_type(),
            },
            MeasuredWidthKey {
                generation: "etag-a",
                version: 4,
                column: name.name(),
                layout: name.data_type(),
            },
            MeasuredWidthKey {
                generation: "etag-a",
                version: 3,
                column: "title",
                layout: name.data_type(),
            },
        ] {
            assert!(
                cache.get_with_key(&miss).await.is_none(),
                "{miss:?} must not read back the width measured for {key:?}"
            );
        }
    }

    /// A dataset recreated at the same URI and version is a different
    /// generation. Its widths must not come from the dataset that used to live
    /// there, and a read with no generation token must not publish at all.
    #[tokio::test]
    async fn a_measured_width_is_not_shared_across_generations() {
        use futures::TryStreamExt;

        let cache = Arc::new(
            Session::new(0, 1024 * 1024, Default::default())
                .metadata_cache()
                .for_dataset("memory://"),
        );
        let batch = test_batch();
        let schema = batch.schema();
        let field = schema.field_with_name("name").unwrap().clone();
        let read = |generation| {
            measuring(
                futures::stream::iter(vec![Ok::<_, ()>(batch.clone())]),
                cache.clone(),
                1,
                generation,
                schema.clone(),
                true,
            )
            .try_collect::<Vec<_>>()
        };

        read(Some(Arc::from("first-generation"))).await.unwrap();
        assert!(
            resolve(&cache, 1, Some("first-generation"), [&field].into_iter())
                .await
                .get(&field)
                .is_some(),
            "the scanned generation must be able to read its own width"
        );
        assert_eq!(
            resolve(&cache, 1, Some("second-generation"), [&field].into_iter())
                .await
                .get(&field),
            None,
            "a recreated dataset version must not inherit the old width"
        );

        // Generation tokens are opaque and column names can contain slashes.
        // Treating the fields as raw path segments would let these two keys
        // alias each other.
        let layout = DataType::Utf8;
        let slashed_generation = MeasuredWidthKey {
            generation: "a/b",
            version: 1,
            column: "c",
            layout: &layout,
        };
        let slashed_column = MeasuredWidthKey {
            generation: "a",
            version: 1,
            column: "b/c",
            layout: &layout,
        };
        cache
            .insert_with_key(&slashed_generation, Arc::new(MeasuredWidth(7.0)))
            .await;
        assert!(
            cache.get_with_key(&slashed_column).await.is_none(),
            "slash-containing generation and column pairs must not share a cache entry"
        );

        read(None).await.unwrap();
        assert_eq!(
            resolve(&cache, 1, None, [&field].into_iter())
                .await
                .get(&field),
            None,
            "a read without a generation token must not publish a shared width"
        );
    }

    /// Two observations of one column share a cache key: partitions of a read, or
    /// successive reads over different rows. A plain insert lets the last finisher
    /// speak for the column, so a stream of 4 KB values would be replaced by one of
    /// single characters. The larger width wins, because under-reporting is what
    /// gets a large side collected.
    #[tokio::test]
    async fn a_narrow_observation_does_not_shrink_a_wider_one() {
        use futures::TryStreamExt;
        let cache = Arc::new(
            Session::new(0, 1024 * 1024, Default::default())
                .metadata_cache()
                .for_dataset("memory://"),
        );
        let field = arrow_schema::Field::new("text", DataType::Utf8, false);
        let schema = Arc::new(ArrowSchema::new(vec![field.clone()]));
        let wide = "x".repeat(4_096);
        for value in [wide.as_str(), "a"] {
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(arrow_array::StringArray::from(vec![value; 10]))],
            )
            .unwrap();
            measuring(
                futures::stream::iter(vec![Ok::<_, ()>(batch)]),
                cache.clone(),
                3,
                Some(Arc::from("etag-a")),
                schema.clone(),
                true,
            )
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        }
        let cached = resolve(&cache, 3, Some("etag-a"), [&field].into_iter())
            .await
            .get(&field)
            .unwrap();
        assert!(
            cached > 1_000.0,
            "the 4 KB stream's width must survive the narrow one, got {cached}"
        );
    }

    /// One column name can carry different Arrow layouts within a dataset version
    /// -- a partly projected struct, or a blob read as a descriptor rather than its
    /// payload. A width measured on one says nothing about the other, so reading it
    /// back under a different layout must miss.
    #[tokio::test]
    async fn a_width_is_not_reused_across_layouts() {
        use arrow_schema::Field;

        let cache = lance_core::cache::LanceCache::with_capacity(1024 * 1024);
        let descriptor = Field::new("blob", DataType::UInt64, false);
        let payload = Field::new("blob", DataType::LargeBinary, false);

        cache
            .insert_with_key(
                &MeasuredWidthKey {
                    generation: "etag-a",
                    version: 1,
                    column: descriptor.name(),
                    layout: descriptor.data_type(),
                },
                std::sync::Arc::new(MeasuredWidth(8.0)),
            )
            .await;

        let same = resolve(&cache, 1, Some("etag-a"), [&descriptor].into_iter()).await;
        assert_eq!(same.get(&descriptor), Some(8.0));

        let other = resolve(&cache, 1, Some("etag-a"), [&payload].into_iter()).await;
        assert_eq!(
            other.get(&payload),
            None,
            "a descriptor's width must not be billed as a payload's"
        );
    }

    /// Dividing by a zero row count yields infinity or NaN, and either one would be
    /// billed as a width. Nothing observed means nothing to report.
    #[test]
    fn an_unobserved_column_has_no_width() {
        assert_eq!(ColumnBytes::default().bytes_per_row(), None);

        let mut empty = ColumnBytes::default();
        empty.observe(4096, 0);
        assert_eq!(empty.bytes_per_row(), None);
    }

    #[test]
    fn measured_widths_distinguishes_multiple_layouts_for_same_column_name() {
        let f_utf8 = arrow_schema::Field::new("col", DataType::Utf8, true);
        let f_bin = arrow_schema::Field::new("col", DataType::LargeBinary, true);
        let f_int = arrow_schema::Field::new("col", DataType::Int64, true);
        let widths: MeasuredWidths = [(f_utf8.clone(), 42.0), (f_bin.clone(), 1024.0)]
            .into_iter()
            .collect();
        assert_eq!(widths.get(&f_utf8), Some(42.0));
        assert_eq!(widths.get(&f_bin), Some(1024.0));
        assert_eq!(widths.get(&f_int), None);
    }
}
