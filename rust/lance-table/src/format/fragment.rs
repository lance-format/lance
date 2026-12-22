// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{HashMap, HashSet};
use std::num::NonZero;
use std::sync::Arc;

use bytes::Bytes;
use lance_core::Error;
use lance_core::deepsize::DeepSizeOf;
use lance_file::version::ConcreteFileVersion;
use lance_io::object_store::ObjectStore;
use lance_io::utils::CachedFileSize;
use object_store::path::Path;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::overlay::{DataOverlayFile, TOMBSTONE_FIELD_ID, sort_overlays_newest_last};
use super::row_ids::{
    ROW_CREATED_AT_VERSION_FIELD_ID, ROW_ID_FIELD_ID, ROW_LAST_UPDATED_AT_VERSION_FIELD_ID,
    RowIdMeta,
};
use crate::format::pb;
use crate::io::deletion::DELETIONS_DIR;

use crate::rowids::version::{
    RowDatasetVersionMeta, created_at_version_meta_to_pb, last_updated_at_version_meta_to_pb,
};
use lance_core::datatypes::Schema;
use lance_core::error::Result;

/// Lance Data File
///
/// A data file is one piece of file storing data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DataFile {
    /// Path relative to the data directory selected by `base_id`.
    pub path: String,
    /// The ids of fields in this file.
    ///
    /// When identical across many fragments (common case), multiple `DataFile`
    /// instances share a single heap allocation via `Arc`, significantly
    /// reducing manifest memory for large tables.
    pub fields: Arc<[i32]>,
    /// The offsets of the fields listed in `fields`, empty in v1 files
    ///
    /// Note that -1 is a possibility and it indicates that the field has
    /// no top-level column in the file.
    ///
    /// Columns that lack a field id may still exist as extra entries in
    /// `column_indices`; such columns are ignored by field-id–based projection.
    /// For example, some fields, such as blob fields, occupy multiple
    /// columns in the file but only have a single field id.
    pub column_indices: Arc<[i32]>,
    /// The major version of the file format used to write this file.
    pub file_major_version: u32,
    /// The minor version of the file format used to write this file.
    pub file_minor_version: u32,

    /// The size of the file in bytes, if known.
    pub file_size_bytes: CachedFileSize,

    /// The metadata suffix size in bytes, if known.
    ///
    /// The suffix starts at global buffer 0, which holds the `FileDescriptor`,
    /// and ends at EOF. Readers treat this as an advisory hint and use the file
    /// footer as authoritative. `None` preserves the footer-directed open path
    /// used for older manifests.
    pub file_metadata_size_bytes: Option<NonZero<u64>>,

    /// The base path of the datafile, when the datafile is outside the dataset.
    pub base_id: Option<u32>,
}

impl DeepSizeOf for DataFile {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.path.deep_size_of_children(context)
            + self.fields.deep_size_of_children(context)
            + self.column_indices.deep_size_of_children(context)
    }
}

// Custom Serialize: convert Arc<[i32]> to slice for transparent JSON output
impl Serialize for DataFile {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut s = serializer.serialize_struct("DataFile", 8)?;
        s.serialize_field("path", &self.path)?;
        s.serialize_field("fields", self.fields.as_ref())?;
        s.serialize_field("column_indices", self.column_indices.as_ref())?;
        s.serialize_field("file_major_version", &self.file_major_version)?;
        s.serialize_field("file_minor_version", &self.file_minor_version)?;
        s.serialize_field("file_size_bytes", &self.file_size_bytes)?;
        s.serialize_field("file_metadata_size_bytes", &self.file_metadata_size_bytes)?;
        s.serialize_field("base_id", &self.base_id)?;
        s.end()
    }
}

// Custom Deserialize: read Vec<i32> and convert to Arc<[i32]>
impl<'de> Deserialize<'de> for DataFile {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct DataFileHelper {
            path: String,
            fields: Vec<i32>,
            #[serde(default)]
            column_indices: Vec<i32>,
            #[serde(default)]
            file_major_version: u32,
            #[serde(default)]
            file_minor_version: u32,
            file_size_bytes: CachedFileSize,
            file_metadata_size_bytes: Option<NonZero<u64>>,
            base_id: Option<u32>,
        }

        let helper = DataFileHelper::deserialize(deserializer)?;
        Ok(Self {
            path: helper.path,
            fields: Arc::from(helper.fields),
            column_indices: Arc::from(helper.column_indices),
            file_major_version: helper.file_major_version,
            file_minor_version: helper.file_minor_version,
            file_size_bytes: helper.file_size_bytes,
            file_metadata_size_bytes: helper.file_metadata_size_bytes,
            base_id: helper.base_id,
        })
    }
}

impl DataFile {
    /// Resolve this manifest path in its data directory using the file's backing store.
    #[doc(hidden)]
    pub fn path_in(&self, directory: Path, store: &ObjectStore) -> Path {
        Self::resolve_path(directory, &self.path, store)
    }

    /// Resolve a path using the same rules as manifest data files.
    #[doc(hidden)]
    pub fn resolve_path(mut directory: Path, path: &str, store: &ObjectStore) -> Path {
        if path.contains('/') && store.uses_opendal_path_encoding() {
            // Older OpenDAL adapters decoded a slash in the joined part as
            // a separator. Use those same nested keys without encoding it.
            directory.extend(path.split('/'));
            directory
        } else {
            // Native stores retain the escaped separator as part of the key.
            directory.join(path)
        }
    }

    /// Create a `DataFile` and encode its exact format version for manifest storage.
    pub fn new(
        path: impl Into<String>,
        fields: Vec<i32>,
        column_indices: Vec<i32>,
        file_version: ConcreteFileVersion,
        file_size_bytes: Option<NonZero<u64>>,
        base_id: Option<u32>,
    ) -> Self {
        let (file_major_version, file_minor_version) = file_version.to_data_file_numbers();
        Self {
            path: path.into(),
            fields: Arc::from(fields),
            column_indices: Arc::from(column_indices),
            file_major_version,
            file_minor_version,
            file_size_bytes: file_size_bytes.into(),
            file_metadata_size_bytes: None,
            base_id,
        }
    }

    /// Create a new `DataFile` whose fields and column indices will be set later.
    pub fn new_unstarted(path: impl Into<String>, file_version: ConcreteFileVersion) -> Self {
        let (file_major_version, file_minor_version) = file_version.to_data_file_numbers();
        Self {
            path: path.into(),
            fields: Arc::from([]),
            column_indices: Arc::from([]),
            file_major_version,
            file_minor_version,
            file_size_bytes: Default::default(),
            file_metadata_size_bytes: None,
            base_id: None,
        }
    }

    pub fn new_legacy_from_fields(
        path: impl Into<String>,
        fields: Vec<i32>,
        base_id: Option<u32>,
    ) -> Self {
        Self::new(path, fields, vec![], ConcreteFileVersion::V1, None, base_id)
    }

    pub fn new_legacy(
        path: impl Into<String>,
        schema: &Schema,
        file_size_bytes: Option<NonZero<u64>>,
        base_id: Option<u32>,
    ) -> Self {
        let mut field_ids = schema.field_ids();
        field_ids.sort();
        Self::new(
            path,
            field_ids,
            vec![],
            ConcreteFileVersion::V1,
            file_size_bytes,
            base_id,
        )
    }

    pub fn schema(&self, full_schema: &Schema) -> Schema {
        self.schema_filtered(full_schema, |_| true)
    }

    /// [`Self::schema`] restricted to the top-level fields of `full_schema` that
    /// `keep` accepts. Rejected fields are not cloned, except in legacy v1 files.
    pub fn schema_filtered(
        &self,
        full_schema: &Schema,
        keep: impl Fn(&lance_core::datatypes::Field) -> bool,
    ) -> Schema {
        // Structural field IDs describe physical headers in V2.0 and may also
        // appear with column_index=-1 in older V2.1+ manifests. They do not, by
        // themselves, mean that every child in the current dataset schema is
        // present in this file. In particular, a struct can retain its ID while
        // schema evolution replaces its last old child with a new one.
        fn project_field(
            field: &lance_core::datatypes::Field,
            mapped_columns: &HashSet<i32>,
            is_v2_0: bool,
        ) -> Option<lance_core::datatypes::Field> {
            // Older writers ignored some truthy packed values and stored the
            // children separately. Their mapped children still belong to this file.
            if field.is_blob() || (field.is_packed_struct() && mapped_columns.contains(&field.id)) {
                return mapped_columns.contains(&field.id).then(|| field.clone());
            }

            let children = field
                .children
                .iter()
                .filter_map(|child| project_field(child, mapped_columns, is_v2_0))
                .collect::<Vec<_>>();
            if !children.is_empty() {
                return Some(lance_core::datatypes::Field {
                    children,
                    ..field.clone()
                });
            }

            if field.children.is_empty() && mapped_columns.contains(&field.id) {
                return Some(field.clone());
            }

            // V2.0 stores a physical header for structural fields. Keep that
            // header to preserve the parent's row count and validity, but leave
            // its children empty so missing descendants are null-filled by the
            // fragment reader instead of being added to this file's projection.
            if is_v2_0 && mapped_columns.contains(&field.id) {
                return Some(lance_core::datatypes::Field {
                    children: Vec::new(),
                    ..field.clone()
                });
            }
            None
        }

        if self.uses_v1_data_file_encoding() {
            let mut schema = full_schema.project_by_ids(&self.fields, false);
            schema.fields.retain(|field| keep(field));
            return schema;
        }
        fn collect_ids(field: &lance_core::datatypes::Field, ids: &mut HashSet<i32>) {
            ids.insert(field.id);
            for child in &field.children {
                collect_ids(child, ids);
            }
        }

        let kept = full_schema
            .fields
            .iter()
            .filter(|field| keep(field))
            .collect::<Vec<_>>();
        // Only ids under kept fields are looked up, so a narrow selection of a
        // wide file only hashes the ids it can use.
        let kept_ids = (kept.len() < full_schema.fields.len()).then(|| {
            let mut ids = HashSet::new();
            kept.iter().for_each(|field| collect_ids(field, &mut ids));
            ids
        });
        let mapped_columns = self
            .fields
            .iter()
            .zip(self.column_indices.iter())
            .filter(|(field_id, column_index)| {
                **column_index >= 0
                    && kept_ids
                        .as_ref()
                        .is_none_or(|kept_ids| kept_ids.contains(field_id))
            })
            .map(|(field_id, _)| *field_id)
            .collect::<HashSet<_>>();
        let is_v2_0 = matches!(
            (self.file_major_version, self.file_minor_version),
            (0, 3) | (2, 0)
        );
        Schema {
            fields: kept
                .into_iter()
                .filter_map(|field| project_field(field, &mapped_columns, is_v2_0))
                .collect(),
            metadata: full_schema.metadata.clone(),
        }
    }

    /// The ids of the fields this file answers for in a `DataReplacement`:
    /// those of [`Self::schema`], which adds a nested parent with no column
    /// of its own, and every id in [`Self::fields`].
    pub fn covered_field_ids(&self, full_schema: &Schema) -> HashSet<i32> {
        self.schema(full_schema)
            .field_ids()
            .into_iter()
            .chain(self.fields.iter().copied())
            .collect()
    }

    fn uses_v1_data_file_encoding(&self) -> bool {
        self.file_major_version == 0 && self.file_minor_version < 3
    }

    /// Decode the exact file version stored in this `DataFile` metadata.
    pub fn file_version(&self) -> Result<ConcreteFileVersion> {
        ConcreteFileVersion::from_data_file_numbers(
            self.file_major_version,
            self.file_minor_version,
        )
    }

    pub fn validate(&self, base_path: &Path) -> Result<()> {
        if self.uses_v1_data_file_encoding() {
            // A tombstone marks a field superseded by a later data file. It is
            // not a field id, so it carries no ordering; the live ids around it
            // must still be sorted and distinct.
            let live: Vec<i32> = self
                .fields
                .iter()
                .copied()
                .filter(|field| *field != TOMBSTONE_FIELD_ID)
                .collect();
            if !live.windows(2).all(|w| w[0] < w[1]) {
                return Err(Error::corrupt_file(
                    base_path.clone().join(self.path.clone()),
                    "contained unsorted or duplicate field ids",
                ));
            }
        } else if self.column_indices.len() < self.fields.len() {
            // Every recorded field id must have a column index, but not every column needs
            // to be associated with a field id (extra columns are allowed).
            return Err(Error::corrupt_file(
                base_path.clone().join(self.path.clone()),
                "contained fewer column_indices than fields",
            ));
        }
        Ok(())
    }
}

impl From<&DataFile> for pb::DataFile {
    fn from(df: &DataFile) -> Self {
        Self {
            path: df.path.clone(),
            fields: df.fields.to_vec(),
            column_indices: df.column_indices.to_vec(),
            file_major_version: df.file_major_version,
            file_minor_version: df.file_minor_version,
            file_size_bytes: df.file_size_bytes.get().map_or(0, |v| v.get()),
            base_id: df.base_id,
            file_metadata_size_bytes: df.file_metadata_size_bytes.map_or(0, NonZero::get),
        }
    }
}

impl TryFrom<pb::DataFile> for DataFile {
    type Error = Error;

    fn try_from(proto: pb::DataFile) -> Result<Self> {
        Ok(Self {
            path: proto.path,
            fields: Arc::from(proto.fields),
            column_indices: Arc::from(proto.column_indices),
            file_major_version: proto.file_major_version,
            file_minor_version: proto.file_minor_version,
            file_size_bytes: CachedFileSize::new(proto.file_size_bytes),
            base_id: proto.base_id,
            file_metadata_size_bytes: NonZero::new(proto.file_metadata_size_bytes),
        })
    }
}

/// Interns repeated data so that fragments with identical content share a
/// single heap allocation via `Arc`.
///
/// At 20M fragments the deduplication typically saves multiple GB of heap
/// because every fragment in a homogeneous table carries the same field list,
/// and post-compaction fragments share identical version metadata bytes.
///
/// Uses a `Vec`-based linear scan when the cache is small (<=16 entries)
/// and upgrades to `HashMap` for larger caches. In the common homogeneous
/// case (1-3 unique values), linear scan avoids per-fragment hashing overhead.
#[derive(Default)]
pub struct DataFileFieldInterner {
    fields: InternCache<i32>,
    column_indices: InternCache<i32>,
    inline_bytes: InternCache<u8>,
}

/// A cache that uses linear scan for small sizes and HashSet for large.
/// The threshold is chosen so that scan + compare is cheaper than hash for
/// typical payload sizes (20-200 bytes).
enum InternCache<T: Eq + std::hash::Hash + Clone> {
    Small(Vec<Arc<[T]>>),
    Large(HashSet<Arc<[T]>>),
}

const INTERN_CACHE_UPGRADE_THRESHOLD: usize = 16;

impl<T: Eq + std::hash::Hash + Clone> Default for InternCache<T> {
    fn default() -> Self {
        Self::Small(Vec::new())
    }
}

impl<T: Eq + std::hash::Hash + Clone> InternCache<T> {
    fn intern(&mut self, v: Vec<T>) -> Arc<[T]> {
        match self {
            Self::Small(entries) => {
                for existing in entries.iter() {
                    if existing.as_ref() == v.as_slice() {
                        return existing.clone();
                    }
                }
                let arc: Arc<[T]> = Arc::from(v);
                entries.push(arc.clone());
                if entries.len() > INTERN_CACHE_UPGRADE_THRESHOLD {
                    let set: HashSet<Arc<[T]>> = entries.drain(..).collect();
                    *self = Self::Large(set);
                }
                arc
            }
            Self::Large(set) => {
                if let Some(existing) = set.get(v.as_slice()) {
                    existing.clone()
                } else {
                    let arc: Arc<[T]> = Arc::from(v);
                    set.insert(arc.clone());
                    arc
                }
            }
        }
    }
}

impl DataFileFieldInterner {
    /// Intern a `RowDatasetVersionMeta`, deduplicating inline byte payloads.
    /// Accepts the protobuf oneof value directly to avoid an intermediate
    /// `Arc<[u8]>` allocation that would need to be `.to_vec()`'d for the key lookup.
    fn intern_last_updated_version_meta(
        cache: &mut InternCache<u8>,
        pb: pb::data_fragment::LastUpdatedAtVersionSequence,
    ) -> Result<RowDatasetVersionMeta> {
        match pb {
            pb::data_fragment::LastUpdatedAtVersionSequence::InlineLastUpdatedAtVersions(data) => {
                Ok(RowDatasetVersionMeta::Inline(cache.intern(data)))
            }
            pb::data_fragment::LastUpdatedAtVersionSequence::ColumnLastUpdatedAtVersions(_) => {
                Ok(RowDatasetVersionMeta::Column)
            }
        }
    }

    /// Intern a `RowDatasetVersionMeta`, deduplicating inline byte payloads.
    fn intern_created_version_meta(
        cache: &mut InternCache<u8>,
        pb: pb::data_fragment::CreatedAtVersionSequence,
    ) -> Result<RowDatasetVersionMeta> {
        match pb {
            pb::data_fragment::CreatedAtVersionSequence::InlineCreatedAtVersions(data) => {
                Ok(RowDatasetVersionMeta::Inline(cache.intern(data)))
            }
            pb::data_fragment::CreatedAtVersionSequence::ColumnCreatedAtVersions(_) => {
                Ok(RowDatasetVersionMeta::Column)
            }
        }
    }

    /// Convert a protobuf `DataFile`, interning `fields` and `column_indices`.
    pub fn intern_data_file(&mut self, proto: pb::DataFile) -> Result<DataFile> {
        Ok(DataFile {
            path: proto.path,
            fields: self.fields.intern(proto.fields),
            column_indices: self.column_indices.intern(proto.column_indices),
            file_major_version: proto.file_major_version,
            file_minor_version: proto.file_minor_version,
            file_size_bytes: CachedFileSize::new(proto.file_size_bytes),
            base_id: proto.base_id,
            file_metadata_size_bytes: NonZero::new(proto.file_metadata_size_bytes),
        })
    }

    /// Convert a protobuf `DataFragment`, interning fields and version metadata.
    pub fn intern_fragment(&mut self, p: pb::DataFragment) -> Result<Fragment> {
        let physical_rows = if p.physical_rows > 0 {
            Some(p.physical_rows as usize)
        } else {
            None
        };
        let last_updated_at_version_meta = p
            .last_updated_at_version_sequence
            .map(|pb| Self::intern_last_updated_version_meta(&mut self.inline_bytes, pb))
            .transpose()?;
        let created_at_version_meta = p
            .created_at_version_sequence
            .map(|pb| Self::intern_created_version_meta(&mut self.inline_bytes, pb))
            .transpose()?;
        Ok(Fragment {
            id: p.id,
            files: p
                .files
                .into_iter()
                .map(|f| self.intern_data_file(f))
                .collect::<Result<_>>()?,
            overlays: {
                let mut overlays = p
                    .overlays
                    .into_iter()
                    .map(DataOverlayFile::try_from)
                    .collect::<Result<Vec<_>>>()?;
                sort_overlays_newest_last(&mut overlays);
                overlays
            },
            deletion_file: p.deletion_file.map(DeletionFile::try_from).transpose()?,
            row_id_meta: p.row_id_sequence.map(RowIdMeta::try_from).transpose()?,
            physical_rows,
            last_updated_at_version_meta,
            created_at_version_meta,
            clustering_id: p.clustering_id,
            metadata: p.metadata,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, DeepSizeOf)]
#[serde(rename_all = "lowercase")]
pub enum DeletionFileType {
    Array,
    Bitmap,
}

impl DeletionFileType {
    // TODO: pub(crate)
    pub fn suffix(&self) -> &str {
        match self {
            Self::Array => "arrow",
            Self::Bitmap => "bin",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, DeepSizeOf)]
pub struct DeletionFile {
    pub read_version: u64,
    pub id: u64,
    pub file_type: DeletionFileType,
    /// Number of deleted rows in this file. If None, this is unknown.
    pub num_deleted_rows: Option<usize>,
    pub base_id: Option<u32>,
    /// Path under `_deletions/`, relative to the dataset root selected by `base_id`.
    /// When `None`, the path is derived via [`deletion_file_path`](crate::io::deletion::deletion_file_path).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    /// The serialized Roaring bitmap of deleted row offsets, when the deletion
    /// vector is stored in the manifest rather than in a file. `Bytes`, so the
    /// many clones of a fragment share it instead of copying it.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "inline_deletion_bytes"
    )]
    pub inline: Option<Bytes>,
}

impl<'de> Deserialize<'de> for DeletionFile {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct DeletionFileHelper {
            read_version: u64,
            id: u64,
            file_type: DeletionFileType,
            num_deleted_rows: Option<usize>,
            base_id: Option<u32>,
            #[serde(default)]
            path: Option<String>,
            #[serde(default, with = "inline_deletion_bytes")]
            inline: Option<Bytes>,
        }

        let helper = DeletionFileHelper::deserialize(deserializer)?;
        let deletion_file = Self {
            read_version: helper.read_version,
            id: helper.id,
            file_type: helper.file_type,
            num_deleted_rows: helper.num_deleted_rows,
            base_id: helper.base_id,
            path: helper.path,
            inline: helper.inline,
        };
        deletion_file
            .check_location()
            .map_err(serde::de::Error::custom)?;
        Ok(deletion_file)
    }
}

/// `Option<Bytes>` as serde sees a byte sequence, without the `serde` feature of `bytes`.
mod inline_deletion_bytes {
    use super::*;

    pub fn serialize<S: Serializer>(
        value: &Option<Bytes>,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        match value {
            Some(bytes) => serializer.serialize_some(&bytes[..]),
            None => serializer.serialize_none(),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Option<Bytes>, D::Error> {
        Option::<Vec<u8>>::deserialize(deserializer).map(|bytes| bytes.map(Bytes::from))
    }
}

impl DeletionFile {
    /// Whether the deletion vector lives in the manifest, so no file exists for it.
    pub fn is_inline(&self) -> bool {
        self.inline.is_some()
    }

    pub fn uses_derived_path(&self) -> bool {
        self.path.is_none() && !self.is_inline()
    }

    pub fn validate_location(&self) -> Result<()> {
        self.check_location().map_err(Error::invalid_input)
    }

    fn check_location(&self) -> std::result::Result<(), String> {
        if self.path.is_some() && self.inline.is_some() {
            return Err("a deletion file cannot set both path and inline".to_string());
        }
        if let Some(path) = &self.path {
            check_deletion_path(path, &self.file_type)?;
        }
        Ok(())
    }
}

/// Validates that `path` is a normalized relative object path under `_deletions/`
/// (no leading/trailing `/`, `.`, `..`, or empty segments) and ends with `.{file_type.suffix()}`.
fn check_deletion_path(
    path: &str,
    file_type: &DeletionFileType,
) -> std::result::Result<(), String> {
    if path.is_empty() {
        return Err("deletion file path is empty".to_string());
    }
    if !path.starts_with(&format!("{DELETIONS_DIR}/")) {
        return Err(format!(
            "deletion file path {path:?} must be under {DELETIONS_DIR}/"
        ));
    }
    let suffix = file_type.suffix();
    if !path.ends_with(&format!(".{suffix}")) {
        return Err(format!(
            "deletion file path {path:?} must end with .{suffix}"
        ));
    }
    match Path::parse(path) {
        Ok(parsed) if parsed.as_ref() == path => Ok(()),
        _ => Err(format!(
            "deletion file path {path:?} is not a relative object path"
        )),
    }
}

/// The stored identity of a field: its logical type, with legacy blobs and
/// Blob v2 normalized to one identity because commit-time blob promotion
/// changes the physical representation without changing the field-id mapping.
fn schema_witness_logical_identity(field: &lance_core::datatypes::Field) -> String {
    if field.is_blob() {
        "blob".to_string()
    } else {
        field.logical_type.to_string()
    }
}

/// Compare the stored identity of one field between the writer's schema and
/// the target schema, for [`Fragment::validate_schema_witness`].
fn check_schema_witness_field(
    fragment_id: u64,
    witness: &lance_core::datatypes::Field,
    target: &lance_core::datatypes::Field,
) -> Result<()> {
    let witness_identity = schema_witness_logical_identity(witness);
    let target_identity = schema_witness_logical_identity(target);
    if witness_identity != target_identity {
        return Err(schema_witness_mismatch(
            fragment_id,
            format!("field id {} ({})", witness.id, witness.name),
            format!("{target_identity:?} in the dataset schema"),
            format!("{witness_identity:?} in the writer's schema"),
        ));
    }
    // Only the packed parent's id appears in the data file mapping; child
    // order, names, and logical types are the stored layout, so they must
    // match. Descendants of a packed struct are stored positionally as well,
    // so the whole subtree is compared.
    if witness.is_packed_struct() {
        check_schema_witness_packed_children(fragment_id, witness, target)?;
    }
    Ok(())
}

fn check_schema_witness_packed_children(
    fragment_id: u64,
    witness: &lance_core::datatypes::Field,
    target: &lance_core::datatypes::Field,
) -> Result<()> {
    if witness.children.len() != target.children.len() {
        return Err(schema_witness_mismatch(
            fragment_id,
            format!("packed struct {:?}", witness.name),
            format!("{} children in the dataset schema", target.children.len()),
            format!("{} children in the writer's schema", witness.children.len()),
        ));
    }
    for (witness_child, target_child) in witness.children.iter().zip(&target.children) {
        if witness_child.name != target_child.name {
            return Err(schema_witness_mismatch(
                fragment_id,
                format!("packed child {:?}", witness_child.name),
                format!("child {:?} in the dataset schema", target_child.name),
                format!("child {:?} in the writer's schema", witness_child.name),
            ));
        }
        let witness_identity = schema_witness_logical_identity(witness_child);
        let target_identity = schema_witness_logical_identity(target_child);
        if witness_identity != target_identity {
            return Err(schema_witness_mismatch(
                fragment_id,
                format!("packed child {:?}", witness_child.name),
                format!("{target_identity:?} in the dataset schema"),
                format!("{witness_identity:?} in the writer's schema"),
            ));
        }
        check_schema_witness_packed_children(fragment_id, witness_child, target_child)?;
    }
    Ok(())
}

fn schema_witness_mismatch(
    fragment_id: u64,
    field_label: String,
    target_detail: String,
    witness_detail: String,
) -> Error {
    Error::invalid_input(format!(
        "Fragment {} cannot be appended: {field_label} has {witness_detail} but \
         {target_detail}. The fragment's field ids would silently map to different columns, \
         so the writer must stage fragments with the dataset's schema.",
        fragment_id,
    ))
}

impl TryFrom<pb::DeletionFile> for DeletionFile {
    type Error = Error;

    fn try_from(value: pb::DeletionFile) -> Result<Self> {
        let file_type = match value.file_type {
            0 => DeletionFileType::Array,
            1 => DeletionFileType::Bitmap,
            _ => {
                return Err(Error::not_supported_source(
                    "Unknown deletion file type".into(),
                ));
            }
        };
        let num_deleted_rows = if value.num_deleted_rows == 0 {
            None
        } else {
            Some(value.num_deleted_rows as usize)
        };
        let deletion_file = Self {
            read_version: value.read_version,
            id: value.id,
            file_type,
            num_deleted_rows,
            base_id: value.base_id,
            path: value.path,
            inline: value.inline,
        };
        deletion_file
            .check_location()
            .map_err(|message| Error::corrupt_file_named("table metadata", message))?;
        Ok(deletion_file)
    }
}

impl From<&DeletionFile> for pb::DeletionFile {
    fn from(value: &DeletionFile) -> Self {
        let file_type = match value.file_type {
            DeletionFileType::Array => pb::deletion_file::DeletionFileType::ArrowArray,
            DeletionFileType::Bitmap => pb::deletion_file::DeletionFileType::Bitmap,
        };
        Self {
            read_version: value.read_version,
            id: value.id,
            file_type: file_type.into(),
            num_deleted_rows: value.num_deleted_rows.unwrap_or_default() as u64,
            base_id: value.base_id,
            path: value.path.clone(),
            inline: value.inline.clone(),
        }
    }
}

/// Data fragment.
///
/// A fragment is a set of files which represent the different columns of the same rows.
/// If column exists in the schema, but the related file does not exist, treat this column as `nulls`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, DeepSizeOf)]
pub struct Fragment {
    /// Fragment ID
    pub id: u64,

    /// Files within the fragment.
    pub files: Vec<DataFile>,

    /// Overlay files supplying new values for a subset of cells without
    /// rewriting the base data files. Order is significant: a later entry is
    /// newer than an earlier one. See [`DataOverlayFile`] for resolution rules.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub overlays: Vec<DataOverlayFile>,

    /// Optional file with deleted local row offsets.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub deletion_file: Option<DeletionFile>,

    /// RowIndex
    #[serde(skip_serializing_if = "Option::is_none")]
    pub row_id_meta: Option<RowIdMeta>,

    /// Original number of rows in the fragment. If this is None, then it is
    /// unknown. This is only optional for legacy reasons. All new tables should
    /// have this set.
    pub physical_rows: Option<usize>,

    /// Last updated at version metadata
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_updated_at_version_meta: Option<RowDatasetVersionMeta>,

    /// Created at version metadata
    #[serde(skip_serializing_if = "Option::is_none")]
    pub created_at_version_meta: Option<RowDatasetVersionMeta>,

    /// The clustering definition this fragment was organized under when it
    /// was created, by `Manifest::clustering` id. Operations on the same
    /// fragment keep it; a fragment written from this one does not inherit it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clustering_id: Option<u32>,

    /// Arbitrary metadata attached to this fragment, like
    /// `Manifest::table_metadata`. Operations on the same fragment preserve
    /// every entry, including keys this build does not understand; new
    /// fragments carry only what their writer sets.
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub metadata: HashMap<String, String>,
}

impl Fragment {
    pub fn new(id: u64) -> Self {
        Self {
            id,
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            row_id_meta: None,
            physical_rows: None,
            last_updated_at_version_meta: None,
            created_at_version_meta: None,
            clustering_id: None,
            metadata: HashMap::new(),
        }
    }

    pub fn num_rows(&self) -> Option<usize> {
        match (self.physical_rows, &self.deletion_file) {
            // Known fragment length, no deletion file.
            (Some(len), None) => Some(len),
            // Known fragment length, but don't know deletion file size.
            //
            // A deletion count larger than the physical row count is corrupt
            // metadata; report the row count as unknown instead of underflowing.
            (
                Some(len),
                Some(DeletionFile {
                    num_deleted_rows: Some(num_deleted_rows),
                    ..
                }),
            ) => len.checked_sub(*num_deleted_rows),
            _ => None,
        }
    }

    /// Every Lance-format file this fragment references: the base data files
    /// plus the data file of each overlay. The fragment's other referenced
    /// files are not in this format: a deletion file is `.arrow` or `.bin`, and
    /// external row-id or row-version metadata is a raw byte range.
    ///
    /// Prefer this over `files`, which is the base data files only and so omits
    /// overlays.
    pub fn referenced_lance_files(&self) -> impl Iterator<Item = &DataFile> + '_ {
        // Destructured on purpose: a new field here fails to compile until
        // someone decides whether it references files.
        let Self {
            id: _,
            files,
            overlays,
            deletion_file: _,
            row_id_meta: _,
            physical_rows: _,
            last_updated_at_version_meta: _,
            created_at_version_meta: _,
            clustering_id: _,
            metadata: _,
        } = self;
        files
            .iter()
            .chain(overlays.iter().map(|overlay| &overlay.data_file))
    }

    /// Gets the data file for a given field.
    pub fn data_file_for_field(&self, field_id: u32) -> Option<&DataFile> {
        self.files
            .iter()
            .find(|f| f.fields.contains(&(field_id as i32)))
    }

    /// Mutable counterpart of [`Self::referenced_lance_files`], for rewriting
    /// the fields a clone has to normalize (`base_id`) across base and overlay
    /// files alike.
    pub fn referenced_lance_files_mut(&mut self) -> impl Iterator<Item = &mut DataFile> + '_ {
        // Destructured for the same reason as `referenced_lance_files`, and so
        // the two disjoint field borrows are visible to the borrow checker.
        let Self {
            id: _,
            files,
            overlays,
            deletion_file: _,
            row_id_meta: _,
            physical_rows: _,
            last_updated_at_version_meta: _,
            created_at_version_meta: _,
            clustering_id: _,
            metadata: _,
        } = self;
        files
            .iter_mut()
            .chain(overlays.iter_mut().map(|overlay| &mut overlay.data_file))
    }

    /// Whether any of this fragment's row lineage sequences lives in a data
    /// file column rather than inline.
    pub fn has_spilled_row_lineage(&self) -> bool {
        matches!(self.row_id_meta, Some(RowIdMeta::Column))
            || matches!(
                self.created_at_version_meta,
                Some(RowDatasetVersionMeta::Column)
            )
            || matches!(
                self.last_updated_at_version_meta,
                Some(RowDatasetVersionMeta::Column)
            )
    }

    /// The data file holding the row lineage column with the reserved
    /// `field_id`, which is the one entry of [`Self::files`] whose fields carry
    /// it. `None` when no file does, which for a sequence whose metadata says
    /// it is spilled is corruption; so is more than one file carrying the id,
    /// which this reports as an error.
    pub fn row_lineage_file(&self, field_id: i32) -> Result<Option<&DataFile>> {
        let mut carriers = self
            .files
            .iter()
            .filter(|file| file.fields.contains(&field_id));
        let file = carriers.next();
        if let Some(extra) = carriers.next() {
            return Err(Error::corrupt_file_named(
                &extra.path,
                format!(
                    "fragment {} has more than one data file carrying row lineage field {}",
                    self.id, field_id
                ),
            ));
        }
        Ok(file)
    }

    /// The reserved field ids of the row lineage sequences this fragment
    /// marks as spilled: [`ROW_ID_FIELD_ID`] when its row ids are, and
    /// likewise [`ROW_CREATED_AT_VERSION_FIELD_ID`] and
    /// [`ROW_LAST_UPDATED_AT_VERSION_FIELD_ID`] for its versions.
    ///
    /// These ids are never in the dataset schema, so code that decides whether
    /// a data file is still needed by its schema fields has to keep a file
    /// carrying one of them as well: that file is the sequence's only copy.
    pub fn spilled_row_lineage_field_ids(&self) -> Vec<i32> {
        let mut field_ids = Vec::new();
        if matches!(self.row_id_meta, Some(RowIdMeta::Column)) {
            field_ids.push(ROW_ID_FIELD_ID);
        }
        if matches!(
            self.created_at_version_meta,
            Some(RowDatasetVersionMeta::Column)
        ) {
            field_ids.push(ROW_CREATED_AT_VERSION_FIELD_ID);
        }
        if matches!(
            self.last_updated_at_version_meta,
            Some(RowDatasetVersionMeta::Column)
        ) {
            field_ids.push(ROW_LAST_UPDATED_AT_VERSION_FIELD_ID);
        }
        field_ids
    }

    /// Check that every sequence this fragment marks as spilled has exactly
    /// one carrier among [`Self::files`], and that the carrier is a v2 file,
    /// the only version that can hold the columns.
    ///
    /// This reads metadata only. Committing a fragment that fails it would
    /// publish lineage no reader can load, and once cleanup removed the
    /// unreferenced carrier that lineage would be lost for good.
    pub(crate) fn validate_row_lineage_carriers(&self) -> Result<()> {
        for field_id in self.spilled_row_lineage_field_ids() {
            let Some(file) = self.row_lineage_file(field_id)? else {
                return Err(Error::internal(format!(
                    "cannot commit fragment {}: it marks row lineage field {} as spilled but \
                     none of its data files carries it",
                    self.id, field_id
                )));
            };
            if file.file_version()? == ConcreteFileVersion::V1 {
                return Err(Error::internal(format!(
                    "cannot commit fragment {}: its spilled row lineage field {} is carried by \
                     legacy v1 data file {}, which cannot hold row lineage columns",
                    self.id, field_id, file.path
                )));
            }
        }
        Ok(())
    }

    /// Check that the schema a distributed writer used (the "witness") agrees
    /// with `target` on the identity of every field this fragment stores.
    ///
    /// Append maps fragment columns by field id, so a fragment written from a
    /// schema whose field ids mean different columns than the target's would
    /// silently misalign data. This compares, for each non-negative field id
    /// in the fragment's data files, the logical type and nested structure in
    /// `witness` and `target`, and reports a mismatch instead of letting the
    /// corruption surface later as a page decode error.
    ///
    /// Field names are deliberately not part of the identity: an append must
    /// be able to rebase across a column rename, which keeps the field id and
    /// type. Nullability is excluded for the same reason. Packed structs are
    /// the exception: only their parent id is physically mapped, so the
    /// children's order, names, and logical types are part of the stored
    /// layout and are compared. Legacy blobs and Blob v2 normalize to one
    /// identity because commit-time blob promotion changes the physical
    /// representation without changing the field-id mapping.
    ///
    /// Fields the target schema no longer has are skipped; the append
    /// conflict validation decides their fate. The witness travels with the
    /// fragment from the writer to the committer and is never persisted.
    pub fn validate_schema_witness(&self, witness: &Schema, target: &Schema) -> Result<()> {
        let mut field_ids = HashSet::new();
        field_ids.extend(
            self.files
                .iter()
                .flat_map(|file| file.fields.iter().copied())
                .filter(|field_id| *field_id >= 0),
        );

        for field_id in field_ids {
            let witness_field = witness.field_by_id(field_id).ok_or_else(|| {
                Error::invalid_input(format!(
                    "Fragment {} references field id {} which is absent from the schema it was \
                     written with",
                    self.id, field_id
                ))
            })?;
            // The fragment may legitimately carry a field a concurrent schema
            // change dropped. The append conflict validation decides whether
            // such a fragment can commit, so the witness check must not turn
            // that into an unconditional error.
            let Some(target_field) = target.field_by_id(field_id) else {
                continue;
            };
            check_schema_witness_field(self.id, witness_field, target_field)?;
        }
        Ok(())
    }

    pub fn from_json(json: &str) -> Result<Self> {
        let fragment: Self = serde_json::from_str(json)?;
        Ok(fragment)
    }

    /// Create a `Fragment` with one DataFile
    pub fn with_file_legacy(
        id: u64,
        path: &str,
        schema: &Schema,
        physical_rows: Option<usize>,
    ) -> Self {
        Self {
            id,
            files: vec![DataFile::new_legacy(path, schema, None, None)],
            overlays: vec![],
            deletion_file: None,
            physical_rows,
            row_id_meta: None,
            last_updated_at_version_meta: None,
            created_at_version_meta: None,
            clustering_id: None,
            metadata: HashMap::new(),
        }
    }

    pub fn with_file(
        mut self,
        path: impl Into<String>,
        field_ids: Vec<i32>,
        column_indices: Vec<i32>,
        version: ConcreteFileVersion,
        file_size_bytes: Option<NonZero<u64>>,
    ) -> Self {
        let data_file = DataFile::new(
            path,
            field_ids,
            column_indices,
            version,
            file_size_bytes,
            None,
        );
        self.files.push(data_file);
        self
    }

    pub fn with_physical_rows(mut self, physical_rows: usize) -> Self {
        self.physical_rows = Some(physical_rows);
        self
    }

    pub fn add_file(
        &mut self,
        path: impl Into<String>,
        field_ids: Vec<i32>,
        column_indices: Vec<i32>,
        version: ConcreteFileVersion,
        file_size_bytes: Option<NonZero<u64>>,
    ) {
        self.files.push(DataFile::new(
            path,
            field_ids,
            column_indices,
            version,
            file_size_bytes,
            None,
        ));
    }

    /// Add a new [`DataFile`] to this fragment.
    pub fn add_file_legacy(&mut self, path: &str, schema: &Schema) {
        self.files
            .push(DataFile::new_legacy(path, schema, None, None));
    }

    /// Swap `new_files` into this fragment, applied in order: what a
    /// `DataReplacement` commit does to the data files of a fragment.
    ///
    /// A new file replaces an existing file holding exactly its fields with the
    /// same file version numbers, or is appended when the fragment has no data
    /// for its fields, or, when the fragment holds all of them, is appended
    /// after they are tombstoned where they live. A V1 file cannot tombstone a
    /// field, so a field one holds takes only an exact match. In the
    /// tombstoning case, every file then left with no field of `schema` and
    /// none of the fragment's spilled row lineage is dropped. Pure: no IO,
    /// only `files` changes. A new file that changes nothing is an error.
    pub fn replace_files(&self, schema: &Schema, new_files: &[DataFile]) -> Result<Self> {
        new_files
            .iter()
            .try_fold(self.clone(), |fragment, new_file| {
                fragment.replace_file(schema, new_file)
            })
    }

    fn replace_file(&self, schema: &Schema, new_file: &DataFile) -> Result<Self> {
        let mut new_frag = self.clone();

        // Physical mappings differ across V2 encodings (a nested
        // parent may have no column of its own). Choosing the arm and
        // tombstoning use the logical field coverage; the exact-match swap
        // compares `fields` as written.
        let replacement_ids = new_file.covered_field_ids(schema);

        let mut columns_covered = HashSet::new();
        // Set when an existing file covers exactly the replaced
        // fields, so the whole file swaps rather than part of it.
        let mut replaced_in_place = false;
        for file in &mut new_frag.files {
            if file.fields == new_file.fields
                && file.file_major_version == new_file.file_major_version
                && file.file_minor_version == new_file.file_minor_version
            {
                // assign the new file path / size / metadata size / base to the fragment
                file.path = new_file.path.clone();
                file.file_size_bytes = new_file.file_size_bytes.clone();
                file.file_metadata_size_bytes = new_file.file_metadata_size_bytes;
                file.base_id = new_file.base_id;
                replaced_in_place = true;
            }
            columns_covered.extend(file.covered_field_ids(schema));
        }
        // Reject a file whose version does not decode before any
        // arm publishes it.
        new_file.file_version()?;

        // SPECIAL CASE: if the column(s) being replaced are not covered by the fragment
        // Then it means it's a all-NULL column that is being replaced with real data
        // just append it to this fragment. Push the DataFile as
        // given so every field (including base_id) is preserved.
        if columns_covered.is_disjoint(&replacement_ids) {
            new_frag.files.push(new_file.clone());
        } else if !replaced_in_place
            && replacement_ids.is_subset(&columns_covered)
            && new_frag.files.iter().all(|file| {
                file.file_version()
                    .is_ok_and(|version| version != ConcreteFileVersion::V1)
                    || file
                        .fields
                        .iter()
                        .all(|field| !replacement_ids.contains(field))
            })
        {
            // Tombstone the replaced fields where they live and
            // append the new file to answer for them, the idiom
            // `update_columns` uses. Compaction decides that layout,
            // so the fields may sit in one wider file or span
            // several.
            //
            // Legacy V1 is excluded: its reader derives the page table
            // offset from the first field in the metadata, so
            // tombstoning one field leaves its siblings decoding from
            // the wrong pages. A field a V1 file covers keeps
            // exact-match replacement.
            for file in &mut new_frag.files {
                // Same reason as the guard above.
                if file.file_version()? == ConcreteFileVersion::V1 {
                    continue;
                }
                // Keep physical column boundaries for storage statistics.
                for field in Arc::make_mut(&mut file.fields).iter_mut() {
                    if replacement_ids.contains(field) {
                        *field = TOMBSTONE_FIELD_ID;
                    }
                }
            }
            // Every data file must share at least one field with
            // the dataset schema: a file kept alive only by
            // tombstones or by ids the schema no longer defines is
            // unreachable to readers and uncollectable by cleanup.
            // The exception is a file carrying one of the fragment's
            // spilled row lineage sequences: their reserved ids are
            // never in the schema, the file holds their only copy,
            // and the replaced user columns in it are dead space
            // until compaction.
            let live_ids = schema
                .fields_pre_order()
                .map(|field| field.id)
                .collect::<HashSet<i32>>();
            let spilled = new_frag.spilled_row_lineage_field_ids();
            new_frag.files.retain(|file| {
                file.fields
                    .iter()
                    .any(|f| live_ids.contains(f) || spilled.contains(f))
            });
            new_frag.files.push(new_file.clone());
        }

        // Nothing changed in the current fragment, which is not expected -- error out
        if &new_frag == self {
            return Err(Error::invalid_input(
                "Expected to modify the fragment but no changes were made. This means the new data files does not align with any exiting datafiles. Please check if the schema of the new data files matches the schema of the old data files including the file major and minor versions",
            ));
        }
        Ok(new_frag)
    }

    // Helper method to infer the Lance version from a set of fragments
    //
    // Returns None if there are no data files
    // Returns an error if the data files have different versions
    pub fn try_infer_version(fragments: &[Self]) -> Result<Option<ConcreteFileVersion>> {
        // Otherwise we need to check the actual file versions
        // Determine version from first file
        let Some(sample_file) = fragments
            .iter()
            .flat_map(Self::referenced_lance_files)
            .next()
        else {
            return Ok(None);
        };
        let file_version = sample_file.file_version()?;
        // Ensure all files match
        for frag in fragments {
            for file in frag.referenced_lance_files() {
                let this_file_version = file.file_version()?;
                if file_version != this_file_version {
                    return Err(Error::invalid_input(format!(
                        "All data files must have the same version.  Detected both {} and {}",
                        file_version, this_file_version
                    )));
                }
            }
        }
        Ok(Some(file_version))
    }
}

impl TryFrom<pb::DataFragment> for Fragment {
    type Error = Error;

    fn try_from(p: pb::DataFragment) -> Result<Self> {
        let physical_rows = if p.physical_rows > 0 {
            Some(p.physical_rows as usize)
        } else {
            None
        };
        Ok(Self {
            id: p.id,
            files: p
                .files
                .into_iter()
                .map(DataFile::try_from)
                .collect::<Result<_>>()?,
            overlays: {
                let mut overlays = p
                    .overlays
                    .into_iter()
                    .map(DataOverlayFile::try_from)
                    .collect::<Result<Vec<_>>>()?;
                sort_overlays_newest_last(&mut overlays);
                overlays
            },
            deletion_file: p.deletion_file.map(DeletionFile::try_from).transpose()?,
            row_id_meta: p.row_id_sequence.map(RowIdMeta::try_from).transpose()?,
            physical_rows,
            last_updated_at_version_meta: p
                .last_updated_at_version_sequence
                .map(RowDatasetVersionMeta::try_from)
                .transpose()?,
            created_at_version_meta: p
                .created_at_version_sequence
                .map(RowDatasetVersionMeta::try_from)
                .transpose()?,
            clustering_id: p.clustering_id,
            metadata: p.metadata,
        })
    }
}

impl From<&Fragment> for pb::DataFragment {
    fn from(f: &Fragment) -> Self {
        let deletion_file = f.deletion_file.as_ref().map(pb::DeletionFile::from);

        let row_id_sequence = f.row_id_meta.as_ref().map(|m| match m {
            RowIdMeta::Inline(data) => {
                pb::data_fragment::RowIdSequence::InlineRowIds(data.bytes().clone())
            }
            RowIdMeta::Column => {
                pb::data_fragment::RowIdSequence::ColumnRowIds(pb::RowLineageColumn {})
            }
        });
        let last_updated_at_version_sequence =
            last_updated_at_version_meta_to_pb(&f.last_updated_at_version_meta);
        let created_at_version_sequence = created_at_version_meta_to_pb(&f.created_at_version_meta);
        Self {
            id: f.id,
            files: f.files.iter().map(pb::DataFile::from).collect(),
            overlays: f.overlays.iter().map(pb::DataOverlayFile::from).collect(),
            deletion_file,
            row_id_sequence,
            physical_rows: f.physical_rows.unwrap_or_default() as u64,
            clustering_id: f.clustering_id,
            metadata: f.metadata.clone(),
            last_updated_at_version_sequence,
            created_at_version_sequence,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::overlay::OverlayCoverage;
    use crate::io::deletion::relative_deletion_file_path;
    use arrow_schema::{
        DataType, Field as ArrowField, Fields as ArrowFields, Schema as ArrowSchema,
    };
    use lance_file::format::{MAJOR_VERSION, MINOR_VERSION};
    use object_store::path::Path;
    use roaring::RoaringBitmap;
    use rstest::rstest;
    use serde_json::{Value, json};

    #[test]
    fn test_data_overlay_roundtrip() {
        // A fragment carrying a dense overlay round-trips through protobuf and
        // back, and the parsed coverage bitmap is recovered per field.
        let mut bitmap = RoaringBitmap::new();
        bitmap.insert(1);
        bitmap.insert(3);

        let overlay = DataOverlayFile {
            data_file: DataFile::new_legacy_from_fields("overlay-0.lance", vec![3], None),
            coverage: OverlayCoverage::dense(bitmap.clone()),
            committed_version: 7,
        };
        let mut fragment = Fragment::new(0);
        fragment.files = vec![DataFile::new_legacy_from_fields(
            "base.lance",
            vec![1, 3],
            None,
        )];
        fragment.overlays = vec![overlay];

        let proto = pb::DataFragment::from(&fragment);
        assert_eq!(proto.overlays.len(), 1);
        let round_tripped = Fragment::try_from(proto).unwrap();
        assert_eq!(round_tripped, fragment);

        // Dense coverage applies to every field.
        let recovered = round_tripped.overlays[0].coverage_for_field(0).unwrap();
        assert_eq!(*recovered, bitmap);
        assert_eq!(
            *round_tripped.overlays[0].coverage_for_field(5).unwrap(),
            bitmap
        );
    }

    #[test]
    fn test_data_overlay_sparse_per_field_coverage() {
        // A sparse overlay carries one bitmap per field, recovered by position.
        let name_coverage = RoaringBitmap::from_iter([2u32, 3]);
        let embedding_coverage = RoaringBitmap::from_iter([1u32]);
        let overlay = DataOverlayFile {
            data_file: DataFile::new_legacy_from_fields("overlay-1.lance", vec![2, 4], None),
            coverage: OverlayCoverage::sparse(vec![
                name_coverage.clone(),
                embedding_coverage.clone(),
            ]),
            committed_version: 3,
        };
        let mut fragment = Fragment::new(1);
        fragment.overlays = vec![overlay];

        let round_tripped = Fragment::try_from(pb::DataFragment::from(&fragment)).unwrap();
        assert_eq!(
            *round_tripped.overlays[0].coverage_for_field(0).unwrap(),
            name_coverage
        );
        assert_eq!(
            *round_tripped.overlays[0].coverage_for_field(1).unwrap(),
            embedding_coverage
        );
    }

    #[test]
    fn test_overlays_sorted_newest_last_on_load() {
        // Overlays load stable-sorted by committed_version (newest last), with
        // list position preserved as the tiebreak for equal versions.
        let mk = |version: u64, field: i32| DataOverlayFile {
            data_file: DataFile::new_legacy_from_fields("o.lance", vec![field], None),
            coverage: OverlayCoverage::dense(RoaringBitmap::from_iter([0u32])),
            committed_version: version,
        };
        let mut fragment = Fragment::new(0);
        // Written out of order: v5, v2, v2 (second), v3.
        fragment.overlays = vec![mk(5, 1), mk(2, 2), mk(2, 3), mk(3, 4)];

        let loaded = Fragment::try_from(pb::DataFragment::from(&fragment)).unwrap();
        let versions: Vec<u64> = loaded
            .overlays
            .iter()
            .map(|o| o.committed_version)
            .collect();
        assert_eq!(versions, vec![2, 2, 3, 5]);
        // Stable: the two v2 overlays keep their original relative order (field 2
        // before field 3).
        assert_eq!(
            loaded.overlays[0].data_file.fields.as_ref(),
            [2i32].as_slice()
        );
        assert_eq!(
            loaded.overlays[1].data_file.fields.as_ref(),
            [3i32].as_slice()
        );
    }

    #[test]
    fn test_new_fragment() {
        let path = "foobar.lance";

        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new(
                "s",
                DataType::Struct(ArrowFields::from(vec![
                    ArrowField::new("si", DataType::Int32, false),
                    ArrowField::new("sb", DataType::Binary, true),
                ])),
                true,
            ),
            ArrowField::new("bool", DataType::Boolean, true),
        ]);
        let schema = Schema::try_from(&arrow_schema).unwrap();
        let fragment = Fragment::with_file_legacy(123, path, &schema, Some(10));

        assert_eq!(123, fragment.id);
        assert_eq!(
            fragment.files,
            vec![DataFile::new_legacy_from_fields(
                path.to_string(),
                vec![0, 1, 2, 3],
                None,
            )]
        )
    }

    #[test]
    fn test_roundtrip_fragment() {
        let mut fragment = Fragment::new(123);
        let schema = ArrowSchema::new(vec![ArrowField::new("x", DataType::Float16, true)]);
        fragment.add_file_legacy("foobar.lance", &Schema::try_from(&schema).unwrap());
        fragment.files[0].file_metadata_size_bytes = NonZero::new(1_024);
        fragment.deletion_file = Some(DeletionFile {
            read_version: 123,
            id: 456,
            file_type: DeletionFileType::Array,
            num_deleted_rows: Some(10),
            base_id: None,
            path: None,
            inline: None,
        });

        let proto = pb::DataFragment::from(&fragment);
        let fragment2 = Fragment::try_from(proto).unwrap();
        assert_eq!(fragment, fragment2);

        fragment.deletion_file = None;
        let proto = pb::DataFragment::from(&fragment);
        let fragment2 = Fragment::try_from(proto).unwrap();
        assert_eq!(fragment, fragment2);
    }

    #[test]
    fn infer_exact_file_version_and_reject_mixed_fragments() {
        assert_eq!(Fragment::try_infer_version(&[]).unwrap(), None);

        let v2_0 = Fragment::new(0).with_file(
            "v2_0.lance",
            vec![0],
            vec![0],
            ConcreteFileVersion::V2_0,
            None,
        );
        assert_eq!(
            (
                v2_0.files[0].file_major_version,
                v2_0.files[0].file_minor_version
            ),
            (2, 0)
        );
        let unstarted = DataFile::new_unstarted("unstarted.lance", ConcreteFileVersion::V2_0);
        assert_eq!(
            (unstarted.file_major_version, unstarted.file_minor_version),
            (2, 0)
        );
        let v2_0_second = Fragment::new(1).with_file(
            "v2_0_second.lance",
            vec![0],
            vec![0],
            ConcreteFileVersion::V2_0,
            None,
        );
        assert_eq!(
            Fragment::try_infer_version(&[v2_0.clone(), v2_0_second]).unwrap(),
            Some(ConcreteFileVersion::V2_0)
        );

        let mut mixed_overlay = v2_0.clone();
        mixed_overlay.overlays.push(DataOverlayFile {
            data_file: DataFile::new(
                "overlay-v2_1.lance",
                vec![0],
                vec![0],
                ConcreteFileVersion::V2_1,
                None,
                None,
            ),
            coverage: OverlayCoverage::dense(RoaringBitmap::from_iter([0])),
            committed_version: 1,
        });
        let error = Fragment::try_infer_version(&[mixed_overlay]).unwrap_err();
        assert!(error.to_string().contains("2.0"));
        assert!(error.to_string().contains("2.1"));

        let v2_1 = Fragment::new(2).with_file(
            "v2_1.lance",
            vec![0],
            vec![0],
            ConcreteFileVersion::V2_1,
            None,
        );
        let error = Fragment::try_infer_version(&[v2_0, v2_1]).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        let message = error.to_string();
        assert!(message.contains("All data files must have the same version"));
        assert!(message.contains("2.0"));
        assert!(message.contains("2.1"));
    }

    #[test]
    fn data_file_schema_does_not_substitute_evolved_struct_children() {
        let mut schema = Schema::try_from(&ArrowSchema::new(vec![
            ArrowField::new(
                "values",
                DataType::Struct(ArrowFields::from(vec![ArrowField::new(
                    "later",
                    DataType::Int32,
                    true,
                )])),
                true,
            ),
            ArrowField::new("id", DataType::Int32, false),
        ]))
        .unwrap();
        schema.set_field_id(None);
        let parent_id = schema.fields[0].id;
        let later_id = schema.fields[0].children[0].id;
        let id_field_id = schema.fields[1].id;
        schema.fields[0].children[0].id = later_id + 2;

        let stale_file = DataFile::new(
            "stale.lance",
            vec![parent_id, later_id, id_field_id],
            vec![0, 1, 2],
            ConcreteFileVersion::V2_0,
            None,
            None,
        );
        let stale_schema = stale_file.schema(&schema);
        assert_eq!(
            stale_schema
                .fields
                .iter()
                .map(|field| field.name.as_str())
                .collect::<Vec<_>>(),
            vec!["values", "id"]
        );
        assert!(stale_schema.fields[0].children.is_empty());

        let stale_v2_1_file = DataFile::new(
            "stale-v2-1.lance",
            vec![parent_id, later_id, id_field_id],
            vec![-1, 0, 1],
            ConcreteFileVersion::V2_1,
            None,
            None,
        );
        assert_eq!(
            stale_v2_1_file.schema(&schema).fields,
            vec![schema.fields[1].clone()]
        );

        let current_file = DataFile::new(
            "current.lance",
            vec![parent_id, later_id + 2, id_field_id],
            vec![0, 1, 2],
            ConcreteFileVersion::V2_0,
            None,
            None,
        );
        assert_eq!(current_file.schema(&schema), schema);
    }

    #[rstest]
    #[case::present(1_024, NonZero::new(1_024))]
    #[case::absent(0, None)]
    fn test_intern_fragment_file_metadata_size_bytes(
        #[case] encoded: u64,
        #[case] expected: Option<NonZero<u64>>,
    ) {
        let proto = pb::DataFragment {
            files: vec![pb::DataFile {
                path: "data.lance".to_string(),
                fields: vec![0],
                file_metadata_size_bytes: encoded,
                ..Default::default()
            }],
            ..Default::default()
        };

        let interned = DataFileFieldInterner::default()
            .intern_fragment(proto.clone())
            .unwrap();
        assert_eq!(interned.files[0].file_metadata_size_bytes, expected);
        assert_eq!(interned, Fragment::try_from(proto).unwrap());
    }

    #[rstest]
    #[case::present(NonZero::new(1_024))]
    #[case::absent(None)]
    fn test_to_json(#[case] file_metadata_size_bytes: Option<NonZero<u64>>) {
        let mut fragment = Fragment::new(123);
        let schema = ArrowSchema::new(vec![ArrowField::new("x", DataType::Float16, true)]);
        fragment.add_file_legacy("foobar.lance", &Schema::try_from(&schema).unwrap());
        fragment.files[0].file_metadata_size_bytes = file_metadata_size_bytes;
        fragment.deletion_file = Some(DeletionFile {
            read_version: 123,
            id: 456,
            file_type: DeletionFileType::Array,
            num_deleted_rows: Some(10),
            base_id: None,
            path: None,
            inline: None,
        });

        let json = serde_json::to_string(&fragment).unwrap();

        let mut value: Value = serde_json::from_str(&json).unwrap();
        assert_eq!(
            value,
            json!({
                "id": 123,
                "files":[
                    {"path": "foobar.lance", "fields": [0], "column_indices": [], 
                     "file_major_version": MAJOR_VERSION, "file_minor_version": MINOR_VERSION,
                     "file_size_bytes": null, "file_metadata_size_bytes": file_metadata_size_bytes,
                     "base_id": null }
                ],
                "deletion_file": {"read_version": 123, "id": 456, "file_type": "array",
                                  "num_deleted_rows": 10, "base_id": null},
                "physical_rows": None::<usize>}),
        );

        let frag2 = Fragment::from_json(&json).unwrap();
        assert_eq!(fragment, frag2);

        // JSON written before the hint existed has no key for it.
        value["files"][0]
            .as_object_mut()
            .unwrap()
            .remove("file_metadata_size_bytes");
        let frag3: Fragment = serde_json::from_value(value).unwrap();
        assert_eq!(frag3.files[0].file_metadata_size_bytes, None);
    }

    #[test]
    fn test_deletion_file_derived_path() {
        let deletion_file = DeletionFile {
            read_version: 3,
            id: 77,
            file_type: DeletionFileType::Array,
            num_deleted_rows: Some(1),
            base_id: None,
            path: None,
            inline: None,
        };
        let mut fragment = Fragment::new(9);
        fragment.deletion_file = Some(deletion_file.clone());

        let proto = pb::DataFragment::from(&fragment);
        assert!(proto.deletion_file.as_ref().unwrap().path.is_none());
        assert_eq!(Fragment::try_from(proto).unwrap(), fragment);
        assert_eq!(
            relative_deletion_file_path(9, &deletion_file),
            "_deletions/9-3-77.arrow"
        );

        let json = serde_json::to_value(&deletion_file).unwrap();
        assert!(json.get("path").is_none());
        assert_eq!(
            serde_json::from_value::<DeletionFile>(json).unwrap(),
            deletion_file
        );
    }

    #[test]
    fn test_deletion_file_path_round_trips() {
        let deletion_file = DeletionFile {
            read_version: 123,
            id: 456,
            file_type: DeletionFileType::Bitmap,
            num_deleted_rows: Some(10),
            base_id: Some(3),
            path: Some("_deletions/ab/0b2f8a3c-6d4e-4f10-9a7b-1c2d3e4f5a6b.bin".to_string()),
            inline: None,
        };
        let mut fragment = Fragment::new(42);
        fragment.deletion_file = Some(deletion_file.clone());

        let proto = pb::DataFragment::from(&fragment);
        assert_eq!(
            proto.deletion_file.as_ref().unwrap().path.as_deref(),
            Some("_deletions/ab/0b2f8a3c-6d4e-4f10-9a7b-1c2d3e4f5a6b.bin")
        );
        assert_eq!(Fragment::try_from(proto.clone()).unwrap(), fragment);
        assert_eq!(
            DataFileFieldInterner::default()
                .intern_fragment(proto)
                .unwrap(),
            fragment
        );
        let filename = relative_deletion_file_path(42, &deletion_file);
        assert_eq!(
            filename,
            "_deletions/ab/0b2f8a3c-6d4e-4f10-9a7b-1c2d3e4f5a6b.bin"
        );
        assert_eq!(filename, relative_deletion_file_path(99, &deletion_file));

        let json = serde_json::to_value(&deletion_file).unwrap();
        assert_eq!(
            serde_json::from_value::<DeletionFile>(json).unwrap(),
            deletion_file
        );
    }

    #[test]
    fn test_deletion_file_rejects_bad_path_and_inline_conflict() {
        let bad_paths = [
            "",
            "/_deletions/file.bin",
            "_deletions/file.bin/",
            "_deletions/..",
            "_deletions/../file.bin",
            "_deletions/a/../b.bin",
            "_deletions/.",
            "_deletions/a/./b.bin",
            "_deletions/a//b.bin",
            "_deletions/file.lance",
            "_deletions/file.arrow",
            "ab/file.bin",
            "_indices/file.bin",
        ];
        for path in bad_paths {
            let deletion_file = DeletionFile {
                read_version: 1,
                id: 2,
                file_type: DeletionFileType::Bitmap,
                num_deleted_rows: Some(1),
                base_id: None,
                path: Some(path.to_string()),
                inline: None,
            };
            let err = deletion_file.validate_location().unwrap_err();
            assert!(matches!(err, Error::InvalidInput { .. }), "{path}: {err:?}");

            let proto = pb::DeletionFile {
                read_version: 1,
                id: 2,
                file_type: pb::deletion_file::DeletionFileType::Bitmap as i32,
                num_deleted_rows: 1,
                base_id: None,
                path: Some(path.to_string()),
                inline: None,
            };
            let err = DeletionFile::try_from(proto).unwrap_err();
            assert!(matches!(err, Error::CorruptFile { .. }), "{path}: {err:?}");
            if path.is_empty() {
                assert!(err.to_string().contains("empty"), "{err}");
            } else {
                assert!(err.to_string().contains(path), "{path}: {err}");
            }

            let json = serde_json::json!({
                "read_version": 1,
                "id": 2,
                "file_type": "bitmap",
                "num_deleted_rows": 1,
                "base_id": null,
                "path": path,
            });
            let err = serde_json::from_value::<DeletionFile>(json).unwrap_err();
            if path.is_empty() {
                assert!(err.to_string().contains("empty"), "{err}");
            } else {
                assert!(err.to_string().contains(path), "{path}: {err}");
            }
        }

        let proto = pb::DeletionFile {
            read_version: 1,
            id: 2,
            file_type: pb::deletion_file::DeletionFileType::Bitmap as i32,
            num_deleted_rows: 1,
            base_id: None,
            path: Some("_deletions/file.bin".to_string()),
            inline: Some(bytes::Bytes::from_static(&[1, 2, 3])),
        };
        let err = DeletionFile::try_from(proto).unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err:?}");
        assert!(err.to_string().contains("both path and inline"), "{err}");

        let json = serde_json::json!({
            "read_version": 1,
            "id": 2,
            "file_type": "bitmap",
            "num_deleted_rows": 1,
            "base_id": null,
            "path": "_deletions/file.bin",
            "inline": [1, 2, 3],
        });
        let err = serde_json::from_value::<DeletionFile>(json).unwrap_err();
        assert!(err.to_string().contains("both path and inline"), "{err}");
    }

    #[test]
    fn data_file_validate_allows_extra_columns() {
        let data_file = DataFile {
            path: "foo.lance".to_string(),
            fields: Arc::from([1, 2]),
            // One extra column without a field id mapping
            column_indices: Arc::from([0, 1, 2]),
            file_major_version: MAJOR_VERSION as u32,
            file_minor_version: MINOR_VERSION as u32,
            file_size_bytes: Default::default(),
            file_metadata_size_bytes: None,
            base_id: None,
        };

        let base_path = Path::from("base");
        data_file
            .validate(&base_path)
            .expect("validation should allow extra columns without field ids");
    }

    #[test]
    fn test_num_rows_with_corrupt_deletion_count() {
        let deletion_file = DeletionFile {
            read_version: 1,
            id: 0,
            file_type: DeletionFileType::Array,
            num_deleted_rows: Some(2),
            base_id: None,
            path: None,
            inline: None,
        };
        let mut fragment = Fragment {
            physical_rows: Some(3),
            deletion_file: Some(deletion_file),
            ..Fragment::new(0)
        };
        assert_eq!(fragment.num_rows(), Some(1));

        // More deleted rows than physical rows cannot happen in valid metadata.
        // Report the count as unknown instead of underflowing.
        fragment.deletion_file.as_mut().unwrap().num_deleted_rows = Some(4);
        assert_eq!(fragment.num_rows(), None);
    }

    fn witness_test_schema(fields: Vec<ArrowField>) -> Schema {
        Schema::try_from(&ArrowSchema::new(fields)).unwrap()
    }

    fn witness_test_fragment(id: u64, field_ids: Vec<i32>) -> Fragment {
        let mut fragment = Fragment::new(id);
        fragment.files = vec![DataFile::new_legacy_from_fields("a.lance", field_ids, None)];
        fragment
    }

    #[test]
    fn test_schema_witness_accepts_matching_and_renamed_fields() {
        let witness = witness_test_schema(vec![
            ArrowField::new("id", DataType::Int64, false),
            ArrowField::new("name", DataType::Utf8, true),
        ]);
        // A rename keeps the field id and type, and nullability changes do
        // not alter how stored values decode; both must stay compatible.
        let target = witness_test_schema(vec![
            ArrowField::new("id", DataType::Int64, false),
            ArrowField::new("full_name", DataType::Utf8, false),
        ]);
        let fragment = witness_test_fragment(7, vec![0, 1]);
        fragment
            .validate_schema_witness(&witness, &target)
            .expect("renamed and nullability-changed fields stay compatible");
    }

    #[test]
    fn test_schema_witness_rejects_type_mismatch() {
        // The #7146 mapping: the writer assigned ids in a different order, so
        // its field id 1 is `count` while the dataset's field id 1 is `name`.
        let witness = witness_test_schema(vec![
            ArrowField::new("id", DataType::Int64, false),
            ArrowField::new("count", DataType::Int32, false),
            ArrowField::new("name", DataType::Utf8, false),
        ]);
        let target = witness_test_schema(vec![
            ArrowField::new("id", DataType::Int64, false),
            ArrowField::new("name", DataType::Utf8, false),
            ArrowField::new("count", DataType::Int32, false),
        ]);
        let fragment = witness_test_fragment(7, vec![0, 1, 2]);
        let err = fragment
            .validate_schema_witness(&witness, &target)
            .expect_err("different types under the same field id must be rejected");
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        let message = err.to_string();
        assert!(message.contains("Fragment 7"), "{message}");
        // Either mismapped id can be reported first: the writer's ids 1 and 2
        // both differ in type from the dataset's.
        assert!(message.contains("field id"), "{message}");
    }

    #[test]
    fn test_schema_witness_skips_fields_absent_from_target() {
        let witness = witness_test_schema(vec![
            ArrowField::new("id", DataType::Int64, false),
            ArrowField::new("dropped", DataType::Int32, false),
        ]);
        let target = witness_test_schema(vec![ArrowField::new("id", DataType::Int64, false)]);
        let fragment = witness_test_fragment(7, vec![0, 1]);
        fragment
            .validate_schema_witness(&witness, &target)
            .expect("fields the target dropped are left to append conflict validation");

        // A field the writer's schema does not even have is writer corruption.
        let incomplete_witness =
            witness_test_schema(vec![ArrowField::new("id", DataType::Int64, false)]);
        let err = fragment
            .validate_schema_witness(&incomplete_witness, &target)
            .expect_err("a field id absent from the writer's schema is corruption");
        assert!(err.to_string().contains("field id 1"), "{err}");
    }

    fn packed_arrow_field(children: Vec<ArrowField>) -> ArrowField {
        ArrowField::new("packed", DataType::Struct(children.into()), false)
            .with_metadata([("lance-encoding:packed".to_string(), "true".to_string())].into())
    }

    #[test]
    fn test_schema_witness_packed_children_are_compared_positionally() {
        let target = witness_test_schema(vec![packed_arrow_field(vec![
            ArrowField::new("a", DataType::Int32, false),
            ArrowField::new("b", DataType::Int32, false),
        ])]);
        let fragment = witness_test_fragment(3, vec![0]);

        let matching = witness_test_schema(vec![packed_arrow_field(vec![
            ArrowField::new("a", DataType::Int32, false),
            ArrowField::new("b", DataType::Int32, false),
        ])]);
        fragment
            .validate_schema_witness(&matching, &target)
            .expect("identical packed layouts are accepted");

        let reordered = witness_test_schema(vec![packed_arrow_field(vec![
            ArrowField::new("b", DataType::Int32, false),
            ArrowField::new("a", DataType::Int32, false),
        ])]);
        let err = fragment
            .validate_schema_witness(&reordered, &target)
            .expect_err("packed children are positional: reordering them swaps stored columns");
        assert!(err.to_string().contains("\"b\""), "{err}");
    }

    #[test]
    fn test_schema_witness_packed_nested_shape() {
        // {x: {a}, b: int32} and {x: {a, b}} flatten to the same names and
        // types, so the subtree shape must be compared, not just the sequence.
        let target = witness_test_schema(vec![packed_arrow_field(vec![
            ArrowField::new(
                "x",
                DataType::Struct(vec![ArrowField::new("a", DataType::Utf8, false)].into()),
                false,
            ),
            ArrowField::new("b", DataType::Int32, false),
        ])]);
        let nested = witness_test_schema(vec![packed_arrow_field(vec![ArrowField::new(
            "x",
            DataType::Struct(
                vec![
                    ArrowField::new("a", DataType::Utf8, false),
                    ArrowField::new("b", DataType::Int32, false),
                ]
                .into(),
            ),
            false,
        )])]);
        let fragment = witness_test_fragment(3, vec![0]);
        let err = fragment
            .validate_schema_witness(&nested, &target)
            .expect_err("a different packed subtree shape must be rejected");
        assert!(err.to_string().contains("children"), "{err}");
    }

    #[test]
    fn test_schema_witness_blob_representations_normalize() {
        let legacy_blob = ArrowField::new("blob", DataType::LargeBinary, false)
            .with_metadata([(lance_arrow::BLOB_META_KEY.to_string(), "true".to_string())].into());
        let blob_v2 = ArrowField::new(
            "blob",
            DataType::Struct(
                vec![
                    ArrowField::new("data", DataType::LargeBinary, false),
                    ArrowField::new("description", DataType::Utf8, false),
                ]
                .into(),
            ),
            false,
        )
        .with_metadata(
            [(
                lance_arrow::ARROW_EXT_NAME_KEY.to_string(),
                lance_arrow::BLOB_V2_EXT_NAME.to_string(),
            )]
            .into(),
        );
        let witness = witness_test_schema(vec![legacy_blob]);
        let target = witness_test_schema(vec![blob_v2]);
        let fragment = witness_test_fragment(3, vec![0]);
        fragment
            .validate_schema_witness(&witness, &target)
            .expect("legacy blob and Blob v2 are one logical identity");
    }
}
