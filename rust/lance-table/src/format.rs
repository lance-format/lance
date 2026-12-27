// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_buffer::ToByteSlice;
use uuid::Uuid;

pub(crate) mod clustering;
pub mod column_group;
pub mod column_manifest;
mod encoded_fragments;
mod fragment;
mod index;
pub mod index_seed;
pub mod key_existence;
mod manifest;
pub mod overlay;
mod row_ids;
mod schema_evolution;
pub mod storage_contract;
mod transaction;

pub use crate::rowids::version::{
    RowDatasetVersionMeta, RowDatasetVersionRun, RowDatasetVersionSequence,
};
pub use clustering::{
    ClusteringDefinition, apply_complete_clustering_definitions,
    refuse_key_fields_that_changed_identity, same_field_identity, validate_clustering,
};
pub use column_group::ColumnGroupDefinition;
pub use column_manifest::{
    COLUMN_GROUPS_PACK_SIZE_KEY, COLUMN_MANIFESTS_DIR, ColumnFragmentData, ColumnGroupSplit,
    ColumnManifest, ColumnManifestRef, DEFAULT_COLUMN_GROUP_PACK_SIZE,
    MAX_COLUMN_GROUP_FILES_PER_FRAGMENT, file_top_level_fields, top_level_owner_map,
};
pub use fragment::*;
pub use index::{
    CONTENT_DIGEST_DOMAIN, CONTENT_DIGEST_LEN, IndexDetailsCapabilities, IndexDetailsType,
    IndexFile, IndexMetadata, content_digest_of, digest_index_file_stream, digest_index_files,
    ensure_unique_index_uuids, file_digest, index_details_are_row_addrs, index_details_type_name,
    index_metadata_codec, list_index_files_with_sizes, register_plugin_details_capabilities_lookup,
};

pub(crate) use manifest::pb_manifest_without_fragments;
pub use manifest::{
    BasePath, DETACHED_VERSION_MASK, DataStorageFormat, Manifest, ManifestBuildConfig,
    STAGED_VERSION, SelfDescribingFileReader, WriterVersion, is_detached_version,
    populate_manifest_schema_dictionaries,
};
pub use row_ids::{
    ExternalFile, InlineRowIds, ROW_CREATED_AT_VERSION_FIELD_ID, ROW_ID_FIELD_ID,
    ROW_LAST_UPDATED_AT_VERSION_FIELD_ID, RowIdMeta,
};
#[doc(hidden)]
pub use schema_evolution::apply_column_metadata_alteration;
pub(crate) use schema_evolution::validate_packed_struct_drop;
pub use schema_evolution::{ColumnAlteration, plan_drop_columns, plan_metadata_alter_columns};
pub use transaction::{Transaction, operation_may_change_schema};

use lance_core::{Error, Result};

// In 0.36.1 we renamed Index to IndexMetadata because Index conflicted too much with the
// Index trait.  This is left in for backward compatibility.
#[deprecated(since = "0.36.1", note = "Use IndexMetadata instead")]
pub type Index = IndexMetadata;

/// Protobuf definitions for Lance Format
pub mod pb {
    #![allow(clippy::all)]
    #![allow(non_upper_case_globals)]
    #![allow(non_camel_case_types)]
    #![allow(non_snake_case)]
    #![allow(unused)]
    #![allow(improper_ctypes)]
    #![allow(clippy::upper_case_acronyms)]
    #![allow(clippy::use_self)]
    include!("pb/lance.table.rs");
}

/// The `lance.transaction` package: the V2 action vocabulary and the building blocks it
/// shares with legacy operations in `pb::transaction`.
pub mod pb_actions {
    #![allow(clippy::all)]
    #![allow(non_upper_case_globals)]
    #![allow(non_camel_case_types)]
    #![allow(non_snake_case)]
    #![allow(unused)]
    #![allow(improper_ctypes)]
    #![allow(clippy::upper_case_acronyms)]
    #![allow(clippy::use_self)]
    include!("pb/lance.transaction.rs");
}

/// These version/magic values are written at the end of manifest files (e.g. versions/1.version)
pub const MAJOR_VERSION: i16 = 0;
pub const MINOR_VERSION: i16 = 1;
pub const MAGIC: &[u8; 4] = b"LANC";

impl TryFrom<&pb::Uuid> for Uuid {
    type Error = Error;

    fn try_from(p: &pb::Uuid) -> Result<Self> {
        if p.uuid.len() != 16 {
            return Err(Error::invalid_input(
                "Protobuf UUID is malformed".to_string(),
            ));
        }
        let mut buf: [u8; 16] = [0; 16];
        buf.copy_from_slice(p.uuid.to_byte_slice());
        Ok(Self::from_bytes(buf))
    }
}

impl From<&Uuid> for pb::Uuid {
    fn from(value: &Uuid) -> Self {
        Self {
            uuid: value.into_bytes().to_vec(),
        }
    }
}
