// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{borrow::Cow, collections::BTreeMap, sync::Arc};

use arrow_schema::DataType;
use lance_core::{
    Error, Result,
    cache::LanceCache,
    datatypes::{
        BLOB_DESC_TYPE, BlobV2Layout, Field, FieldId, NullabilityComparison, Schema,
        SchemaCompareOptions,
    },
};
use lance_derive::async_trait;
use lance_encoding::{
    EncodingsIo,
    decoder::{ColumnInfo, PageEncoding, PageInfo},
    format::{pb, pb21},
};
use prost::Name;

use crate::{
    format::pbfile,
    reader::{
        BufferDescriptor, FileMetadataIndex, FileMetadataProvider, FileReader, PreparedProjection,
        ReadProjection, ReaderProjection, normalized_column_num_rows, verify_uniform_lengths,
    },
    writer::PAGE_BUFFER_ALIGNMENT,
};

/// Zero-copy decode of a `google.protobuf.Any` wire envelope into `(type_url, value)`.
///
/// Avoids cloning `encoding.encoding: Vec<u8>`, allocating `type_url: String`, and
/// allocating `value: Vec<u8>` on every page and column during file open.
fn decode_any_envelope<'a>(
    mut buf: &'a [u8],
) -> std::result::Result<(&'a str, &'a [u8]), Cow<'static, str>> {
    use prost::encoding::{WireType, decode_key, decode_varint, skip_field};

    let mut type_url: &'a str = "";
    let mut value: &'a [u8] = &[];
    while !buf.is_empty() {
        let (tag, wire_type) = decode_key(&mut buf).map_err(|e| Cow::Owned(e.to_string()))?;
        match tag {
            1 => {
                if wire_type != WireType::LengthDelimited {
                    return Err(Cow::Borrowed("invalid wire type for Any.type_url"));
                }
                let len = decode_varint(&mut buf).map_err(|e| Cow::Owned(e.to_string()))?;
                let len = usize::try_from(len)
                    .ok()
                    .filter(|&len| len <= buf.len())
                    .ok_or(Cow::Borrowed("buffer underflow in Any.type_url"))?;
                let (slice, rest) = buf.split_at(len);
                type_url = std::str::from_utf8(slice)
                    .map_err(|_| Cow::Borrowed("invalid UTF-8 in Any.type_url"))?;
                buf = rest;
            }
            2 => {
                if wire_type != WireType::LengthDelimited {
                    return Err(Cow::Borrowed("invalid wire type for Any.value"));
                }
                let len = decode_varint(&mut buf).map_err(|e| Cow::Owned(e.to_string()))?;
                let len = usize::try_from(len)
                    .ok()
                    .filter(|&len| len <= buf.len())
                    .ok_or(Cow::Borrowed("buffer underflow in Any.value"))?;
                let (slice, rest) = buf.split_at(len);
                value = slice;
                buf = rest;
            }
            _ => {
                skip_field(
                    wire_type,
                    tag,
                    &mut buf,
                    prost::encoding::DecodeContext::default(),
                )
                .map_err(|e| Cow::Owned(e.to_string()))?;
            }
        }
    }
    Ok((type_url, value))
}

/// Match `prost_types::Any::to_msg` type URL semantics: require a `/` separator
/// and compare only the full message name following the last `/`, accepting
/// both `/pkg.Msg` and `type.googleapis.com/pkg.Msg`.
fn type_url_matches<M: Name>(type_url: &str) -> bool {
    let Some((_, actual_full_name)) = type_url.rsplit_once('/') else {
        return false;
    };
    if M::PACKAGE.is_empty() {
        actual_full_name == M::NAME
    } else {
        actual_full_name
            .strip_prefix(M::PACKAGE)
            .and_then(|rest| rest.strip_prefix('.'))
            == Some(M::NAME)
    }
}

pub fn fetch_encoding<M: Default + Name + Sized>(encoding: &pbfile::Encoding) -> Result<M> {
    match &encoding.location {
        Some(pbfile::encoding::Location::Indirect(_)) => Err(Error::invalid_input_source(
            "Indirect file encodings are not supported".into(),
        )),
        Some(pbfile::encoding::Location::Direct(encoding)) => {
            let (type_url, value) = decode_any_envelope(&encoding.encoding).map_err(|error| {
                Error::invalid_input_source(
                    format!("Invalid direct {} encoding envelope: {error}", M::NAME).into(),
                )
            })?;
            if !type_url_matches::<M>(type_url) {
                return Err(Error::invalid_input_source(
                    format!(
                        "Invalid direct {} encoding: expected type URL ending with `/{}`, got `{type_url}`",
                        M::NAME,
                        M::full_name()
                    )
                    .into(),
                ));
            }
            M::decode(value).map_err(|error| {
                Error::invalid_input_source(
                    format!("Invalid direct {} encoding: {error}", M::NAME).into(),
                )
            })
        }
        Some(pbfile::encoding::Location::None(_)) => Err(Error::invalid_input_source(
            format!("Missing {} encoding description", M::NAME).into(),
        )),
        None => Err(Error::invalid_input_source(
            format!("Missing {} encoding location", M::NAME).into(),
        )),
    }
}

/// Validate the leaf grammar shared by the stable structural formats.
pub fn validate_stable_fsl(mut list: &pb21::FixedSizeList) -> Result<()> {
    use pb21::compressive_encoding::Compression;
    loop {
        match list
            .values
            .as_deref()
            .and_then(|values| values.compression.as_ref())
        {
            Some(Compression::FixedSizeList(inner)) => list = inner,
            Some(Compression::Flat(flat)) if flat.data.is_none() => return Ok(()),
            Some(Compression::Constant(_)) => return Ok(()),
            _ => {
                return Err(Error::invalid_input(
                    "Stable fixed-size list values require a Flat or Constant leaf",
                ));
            }
        }
    }
}

/// Decode structural page syntax before an exact reader validates its grammar.
pub fn decode_page_layout(
    column_index: u32,
    page_index: usize,
    page: &pbfile::column_metadata::Page,
) -> Result<pb21::PageLayout> {
    fetch_encoding(page.encoding.as_ref().ok_or_else(|| {
        Error::invalid_input_source(
            format!(
                "Column {} page {} is missing its encoding",
                column_index, page_index
            )
            .into(),
        )
    })?)
}

/// Build normalized page metadata after exact grammar validation.
pub fn build_page_info(
    column_index: u32,
    page_index: usize,
    page: &pbfile::column_metadata::Page,
    page_layout: impl Into<PageEncoding>,
) -> Result<PageInfo> {
    if page.buffer_offsets.len() != page.buffer_sizes.len() {
        return Err(Error::invalid_input_source(
            format!(
                "Column {} page {} has {} buffer offsets but {} buffer sizes",
                column_index,
                page_index,
                page.buffer_offsets.len(),
                page.buffer_sizes.len()
            )
            .into(),
        ));
    }
    let buffer_offsets_and_sizes = Arc::from(
        page.buffer_offsets
            .iter()
            .zip(&page.buffer_sizes)
            .map(|(offset, size)| {
                if offset % PAGE_BUFFER_ALIGNMENT as u64 != 0 {
                    return Err(Error::invalid_input_source(
                        format!(
                            "Column {} page {} buffer offset {} is not aligned to {} bytes",
                            column_index, page_index, offset, PAGE_BUFFER_ALIGNMENT
                        )
                        .into(),
                    ));
                }
                Ok((*offset, *size))
            })
            .collect::<Result<Vec<_>>>()?,
    );
    Ok(PageInfo {
        buffer_offsets_and_sizes,
        encoding: page_layout.into(),
        num_rows: page.length,
        priority: page.priority,
    })
}

/// Finish normalized column metadata after all pages have been validated.
pub fn build_column_info(
    column_index: u32,
    metadata: &pbfile::ColumnMetadata,
    page_infos: Vec<PageInfo>,
) -> Result<Arc<ColumnInfo>> {
    if metadata.buffer_offsets.len() != metadata.buffer_sizes.len() {
        return Err(Error::invalid_input_source(
            format!(
                "Column {} has {} buffer offsets but {} buffer sizes",
                column_index,
                metadata.buffer_offsets.len(),
                metadata.buffer_sizes.len()
            )
            .into(),
        ));
    }
    let buffer_offsets_and_sizes = Arc::from(
        metadata
            .buffer_offsets
            .iter()
            .zip(&metadata.buffer_sizes)
            .map(|(offset, size)| (*offset, *size))
            .collect::<Vec<_>>(),
    );
    let encoding: pb::ColumnEncoding =
        fetch_encoding(metadata.encoding.as_ref().ok_or_else(|| {
            Error::invalid_input_source(
                format!("Column {} is missing its encoding", column_index).into(),
            )
        })?)?;
    Ok(Arc::new(ColumnInfo {
        index: column_index,
        page_infos: Arc::from(page_infos),
        buffer_offsets_and_sizes,
        encoding,
    }))
}

/// Validate the structural global-buffer alignment contract.
pub fn validate_global_buffers(buffers: &[BufferDescriptor]) -> Result<()> {
    for (buffer_index, buffer) in buffers.iter().enumerate() {
        if buffer.position % PAGE_BUFFER_ALIGNMENT as u64 != 0 {
            return Err(Error::invalid_input_source(
                format!(
                    "Global buffer {} position {} is not aligned to {} bytes",
                    buffer_index, buffer.position, PAGE_BUFFER_ALIGNMENT
                )
                .into(),
            ));
        }
    }
    Ok(())
}

pub fn field_column_shape(field: &Field) -> (bool, bool) {
    if field.is_blob() || field.is_packed_struct() {
        return (true, false);
    }
    (field.children.is_empty(), !field.children.is_empty())
}

/// Count physical columns in the leaf-column layout used by v2.1+.
pub fn physical_column_count(field: &Field) -> usize {
    if field.children.is_empty() || field.is_blob() || field.is_packed_struct() {
        1
    } else {
        field.children.iter().map(physical_column_count).sum()
    }
}

fn visit_physical_fields<'a>(fields: &'a [Field], visit: &mut impl FnMut(&'a Field)) {
    visit_column_fields(fields, field_column_shape, visit);
}

/// Visit the fields that own a physical column, in column order. `shape` returns
/// whether a field has its own column and whether its children have columns.
fn visit_column_fields<'a>(
    fields: &'a [Field],
    shape: fn(&Field) -> (bool, bool),
    visit: &mut impl FnMut(&'a Field),
) {
    for field in fields {
        let (contributes, recurse) = shape(field);
        if contributes {
            visit(field);
        }
        if recurse {
            visit_column_fields(&field.children, shape, visit);
        }
    }
}

/// Build persisted field-to-column entries for the v2.1+ leaf layout.
pub fn data_file_columns(schema: &Schema) -> (Vec<FieldId>, Vec<i32>) {
    let mut field_ids = Vec::new();
    let mut column_indices = Vec::new();
    visit_physical_fields(&schema.fields, &mut |field| {
        column_indices.push(field_ids.len() as i32);
        field_ids.push(field.id);
    });
    (field_ids, column_indices)
}

fn is_partial_blob_descriptor(field: &Field) -> bool {
    field.is_packed_struct() && field.is_blob() && !field.is_blob_v2()
}

fn blob_descriptor_child_matches(child: &Field, stored: &Field) -> bool {
    stored
        .child(&child.name)
        .is_some_and(|source| source.data_type() == child.data_type())
}

/// Field metadata key that a projection built from column names puts on every
/// field inside a packed struct: the child's name, its field id and its
/// parent's field id in the schema the projection was built from, written as
/// `<parent id>:<id>:<name>`. The marker travels with the child when a caller
/// later renames, reorders or drops children or reassigns field ids, so the
/// stored child does not depend on the output names or ids. It names the stored
/// child rather than giving a position, because the schema the projection is
/// built from may already be projected and then its positions are not the
/// stored ones. The reader removes it before decoding; it never reaches the
/// output schema.
pub const PACKED_SOURCE_CHILD_KEY: &str = "lance-file:packed-source-child";

/// Record, on every field inside a non-Blob packed struct of `fields`, the
/// child it selects (see [`PACKED_SOURCE_CHILD_KEY`]).
pub fn mark_packed_child_sources(fields: &mut [Field]) {
    fn mark_children(field: &mut Field) {
        let parent_id = field.id;
        for child in &mut field.children {
            child.metadata.insert(
                PACKED_SOURCE_CHILD_KEY.to_string(),
                format!("{parent_id}:{}:{}", child.id, child.name),
            );
            mark_children(child);
        }
    }
    for field in fields {
        if field.is_packed_struct() && !field.is_blob() {
            mark_children(field);
        } else {
            mark_packed_child_sources(&mut field.children);
        }
    }
}

/// Remove [`PACKED_SOURCE_CHILD_KEY`] from `fields` and their children.
/// Returns whether any field had it.
fn strip_packed_child_sources(fields: &mut [Field]) -> bool {
    let mut stripped = false;
    for field in fields {
        stripped |= field.metadata.remove(PACKED_SOURCE_CHILD_KEY).is_some();
        stripped |= strip_packed_child_sources(&mut field.children);
    }
    stripped
}

/// Whether `child` carries a [`PACKED_SOURCE_CHILD_KEY`] marker.
fn is_marked(child: &Field) -> bool {
    child.metadata.contains_key(PACKED_SOURCE_CHILD_KEY)
}

/// The stored child named by the marker on `child` (see
/// [`PACKED_SOURCE_CHILD_KEY`]): the child of `stored` with the recorded name,
/// or the one with the recorded id if the recorded parent id is `stored`'s.
/// `None` when neither identifies a stored child, or when the name and the id
/// identify two different stored children, so the caller reports it instead of
/// decoding by position. The marker alone cannot tell which of the two is
/// meant: a schema whose child names were swapped before the projection was
/// built and a projected schema whose ids were reassigned can record the same
/// name and id for different stored children. That holds whatever the recorded
/// parent id is: swapping the child names and giving the parent a new id
/// records what reassigning ids that overlap the stored ones records, so a
/// parent id other than `stored`'s does not make the name authoritative.
fn marked_stored_child<'a>(marker: &str, stored: &'a Field) -> Option<&'a Field> {
    let mut parts = marker.splitn(3, ':');
    let parent_id = FieldId::from(parts.next()?.parse::<i32>().ok()?);
    let id = FieldId::from(parts.next()?.parse::<i32>().ok()?);
    let name = parts.next()?;
    let by_name = stored.child(name);
    let by_id = id
        .is_schema()
        .then(|| stored.children.iter().find(|source| source.id == id))
        .flatten();
    match (by_name, by_id) {
        (Some(by_name), Some(by_id)) if !std::ptr::eq(by_name, by_id) => None,
        (by_name, by_id) if parent_id.is_schema() && parent_id == stored.id => by_name.or(by_id),
        (by_name, _) => by_name,
    }
}

/// Whether the children of `projected` and `stored` can be matched by field
/// id: both structs have the same id, both sides' children carry ids and every
/// projected child's id is one of the stored children's. A metadata-only rename
/// keeps the ids, so after swapping the names of `s.a` and `s.b` the ids still
/// say which child is which. When the projection comes from a schema with other
/// ids (for example one whose ids were reassigned), the ids say nothing about
/// the file and the names do. Reassigned ids can still overlap the stored ones
/// (`s`, `a`, `b` renumbered from 0, 1, 2 to 1, 2, 3 gives `a` the stored id of
/// `b`), so the struct's own id must match before its children's ids are used.
fn children_match_by_id(projected: &Field, stored: &Field) -> bool {
    let has_ids = |field: &Field| field.children.iter().all(|child| child.id.is_schema());
    projected.id.is_schema()
        && projected.id == stored.id
        && has_ids(projected)
        && has_ids(stored)
        && projected
            .children
            .iter()
            .all(|child| stored.children.iter().any(|source| source.id == child.id))
}

/// The stored child that `child` (a child of `projected`) reads: the one named
/// by its marker (see [`marked_stored_child`]) when it has one, otherwise the
/// one matched as in [`children_match_by_id`].
fn stored_child<'a>(child: &Field, stored: &'a Field, by_id: bool) -> Option<&'a Field> {
    if let Some(marker) = child.metadata.get(PACKED_SOURCE_CHILD_KEY) {
        return marked_stored_child(marker, stored);
    }
    if by_id {
        stored.children.iter().find(|source| source.id == child.id)
    } else {
        stored.child(&child.name)
    }
}

/// Whether decoding `stored` by position would not give `projected`: it leaves
/// out children that `stored` has, or asks for them in another order, at any
/// depth. A child that carries a marker (see [`mark_packed_child_sources`])
/// reads the stored child the marker names.
/// Otherwise children are matched as in [`children_match_by_id`]; without ids,
/// children that are all stored under their names are matched by name, and any
/// others by position.
fn needs_stored_children(projected: &Field, stored: &Field) -> bool {
    if projected.children.len() != stored.children.len() {
        return true;
    }
    let by_id = children_match_by_id(projected, stored);
    let sources = projected
        .children
        .iter()
        .map(|child| stored_child(child, stored, by_id))
        .collect::<Option<Vec<_>>>();
    let Some(sources) = sources else {
        // A marker that names no stored child must be reported, not decoded
        // by position. Unmatched names or ids without a marker keep the
        // positional read.
        return projected.children.iter().any(is_marked)
            || projected
                .children
                .iter()
                .zip(&stored.children)
                .any(|(projected, stored)| needs_stored_children(projected, stored));
    };
    sources
        .iter()
        .zip(&stored.children)
        .any(|(source, stored)| !std::ptr::eq(*source, stored))
        || projected
            .children
            .iter()
            .zip(sources)
            .any(|(projected, source)| needs_stored_children(projected, source))
}

/// The children to decode for `projected` when it must read all of `stored`'s
/// children: the stored children in their stored order, each under the name of
/// the projected child that reads it, so the requested children are then
/// selected by name from the decoded struct. Stored children that nothing
/// projects get a name no projected child has. Returns `None` when a projected
/// child is not stored with the same type.
fn stored_children_for(projected: &Field, stored: &Field) -> Option<Vec<Field>> {
    let by_id = children_match_by_id(projected, stored);
    let mut sources = Vec::with_capacity(projected.children.len());
    for child in &projected.children {
        let source = stored_child(child, stored, by_id)?;
        if source.logical_type != child.logical_type
            || sources
                .iter()
                .any(|(_, s): &(&Field, &Field)| std::ptr::eq(*s, source))
        {
            return None;
        }
        sources.push((child, source));
    }
    let mut unread = 0;
    stored
        .children
        .iter()
        .map(
            |source| match sources.iter().find(|(_, s)| std::ptr::eq(*s, source)) {
                Some((child, _)) => {
                    let mut decoded = source.clone();
                    decoded.name.clone_from(&child.name);
                    if !source.children.is_empty() {
                        decoded.children = stored_children_for(child, source)?;
                    }
                    Some(decoded)
                }
                None => {
                    let mut decoded = source.clone();
                    loop {
                        decoded.name = format!("__lance_unprojected_{unread}");
                        unread += 1;
                        if projected.child(&decoded.name).is_none() {
                            break;
                        }
                    }
                    Some(decoded)
                }
            },
        )
        .collect()
}

pub fn has_blob_v2_descriptor_layout(field: &Field) -> bool {
    matches!(
        field.data_type(),
        DataType::Struct(children) if BlobV2Layout::classify(&children) == Some(BlobV2Layout::Descriptor)
    )
}

fn packed_children_match(projected: &[Field], stored: &[Field]) -> bool {
    let options = SchemaCompareOptions {
        compare_nullability: NullabilityComparison::OneWay,
        ..Default::default()
    };
    // The decoder reconstructs children by position from the page encoding.
    // Output metadata and wider nullability do not affect the layout. Compare
    // all children because logical schema comparison can omit Blob v2 children.
    projected.len() == stored.len()
        && projected.iter().zip(stored).all(|(projected, stored)| {
            projected.name == stored.name
                && projected.logical_type == stored.logical_type
                && Field::compare_nullability(projected.nullable, stored.nullable, &options)
                && packed_children_match(&projected.children, &stored.children)
        })
}

fn matches_stored_opaque_field(projected: &Field, stored: &Field) -> bool {
    if projected.is_blob() {
        if !stored.is_blob() {
            return false;
        }
        if stored.is_blob_v2() {
            if !(stored.is_packed_struct()
                && projected.is_packed_struct()
                && projected.logical_type == stored.logical_type
                && has_blob_v2_descriptor_layout(stored))
            {
                return false;
            }
            return if is_partial_blob_descriptor(projected) {
                projected
                    .children
                    .iter()
                    .all(|child| blob_descriptor_child_matches(child, stored))
            } else {
                has_blob_v2_descriptor_layout(projected)
            };
        }
        let projected_type = projected.data_type();
        return stored.data_type() == DataType::LargeBinary
            && !projected.is_packed_struct()
            && (projected_type == DataType::LargeBinary || projected_type == *BLOB_DESC_TYPE);
    }

    stored.is_packed_struct()
        && !stored.is_blob()
        && stored.logical_type.is_struct()
        && projected.logical_type == stored.logical_type
        && packed_children_match(&projected.children, &stored.children)
}

pub fn stored_physical_fields(schema: &Schema, count: u32) -> Result<Vec<&Field>> {
    let mut stored_fields = Vec::new();
    visit_physical_fields(&schema.fields, &mut |field| stored_fields.push(field));
    if stored_fields.len() != count as usize {
        // Older writers could persist a packed flag while storing separate children.
        return Err(Error::not_supported(format!(
            "stored schema describes {} physical columns but the metadata index has {}",
            stored_fields.len(),
            count
        )));
    }
    Ok(stored_fields)
}

fn validate_indexed_opaque_fields(
    projection: &ReaderProjection,
    metadata_index: &FileMetadataIndex,
) -> Result<()> {
    if !projection.has_opaque_fields() {
        return Ok(());
    }
    if !metadata_index.has_stored_schema {
        return Err(Error::not_supported(
            "lazy column metadata for blob and packed-struct fields requires the stored file schema",
        ));
    }

    // A conforming file descriptor lists the physical leaves in column order.
    // Resolve slots from that order even when table fields have changed.
    let stored_fields =
        stored_physical_fields(&metadata_index.file_schema, metadata_index.num_columns)?;

    let mut projected_fields = Vec::with_capacity(projection.column_indices.len());
    visit_physical_fields(&projection.schema.fields, &mut |field| {
        projected_fields.push(field);
    });
    for (field, &index) in projected_fields.into_iter().zip(&projection.column_indices) {
        if (field.is_blob() || field.is_packed_struct())
            && !matches_stored_opaque_field(field, stored_fields[index as usize])
        {
            return Err(Error::not_supported(format!(
                "projected opaque field '{}' does not match the stored layout of physical column {index}",
                field.name
            )));
        }
    }
    Ok(())
}

impl ReaderProjection {
    /// A packed struct or packed Blob descriptor occupies one physical column. Its
    /// decoder consumes children in physical order, even when only a subset is
    /// requested by name. Blob descriptors are expanded only if `expand_blobs`.
    /// `shape` describes how the file version maps fields to physical columns, and
    /// `num_columns` is the number of physical columns the file stores.
    /// Return the requested schema for projection after decoding if expansion was needed.
    pub(super) fn expand_packed_fields(
        &mut self,
        file_schema: &Schema,
        num_columns: usize,
        shape: fn(&Field) -> (bool, bool),
        expand_blobs: bool,
    ) -> Result<Option<Arc<arrow_schema::Schema>>> {
        let is_candidate = |field: &Field| {
            (expand_blobs && is_partial_blob_descriptor(field))
                || (field.is_packed_struct() && !field.is_blob())
        };
        if !self.schema.fields_pre_order().any(is_candidate) {
            return Ok(None);
        }

        // ReaderProjection selects physical columns by index. A caller can supply
        // its own output field IDs, so use the footer to resolve the source field.
        fn expand(
            fields: &mut [Field],
            indices: &mut std::slice::Iter<'_, u32>,
            stored_fields: &[&Field],
            file_schema: &Schema,
            layout_matches: bool,
            shape: fn(&Field) -> (bool, bool),
            expand_blobs: bool,
        ) -> Result<bool> {
            let mut expanded = false;
            for field in fields {
                let (contributes, recurse) = shape(field);
                if !contributes {
                    if recurse {
                        expanded |= expand(
                            &mut field.children,
                            indices,
                            stored_fields,
                            file_schema,
                            layout_matches,
                            shape,
                            expand_blobs,
                        )?;
                    }
                    continue;
                }
                let index = indices.next().ok_or_else(|| {
                    Error::invalid_input(format!(
                        "Missing physical column index for projected field '{}'",
                        field.name
                    ))
                })?;
                if expand_blobs && is_partial_blob_descriptor(field) {
                    let stored = stored_fields
                        .get(*index as usize)
                        .filter(|f| f.is_blob_v2() && f.is_packed_struct())
                        .ok_or_else(|| {
                            Error::invalid_input(format!(
                                "Expected a Blob v2 descriptor in physical column {index} for '{}'",
                                field.name
                            ))
                        })?;
                    for child in &field.children {
                        if !blob_descriptor_child_matches(child, stored) {
                            return Err(Error::invalid_input(format!(
                                "Unknown or incompatible Blob descriptor child '{}' in physical column {index}",
                                child.name
                            )));
                        }
                    }
                    field.children.clone_from(&stored.children);
                    expanded = true;
                } else if field.is_packed_struct() && !field.is_blob() {
                    let stored = if layout_matches {
                        stored_fields.get(*index as usize).copied()
                    } else {
                        file_schema.field_by_id(field.id)
                    }
                    .filter(|f| f.is_packed_struct() && !f.is_blob());
                    match stored {
                        Some(stored) if needs_stored_children(field, stored) => {
                            field.children = stored_children_for(field, stored).ok_or_else(|| {
                                Error::invalid_input(format!(
                                    "Projected children of packed struct '{}' do not match the children stored in physical column {index} (a child is missing, has another type, or its name and field id refer to different stored children)",
                                    field.name
                                ))
                            })?;
                            expanded = true;
                        }
                        Some(_) => {}
                        // Positions do not describe this file, so without the
                        // stored field its children would decode by position.
                        None if !layout_matches => {
                            return Err(Error::invalid_input(format!(
                                "Cannot find packed struct '{}' (field id {}) in the file schema to read its children",
                                field.name, field.id
                            )));
                        }
                        None => {}
                    }
                }
                if recurse {
                    expanded |= expand(
                        &mut field.children,
                        indices,
                        stored_fields,
                        file_schema,
                        layout_matches,
                        shape,
                        expand_blobs,
                    )?;
                }
            }
            Ok(expanded)
        }

        let mut requested_schema = self.schema.as_ref().clone();
        let marked = strip_packed_child_sources(&mut requested_schema.fields);
        let requested = Arc::new(arrow_schema::Schema::from(&requested_schema));
        let mut stored_fields = Vec::new();
        visit_column_fields(&file_schema.fields, shape, &mut |field| {
            stored_fields.push(field);
        });
        // Files written by v11 can flag a struct as packed while storing its
        // children in separate columns. The footer's flags then describe fewer
        // columns than the file holds, and positions after that struct point at
        // other fields, so resolve packed structs by field id instead.
        let layout_matches = stored_fields.len() == num_columns;
        let expanded = expand(
            &mut Arc::make_mut(&mut self.schema).fields,
            &mut self.column_indices.iter(),
            &stored_fields,
            file_schema,
            layout_matches,
            shape,
            expand_blobs,
        )?;
        if marked {
            strip_packed_child_sources(&mut Arc::make_mut(&mut self.schema).fields);
        }
        // Without expansion the decoder's schema (now without markers) is the
        // output schema, so no projection after decoding is needed.
        Ok(expanded.then_some(requested))
    }
}

/// Build the field-id lookup for the v2.1+ leaf layout.
pub fn field_id_to_column_index(schema: &Schema) -> BTreeMap<FieldId, u32> {
    let (field_ids, column_indices) = data_file_columns(schema);
    field_ids
        .into_iter()
        .zip(column_indices)
        .filter_map(|(field_id, column_index)| {
            (column_index >= 0).then_some((field_id, column_index as u32))
        })
        .collect()
}

/// Build the leaf-column projection selected by a v2.1+ exact reader.
pub fn projection_from_field_ids(
    schema: &Schema,
    field_id_to_column_index: &BTreeMap<FieldId, u32>,
) -> ReaderProjection {
    fn append_physical_columns(
        fields: &mut [Field],
        field_id_to_column_index: &BTreeMap<FieldId, u32>,
        column_indices: &mut Vec<u32>,
    ) {
        for field in fields {
            if field.logical_type.is_struct()
                && !field.is_blob()
                && field.is_packed_struct()
                && !field_id_to_column_index.contains_key(&field.id)
            {
                // v11 only packed literal `true`. A struct without its own
                // physical column must decode its children, even if its metadata
                // now requests packing. Adapt only this decoder's schema copy.
                for key in ["packed", "lance-encoding:packed"] {
                    field.metadata.remove(key);
                }
            }
            let (_, recurse) = field_column_shape(field);
            if recurse {
                append_physical_columns(
                    &mut field.children,
                    field_id_to_column_index,
                    column_indices,
                );
            } else if let Some(&index) = field_id_to_column_index.get(&field.id) {
                column_indices.push(index);
            }
        }
    }

    let mut schema = schema.clone();
    let mut column_indices = Vec::new();
    append_physical_columns(
        &mut schema.fields,
        field_id_to_column_index,
        &mut column_indices,
    );
    ReaderProjection {
        schema: Arc::new(schema),
        column_indices,
    }
}

/// Project names using a caller-selected leaf-column mapping.
pub fn projection_from_column_names(
    schema: &Schema,
    column_names: &[&str],
    field_id_to_column_index: &BTreeMap<FieldId, u32>,
) -> Result<ReaderProjection> {
    let mut marked = schema.clone();
    mark_packed_child_sources(&mut marked.fields);
    let projected = marked.project(column_names)?;
    Ok(projection_from_field_ids(
        &projected,
        field_id_to_column_index,
    ))
}

fn children_share_parent_length(field: &Field) -> bool {
    field.logical_type.is_struct()
}

fn validate_field_length<F: Fn(usize, u64) -> Result<u64>>(
    field: &Field,
    comparable: bool,
    row_scale: u64,
    column_indices: &[u32],
    cursor: &mut usize,
    column_len: &F,
) -> Result<u64> {
    let (contributes, recurse) = field_column_shape(field);
    let mut field_rows = None;
    if contributes {
        let column = *column_indices.get(*cursor).ok_or_else(|| {
            Error::invalid_input(format!(
                "projection supplied fewer column indices than its fields require (ran out at field '{}')",
                field.name
            ))
        })?;
        *cursor += 1;
        field_rows = Some(column_len(column as usize, row_scale)?);
    }
    if recurse {
        let child_row_scale = match field.data_type() {
            DataType::FixedSizeList(_, dimension) => row_scale
                .checked_mul(dimension as u64)
                .filter(|scale| *scale > 0)
                .ok_or_else(|| {
                    Error::invalid_input(format!(
                        "fixed-size-list row scale is invalid for field '{}'",
                        field.name
                    ))
                })?,
            _ => row_scale,
        };
        let enforce_children = comparable && children_share_parent_length(field);
        for child in &field.children {
            let child_rows = validate_field_length(
                child,
                enforce_children,
                child_row_scale,
                column_indices,
                cursor,
                column_len,
            )?;
            let expected = *field_rows.get_or_insert(child_rows);
            if enforce_children && child_rows != expected {
                return Err(Error::invalid_input(format!(
                    "cannot read field '{}': its children have differing lengths (child '{}' has {} rows, but the field has {}); a struct's children must all have the same length",
                    field.name, child.name, child_rows, expected
                )));
            }
        }
    }
    field_rows.ok_or_else(|| {
        Error::invalid_input(format!(
            "projected field '{}' maps to no columns",
            field.name
        ))
    })
}

/// Determine the normalized logical read length for a structural projection.
pub fn prepared_read_length(prepared: &PreparedProjection) -> Result<u64> {
    let column_len = |column: usize, row_scale: u64| {
        let info = prepared.column_infos.get(column).ok_or_else(|| {
            Error::invalid_input(format!(
                "projection references column index {} but only {} columns are available",
                column,
                prepared.column_infos.len()
            ))
        })?;
        normalized_column_num_rows(info, row_scale)
    };
    projection_length(
        &prepared.decoder_projection.schema,
        &prepared.decoder_projection.column_indices,
        &column_len,
    )
}

fn projection_length<F: Fn(usize, u64) -> Result<u64>>(
    schema: &Schema,
    column_indices: &[u32],
    column_len: &F,
) -> Result<u64> {
    let mut cursor = 0;
    let mut field_lengths = Vec::with_capacity(schema.fields.len());
    for field in &schema.fields {
        let rows = validate_field_length(field, true, 1, column_indices, &mut cursor, column_len)?;
        field_lengths.push((field.name.as_str(), rows));
    }
    if cursor != column_indices.len() {
        return Err(Error::invalid_input(format!(
            "projection supplied {} column indices but its fields require {}",
            column_indices.len(),
            cursor
        )));
    }
    verify_uniform_lengths(&field_lengths)
}

pub type DecodeColumn = fn(u32, &pbfile::ColumnMetadata) -> Result<Arc<ColumnInfo>>;

#[derive(Debug)]
struct StructuralReadProjection {
    decode_column: DecodeColumn,
}

/// Compose structural projection execution with an exact column grammar.
pub fn read_projection(decode_column: DecodeColumn) -> Arc<dyn ReadProjection> {
    Arc::new(StructuralReadProjection { decode_column })
}

#[async_trait]
impl ReadProjection for StructuralReadProjection {
    fn validate_indexed(
        &self,
        projection: &ReaderProjection,
        metadata_index: &FileMetadataIndex,
    ) -> Result<()> {
        FileMetadataProvider::validate_indexed_projection_structure(projection, metadata_index)?;
        if !FileMetadataProvider::projection_matches_indexed_metadata(projection) {
            return Err(FileMetadataProvider::indexed_projection_error(
                projection,
                metadata_index,
            ));
        }
        validate_indexed_opaque_fields(projection, metadata_index)
    }

    fn structural_column_decoder(&self) -> Option<DecodeColumn> {
        Some(self.decode_column)
    }

    fn read_length(&self, prepared: &PreparedProjection) -> Result<u64> {
        prepared_read_length(prepared)
    }

    async fn prepare(
        &self,
        metadata_provider: &FileMetadataProvider,
        projection: &ReaderProjection,
        io: &Arc<dyn EncodingsIo>,
        cache: &Arc<LanceCache>,
    ) -> Result<(PreparedProjection, u64)> {
        let prepared = match metadata_provider {
            FileMetadataProvider::Full(metadata) => {
                FileReader::validate_projection(projection, metadata)?;
                if projection.column_indices.len() < metadata.column_infos.len()
                    && FileMetadataProvider::projection_matches_indexed_metadata(projection)
                    && !projection.has_opaque_fields()
                {
                    let column_infos = projection
                        .column_indices
                        .iter()
                        .map(|&idx| metadata.column_infos[idx as usize].clone())
                        .collect();
                    PreparedProjection {
                        column_infos,
                        decoder_projection: ReaderProjection {
                            schema: projection.schema.clone(),
                            column_indices: (0..projection.column_indices.len() as u32).collect(),
                        },
                    }
                } else {
                    PreparedProjection {
                        column_infos: metadata.column_infos.clone(),
                        decoder_projection: projection.clone(),
                    }
                }
            }
            FileMetadataProvider::Indexed(metadata_index) => {
                self.validate_indexed(projection, metadata_index)?;
                let column_infos = FileMetadataProvider::load_indexed_column_infos(
                    metadata_index,
                    io.as_ref(),
                    cache,
                    &projection.column_indices,
                    self.decode_column,
                )
                .await?;
                PreparedProjection {
                    column_infos,
                    decoder_projection: ReaderProjection {
                        schema: projection.schema.clone(),
                        column_indices: (0..projection.column_indices.len())
                            .map(|index| index as u32)
                            .collect(),
                    },
                }
            }
        };
        let read_len = self.read_length(&prepared)?;
        Ok((prepared, read_len))
    }
}

#[cfg(test)]
pub fn test_projection_length(
    schema: &Schema,
    column_indices: &[u32],
    column_lengths: &[u64],
) -> Result<u64> {
    projection_length(schema, column_indices, &|column, row_scale| {
        column_lengths
            .get(column)
            .copied()
            .ok_or_else(|| {
                Error::invalid_input(format!("missing synthetic length for column {column}"))
            })
            .and_then(|rows| super::normalize_dense_page_rows(rows, row_scale))
    })
}

#[cfg(test)]
mod any_envelope_tests {
    use prost::Message;

    use super::*;

    #[test]
    fn test_fetch_encoding_accepts_googleapis_and_short_type_urls() {
        let layout = pb21::PageLayout {
            layout: Some(pb21::page_layout::Layout::ConstantLayout(
                pb21::ConstantLayout {
                    inline_value: Some(vec![1, 2, 3, 4].into()),
                    ..Default::default()
                },
            )),
        };
        let encoded_layout = layout.encode_to_vec();

        for type_url in [
            "/lance.encodings21.PageLayout",
            "type.googleapis.com/lance.encodings21.PageLayout",
            "https://example.com/prefix/lance.encodings21.PageLayout",
        ] {
            let any = prost_types::Any {
                type_url: type_url.to_string(),
                value: encoded_layout.clone(),
            };
            let enc = pbfile::Encoding {
                location: Some(pbfile::encoding::Location::Direct(pbfile::DirectEncoding {
                    encoding: any.encode_to_vec(),
                })),
            };
            let decoded: pb21::PageLayout = fetch_encoding(&enc).unwrap();
            assert_eq!(decoded, layout, "failed for type_url={type_url}");
        }

        for invalid_url in [
            "",
            "lance.encodings21.PageLayout",
            "/lance.encodings21.OtherLayout",
            "type.googleapis.com/other.pkg.PageLayout",
        ] {
            let any = prost_types::Any {
                type_url: invalid_url.to_string(),
                value: encoded_layout.clone(),
            };
            let enc = pbfile::Encoding {
                location: Some(pbfile::encoding::Location::Direct(pbfile::DirectEncoding {
                    encoding: any.encode_to_vec(),
                })),
            };
            assert!(
                fetch_encoding::<pb21::PageLayout>(&enc).is_err(),
                "expected error for type_url={invalid_url}"
            );
        }
    }

    #[test]
    fn test_decode_any_envelope_matches_prost() {
        let valid = prost_types::Any {
            type_url: "type.googleapis.com/lance.encodings21.PageLayout".to_string(),
            value: vec![0x0a, 0x01, 0x02],
        }
        .encode_to_vec();
        let (url, val) = decode_any_envelope(&valid).unwrap();
        let prost_any = prost_types::Any::decode(valid.as_slice()).unwrap();
        assert_eq!(url, prost_any.type_url);
        assert_eq!(val, prost_any.value.as_slice());

        // Valid tag 1 followed by duplicate tag 1 with wrong wire type (varint = 0):
        // prost rejects this and decode_any_envelope must reject it too.
        let mut wrong_wire_tag1 = valid.clone();
        wrong_wire_tag1.extend_from_slice(&[0x08, 0x01]); // tag 1, varint
        assert!(prost_types::Any::decode(wrong_wire_tag1.as_slice()).is_err());
        assert!(decode_any_envelope(&wrong_wire_tag1).is_err());

        // Tag 2 with wrong wire type (varint = 0).
        let mut wrong_wire_tag2 = valid.clone();
        wrong_wire_tag2.extend_from_slice(&[0x10, 0x05]); // tag 2, varint
        assert!(prost_types::Any::decode(wrong_wire_tag2.as_slice()).is_err());
        assert!(decode_any_envelope(&wrong_wire_tag2).is_err());

        // Unknown tag 3 (varint) must be skipped just like prost.
        let mut unknown_tag = valid.clone();
        unknown_tag.extend_from_slice(&[0x18, 0x2a]); // tag 3, varint 42
        let prost_unknown = prost_types::Any::decode(unknown_tag.as_slice()).unwrap();
        let (url, val) = decode_any_envelope(&unknown_tag).unwrap();
        assert_eq!(url, prost_unknown.type_url);
        assert_eq!(val, prost_unknown.value.as_slice());

        // Huge length varint (u64::MAX) must fail cleanly without truncation.
        let huge_len = [
            0x12, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01,
        ];
        assert!(prost_types::Any::decode(huge_len.as_slice()).is_err());
        assert!(decode_any_envelope(&huge_len).is_err());
    }
}
