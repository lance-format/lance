// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Reads the validity layers of Blob v2 pages written by Lance 8.0 and older.

use lance_core::datatypes::Field;

use crate::decoder::{PageEncoding, PageInfo};
use crate::format::metadata::{RepDefLayer, page_layout::Layout};

const ALL_VALID: i32 = RepDefLayer::RepdefAllValidItem as i32;
const NULLABLE: i32 = RepDefLayer::RepdefNullableItem as i32;

/// Returns `page` with the layers of the current layout if it is an older Blob v2 page.
///
/// A page stores one layer for the field and one for each parent, `num_layers` in all.
/// Before 9.0, the Blob v2 writer added one more: it stored the nulls of the blob, and
/// then an all-valid layer for the descriptor struct inside it. Left in place, that layer
/// is taken for the nulls of the blob, and the nulls of the blob for those of its parent.
///
/// An all-valid layer has no definition level, so the level buffers stay as they are.
/// Concatenating files copies pages as they are, so one column can hold both kinds.
pub(super) fn align_older_blob_v2_page(
    page: &PageInfo,
    field: &Field,
    num_layers: usize,
) -> Option<PageInfo> {
    let PageEncoding::Structural(layout) = &page.encoding else {
        return None;
    };
    if !field.is_blob_v2() {
        return None;
    }
    let mut layout = layout.clone();
    let layers = match layout.layout.as_mut()? {
        Layout::MiniBlockLayout(layout) => &mut layout.layers,
        Layout::FullZipLayout(layout) => &mut layout.layers,
        Layout::ConstantLayout(layout) => &mut layout.layers,
        Layout::BlobLayout(_) => return None,
    };
    if layers.len() != num_layers + 1
        || !matches!(layers.as_slice(), [ALL_VALID, ALL_VALID | NULLABLE, ..])
    {
        return None;
    }
    layers.remove(0);
    Some(PageInfo {
        num_rows: page.num_rows,
        priority: page.priority,
        encoding: PageEncoding::Structural(layout),
        buffer_offsets_and_sizes: page.buffer_offsets_and_sizes.clone(),
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use lance_core::datatypes::BLOB_V2_DESC_LANCE_FIELD;
    use rstest::rstest;

    use super::*;
    use crate::format::metadata::{FullZipLayout, PageLayout};

    const LIST: i32 = RepDefLayer::RepdefNullableList as i32;

    #[rstest]
    #[case::older(&[ALL_VALID, NULLABLE], 1, Some(&[NULLABLE][..]))]
    #[case::older_no_nulls(&[ALL_VALID, ALL_VALID], 1, Some(&[ALL_VALID][..]))]
    #[case::older_in_struct(&[ALL_VALID, NULLABLE, ALL_VALID], 2, Some(&[NULLABLE, ALL_VALID][..]))]
    #[case::current(&[ALL_VALID], 1, None)]
    #[case::current_in_struct(&[ALL_VALID, NULLABLE], 2, None)]
    #[case::current_in_list(&[ALL_VALID, LIST], 2, None)]
    #[case::list_second(&[ALL_VALID, LIST], 1, None)]
    #[case::nullable_first(&[NULLABLE, NULLABLE], 1, None)]
    #[case::two_extra(&[ALL_VALID, ALL_VALID, NULLABLE], 1, None)]
    fn test_align_older_blob_v2_page(
        #[case] stored: &[i32],
        #[case] num_layers: usize,
        #[case] expected: Option<&[i32]>,
    ) {
        let page = PageInfo {
            num_rows: 1,
            priority: 0,
            encoding: PageEncoding::from(PageLayout {
                layout: Some(Layout::FullZipLayout(FullZipLayout {
                    layers: stored.to_vec(),
                    ..Default::default()
                })),
            }),
            buffer_offsets_and_sizes: Arc::from([]),
        };
        let aligned = align_older_blob_v2_page(&page, &BLOB_V2_DESC_LANCE_FIELD, num_layers);
        let layers = aligned.as_ref().map(|page| {
            let Some(Layout::FullZipLayout(layout)) = &page.encoding.as_structural().layout else {
                panic!("unexpected layout: {:?}", page.encoding);
            };
            layout.layers.as_slice()
        });
        assert_eq!(layers, expected);
    }
}
