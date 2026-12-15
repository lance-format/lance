// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors
// SPDX-FileCopyrightText: Copyright 2023 Datafuse Labs
// Adapted from databendlabs/jsonb at commit fba895c5ebe77ce2539e187f9c652f51cbf195c3.

use std::ops::Range;

use super::constants::*;
use crate::RawJsonb;
use crate::core::JsonbItem;
use crate::core::util::jentry_to_jsonb_item;
use crate::error::Result;

pub struct ArrayIterator<'a> {
    raw_jsonb: RawJsonb<'a>,
    jentry_offset: usize,
    item_offset: usize,
    length: usize,
    index: usize,
}

impl<'a> ArrayIterator<'a> {
    pub(crate) fn new(raw_jsonb: RawJsonb<'a>) -> Result<Option<Self>> {
        let (header_type, header_len) = raw_jsonb.read_header(0)?;
        if header_type == ARRAY_CONTAINER_TAG {
            Ok(Some(Self::new_with_len(raw_jsonb, header_len)))
        } else {
            Ok(None)
        }
    }

    pub(crate) fn new_with_len(raw_jsonb: RawJsonb<'a>, length: usize) -> Self {
        Self {
            raw_jsonb,
            jentry_offset: 4,
            item_offset: 4 + 4 * length,
            length,
            index: 0,
        }
    }

    fn read_next(&mut self) -> Result<JsonbItem<'a>> {
        let jentry = self.raw_jsonb.read_jentry(self.jentry_offset)?;

        let item_length = jentry.length as usize;
        let item_range = Range {
            start: self.item_offset,
            end: self.item_offset + item_length,
        };
        let data = self.raw_jsonb.slice(item_range)?;

        self.index += 1;
        self.jentry_offset += 4;
        self.item_offset += item_length;

        jentry_to_jsonb_item(jentry, data)
    }

    /// Moves to `position` without decoding the elements passed over. Their
    /// bounds are still checked, so a truncated value fails as a read would.
    pub(crate) fn skip_to(&mut self, position: usize) -> Result<()> {
        while self.index < position {
            let jentry = self.raw_jsonb.read_jentry(self.jentry_offset)?;
            let item_range = Range {
                start: self.item_offset,
                end: self.item_offset + jentry.length as usize,
            };
            self.raw_jsonb.slice(item_range)?;
            self.index += 1;
            self.jentry_offset += 4;
            self.item_offset += jentry.length as usize;
        }
        Ok(())
    }

    /// The number of elements the container declares that the iterator has
    /// not consumed yet. A failed read ends the iterator, so this is an upper
    /// bound on the items still to be yielded, and 0 once it ends.
    pub(crate) fn declared_remaining(&self) -> usize {
        self.remaining()
    }

    fn remaining(&self) -> usize {
        self.length - self.index
    }
}

impl<'a> Iterator for ArrayIterator<'a> {
    type Item = Result<JsonbItem<'a>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.index >= self.length {
            return None;
        }
        // A failed read ends the iterator. The offsets it stopped at would
        // fail again on every later call, so a caller looping over `next`
        // would never finish.
        match self.read_next() {
            Ok(item) => Some(Ok(item)),
            Err(err) => {
                self.index = self.length;
                Some(Err(err))
            }
        }
    }

    /// The declared remainder is an upper bound only: a failed read ends the
    /// iterator after one more item, so the lower bound is 0.
    fn size_hint(&self) -> (usize, Option<usize>) {
        (0, Some(self.remaining()))
    }
}

pub struct ObjectValueIterator<'a> {
    raw_jsonb: RawJsonb<'a>,
    jentry_offset: usize,
    item_offset: usize,
    length: usize,
    index: usize,
}

impl<'a> ObjectValueIterator<'a> {
    pub(crate) fn new(raw_jsonb: RawJsonb<'a>) -> Result<Option<Self>> {
        let (header_type, header_len) = raw_jsonb.read_header(0)?;
        if header_type == OBJECT_CONTAINER_TAG {
            let mut jentry_offset = 4;
            let mut item_offset = 4 + 8 * header_len;
            for _ in 0..header_len {
                let key_jentry = raw_jsonb.read_jentry(jentry_offset)?;
                jentry_offset += 4;
                item_offset += key_jentry.length as usize;
            }

            Ok(Some(Self {
                raw_jsonb,
                jentry_offset,
                item_offset,
                length: header_len,
                index: 0,
            }))
        } else {
            Ok(None)
        }
    }

    fn read_next(&mut self) -> Result<JsonbItem<'a>> {
        let jentry = self.raw_jsonb.read_jentry(self.jentry_offset)?;

        let val_length = jentry.length as usize;
        let val_range = Range {
            start: self.item_offset,
            end: self.item_offset + val_length,
        };
        let data = self.raw_jsonb.slice(val_range)?;

        self.index += 1;
        self.jentry_offset += 4;
        self.item_offset += val_length;

        jentry_to_jsonb_item(jentry, data)
    }

    fn remaining(&self) -> usize {
        self.length - self.index
    }
}

impl<'a> Iterator for ObjectValueIterator<'a> {
    type Item = Result<JsonbItem<'a>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.index >= self.length {
            return None;
        }
        // A failed read ends the iterator. The offsets it stopped at would
        // fail again on every later call, so a caller looping over `next`
        // would never finish.
        match self.read_next() {
            Ok(item) => Some(Ok(item)),
            Err(err) => {
                self.index = self.length;
                Some(Err(err))
            }
        }
    }

    /// The declared remainder is an upper bound only: a failed read ends the
    /// iterator after one more item, so the lower bound is 0.
    fn size_hint(&self) -> (usize, Option<usize>) {
        (0, Some(self.remaining()))
    }
}

pub struct ObjectIterator<'a> {
    raw_jsonb: RawJsonb<'a>,
    key_jentry_offset: usize,
    val_jentry_offset: usize,
    key_offset: usize,
    val_offset: usize,
    length: usize,
    index: usize,
}

impl<'a> ObjectIterator<'a> {
    pub(crate) fn new(raw_jsonb: RawJsonb<'a>) -> Result<Option<Self>> {
        let (header_type, header_len) = raw_jsonb.read_header(0)?;
        if header_type == OBJECT_CONTAINER_TAG {
            Ok(Some(Self::new_with_len(raw_jsonb, header_len)?))
        } else {
            Ok(None)
        }
    }

    pub(crate) fn new_with_len(raw_jsonb: RawJsonb<'a>, length: usize) -> Result<Self> {
        let mut key_jentry_offset = 4;
        let mut key_length = 0;
        for _ in 0..length {
            let key_jentry = raw_jsonb.read_jentry(key_jentry_offset)?;
            key_jentry_offset += 4;
            key_length += key_jentry.length as usize;
        }

        let key_offset = 4 + 8 * length;
        Ok(Self {
            raw_jsonb,
            key_jentry_offset: 4,
            val_jentry_offset: 4 + 4 * length,
            key_offset,
            val_offset: key_offset + key_length,
            length,
            index: 0,
        })
    }

    fn read_next(&mut self) -> Result<(&'a str, JsonbItem<'a>)> {
        let key_jentry = self.raw_jsonb.read_jentry(self.key_jentry_offset)?;
        let val_jentry = self.raw_jsonb.read_jentry(self.val_jentry_offset)?;
        let key_length = key_jentry.length as usize;
        let val_length = val_jentry.length as usize;

        let key_range = Range {
            start: self.key_offset,
            end: self.key_offset + key_length,
        };
        let key_data = self.raw_jsonb.slice(key_range)?;
        let key = std::str::from_utf8(key_data).map_err(crate::error::Error::from);

        let val_range = Range {
            start: self.val_offset,
            end: self.val_offset + val_length,
        };
        let val_data = self.raw_jsonb.slice(val_range)?;

        self.index += 1;
        self.key_jentry_offset += 4;
        self.val_jentry_offset += 4;
        self.key_offset += key_length;
        self.val_offset += val_length;

        let key = key?;
        let value = jentry_to_jsonb_item(val_jentry, val_data)?;
        Ok((key, value))
    }

    fn remaining(&self) -> usize {
        self.length - self.index
    }
}

impl<'a> Iterator for ObjectIterator<'a> {
    type Item = Result<(&'a str, JsonbItem<'a>)>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.index >= self.length {
            return None;
        }
        // A failed read ends the iterator. The offsets it stopped at would
        // fail again on every later call, so a caller looping over `next`
        // would never finish.
        match self.read_next() {
            Ok(item) => Some(Ok(item)),
            Err(err) => {
                self.index = self.length;
                Some(Err(err))
            }
        }
    }

    /// The declared remainder is an upper bound only: a failed read ends the
    /// iterator after one more item, so the lower bound is 0.
    fn size_hint(&self) -> (usize, Option<usize>) {
        (0, Some(self.remaining()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Error, OwnedJsonb};

    fn owned(json: &str) -> OwnedJsonb {
        json.parse().unwrap()
    }

    fn number_string(item: JsonbItem<'_>) -> String {
        match item {
            JsonbItem::Number(value) => value.as_number().unwrap().to_string(),
            _ => panic!("expected number item"),
        }
    }

    fn string_value(item: JsonbItem<'_>) -> String {
        match item {
            JsonbItem::String(value) => value.into_owned(),
            _ => panic!("expected string item"),
        }
    }

    #[test]
    fn array_iterator_reports_remaining_items() {
        let jsonb = owned(r#"[1,"two",true,null]"#);
        let mut iter = ArrayIterator::new(jsonb.as_raw()).unwrap().unwrap();

        assert_eq!(iter.declared_remaining(), 4);
        assert_eq!(iter.size_hint(), (0, Some(4)));
        assert_eq!(number_string(iter.next().unwrap().unwrap()), "1");
        assert_eq!(iter.size_hint(), (0, Some(3)));
        assert_eq!(string_value(iter.next().unwrap().unwrap()), "two");
        assert_eq!(iter.size_hint(), (0, Some(2)));
        assert_eq!(iter.next().unwrap().unwrap(), JsonbItem::Boolean(true));
        assert_eq!(iter.size_hint(), (0, Some(1)));
        assert_eq!(iter.next().unwrap().unwrap(), JsonbItem::Null);
        assert_eq!(iter.size_hint(), (0, Some(0)));
        assert!(iter.next().is_none());
    }

    #[test]
    fn empty_array_iterator_reports_zero_remaining_items() {
        let jsonb = owned("[]");
        let mut iter = ArrayIterator::new(jsonb.as_raw()).unwrap().unwrap();

        assert_eq!(iter.size_hint(), (0, Some(0)));
        assert!(iter.next().is_none());
    }

    #[test]
    fn object_iterator_preserves_key_value_pairs_and_size_hint() {
        let jsonb = owned(r#"{"first":1,"second":"two","third":true}"#);
        let mut iter = ObjectIterator::new(jsonb.as_raw()).unwrap().unwrap();

        assert_eq!(iter.size_hint(), (0, Some(3)));

        let (key, value) = iter.next().unwrap().unwrap();
        assert_eq!(key, "first");
        assert_eq!(number_string(value), "1");
        assert_eq!(iter.size_hint(), (0, Some(2)));

        let (key, value) = iter.next().unwrap().unwrap();
        assert_eq!(key, "second");
        assert_eq!(string_value(value), "two");
        assert_eq!(iter.size_hint(), (0, Some(1)));

        let (key, value) = iter.next().unwrap().unwrap();
        assert_eq!(key, "third");
        assert_eq!(value, JsonbItem::Boolean(true));
        assert_eq!(iter.size_hint(), (0, Some(0)));
        assert!(iter.next().is_none());
    }

    /// A read that fails ends the iterator. The offsets it stopped at would
    /// fail again on every later call, so a caller looping over `next` would
    /// never finish.
    #[test]
    fn a_failed_read_ends_the_iterator() {
        // An array of two strings with room for only the first.
        let array = RawJsonb::new(&[0x80, 0x00, 0x00, 0x02, 0x10, 0x00, 0x00, 0x01]);
        let mut iter = ArrayIterator::new(array).unwrap().unwrap();
        assert_eq!(iter.declared_remaining(), 2);
        assert_eq!(iter.size_hint(), (0, Some(2)));
        assert_eq!(iter.next(), Some(Err(Error::InvalidJsonb)));
        assert!(iter.next().is_none());
        assert_eq!(iter.size_hint(), (0, Some(0)));

        // An object of one entry with neither key nor value payload.
        let object = RawJsonb::new(&[
            0x40, 0x00, 0x00, 0x01, 0x10, 0x00, 0x00, 0x01, 0x10, 0x00, 0x00, 0x01,
        ]);
        let mut values = ObjectValueIterator::new(object).unwrap().unwrap();
        assert_eq!(values.next(), Some(Err(Error::InvalidJsonb)));
        assert!(values.next().is_none());
        assert_eq!(values.size_hint(), (0, Some(0)));

        let mut entries = ObjectIterator::new(object).unwrap().unwrap();
        assert_eq!(entries.next(), Some(Err(Error::InvalidJsonb)));
        assert!(entries.next().is_none());
        assert_eq!(entries.size_hint(), (0, Some(0)));

        // Both object iterators with two declared entries: the declared count
        // is an upper bound before the failed read too.
        let object_values = RawJsonb::new(&[
            0x40, 0x00, 0x00, 0x02, // object header, two entries
            0x10, 0x00, 0x00, 0x01, 0x10, 0x00, 0x00, 0x01, // key JEntries
            0x10, 0x00, 0x00, 0x01, 0x10, 0x00, 0x00, 0x01, // value JEntries
            b'a', b'b', // key payloads; the value payloads are missing
        ]);
        let mut values = ObjectValueIterator::new(object_values).unwrap().unwrap();
        assert_eq!(values.size_hint(), (0, Some(2)));
        assert!(values.next().unwrap().is_err());
        assert!(values.next().is_none());
        assert_eq!(values.size_hint(), (0, Some(0)));

        let object_entries = RawJsonb::new(&[
            0x40, 0x00, 0x00, 0x02, // object header, two entries
            0x10, 0x00, 0x00, 0x01, 0x10, 0x00, 0x00, 0x01, // key JEntries
            0x10, 0x00, 0x00, 0x01, 0x10, 0x00, 0x00, 0x01, // value JEntries
        ]);
        let mut entries = ObjectIterator::new(object_entries).unwrap().unwrap();
        assert_eq!(entries.size_hint(), (0, Some(2)));
        assert!(entries.next().unwrap().is_err());
        assert!(entries.next().is_none());
        assert_eq!(entries.size_hint(), (0, Some(0)));
    }

    #[test]
    fn object_iterator_rejects_invalid_utf8_key() {
        let mut data = owned(r#"{"a":1}"#).to_vec();
        data[12] = 0xff;
        let jsonb = OwnedJsonb::from(data);
        let mut iter = ObjectIterator::new(jsonb.as_raw()).unwrap().unwrap();

        let error = iter.next().unwrap().unwrap_err();
        assert!(matches!(error, Error::InvalidUtf8));
        assert_eq!(error.to_string(), "InvalidUtf8");
        assert!(iter.next().is_none());
        assert_eq!(iter.size_hint(), (0, Some(0)));
    }

    #[test]
    fn object_iterator_returns_key_error_before_decoding_value() {
        let mut data = owned(r#"{"a":1}"#).to_vec();
        data[8..12].copy_from_slice(&0x70000000_u32.to_be_bytes());
        data[12] = 0xff;
        let jsonb = OwnedJsonb::from(data);
        let mut iter = ObjectIterator::new(jsonb.as_raw()).unwrap().unwrap();

        assert_eq!(iter.next().unwrap().unwrap_err(), Error::InvalidUtf8);
        assert!(iter.next().is_none());
    }

    #[test]
    fn empty_object_iterator_reports_zero_remaining_items() {
        let jsonb = owned("{}");
        let mut iter = ObjectIterator::new(jsonb.as_raw()).unwrap().unwrap();

        assert_eq!(iter.size_hint(), (0, Some(0)));
        assert!(iter.next().is_none());
    }

    #[test]
    fn object_value_iterator_reports_remaining_items() {
        let jsonb = owned(r#"{"first":1,"second":"two","third":true}"#);
        let mut values = ObjectValueIterator::new(jsonb.as_raw()).unwrap().unwrap();

        assert_eq!(values.size_hint(), (0, Some(3)));
        assert_eq!(number_string(values.next().unwrap().unwrap()), "1");
        assert_eq!(values.size_hint(), (0, Some(2)));
        assert_eq!(string_value(values.next().unwrap().unwrap()), "two");
        assert_eq!(values.size_hint(), (0, Some(1)));
        assert_eq!(values.next().unwrap().unwrap(), JsonbItem::Boolean(true));
        assert_eq!(values.size_hint(), (0, Some(0)));
        assert!(values.next().is_none());
    }
}
