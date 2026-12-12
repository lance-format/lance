// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Serde helpers keeping field IDs numeric in serialized compaction plans.

use lance_core::datatypes::FieldId;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

pub mod id_vec {
    use super::*;

    pub fn serialize<S: Serializer>(ids: &[FieldId], serializer: S) -> Result<S::Ok, S::Error> {
        ids.iter()
            .map(|id| id.get())
            .collect::<Vec<_>>()
            .serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<FieldId>, D::Error> {
        Vec::<i32>::deserialize(deserializer)
            .map(|ids| ids.into_iter().map(FieldId::from).collect())
    }
}

pub mod id_vec_vec {
    use super::*;

    pub fn serialize<S: Serializer>(
        files: &[Vec<FieldId>],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        files
            .iter()
            .map(|ids| ids.iter().map(|id| id.get()).collect::<Vec<_>>())
            .collect::<Vec<_>>()
            .serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<Vec<FieldId>>, D::Error> {
        Vec::<Vec<i32>>::deserialize(deserializer).map(|files| {
            files
                .into_iter()
                .map(|ids| ids.into_iter().map(FieldId::from).collect())
                .collect()
        })
    }
}
