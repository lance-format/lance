// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::dataset::WriteParams;
use crate::dataset::transaction::{Operation, Transaction};
use crate::index::loading::load_all_indices_by_name;
use crate::index::vector::VectorIndexParams;
use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};
use arrow::array::AsArray;
use arrow::datatypes::{Float32Type, Int32Type};
use lance_datagen::gen_batch;
use lance_datagen::{BatchCount, Dimension, RowCount, array};
use lance_index::optimize::OptimizeOptions;
use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
use lance_index::{IndexDescription, IndexType};
use lance_linalg::distance::MetricType;
use roaring::RoaringBitmap;
use rstest::rstest;
use std::sync::Arc;

use crate::{Dataset, Error};

mod loading_behaviors;
mod optimize;
