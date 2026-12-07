// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::BTreeSet;
use std::ops::Bound::{self, Excluded, Included, Unbounded};

use datafusion::scalar::ScalarValue;
use datafusion_expr::{Expr, Operator};
use lance_table::format::Fragment;
use lance_table::format::clustering::{
    IdentityClusteringProvider, IdentityKeyType, IdentityKeyValue,
};
use roaring::RoaringBitmap;

use super::Scanner;
use crate::Dataset;

#[derive(Debug, Clone, PartialEq, Eq)]
enum KeyPredicate {
    False,
    Eq(IdentityKeyValue),
    NotEq(IdentityKeyValue),
    In(BTreeSet<IdentityKeyValue>),
    NotIn(BTreeSet<IdentityKeyValue>),
    Range {
        lower: Bound<IdentityKeyValue>,
        upper: Bound<IdentityKeyValue>,
    },
    And(Box<Self>, Box<Self>),
    Or(Box<Self>, Box<Self>),
}

impl KeyPredicate {
    fn matches(&self, key: &IdentityKeyValue) -> bool {
        match self {
            Self::False => false,
            Self::Eq(target) => key == target,
            Self::NotEq(target) => key != target,
            Self::In(values) => values.contains(key),
            Self::NotIn(values) => !values.contains(key),
            Self::Range { lower, upper } => {
                let lower_ok = match lower {
                    Unbounded => true,
                    Included(bound) => key >= bound,
                    Excluded(bound) => key > bound,
                };
                let upper_ok = match upper {
                    Unbounded => true,
                    Included(bound) => key <= bound,
                    Excluded(bound) => key < bound,
                };
                lower_ok && upper_ok
            }
            Self::And(left, right) => left.matches(key) && right.matches(key),
            Self::Or(left, right) => left.matches(key) || right.matches(key),
        }
    }
}

struct IdentityClusteringScope {
    provider: IdentityClusteringProvider,
    predicate: KeyPredicate,
}

impl IdentityClusteringScope {
    fn try_new(dataset: &Dataset, filter: &Expr) -> Option<Self> {
        let manifest = dataset.manifest();
        let provider = IdentityClusteringProvider::from_manifest(manifest).ok()??;
        let field = manifest
            .schema
            .fields
            .iter()
            .find(|field| field.id == provider.field_id())?;
        let predicate = compile_key_predicate(filter, &field.name, provider.key_type())?;
        Some(Self {
            provider,
            predicate,
        })
    }

    fn retains(&self, fragment: &Fragment) -> bool {
        // Conservatively retain any fragment whose clustering label cannot be verified.
        self.provider
            .fragment_value(fragment)
            .ok()
            .is_none_or(|value| self.predicate.matches(&value))
    }
}

/// Return the identity-clustering fragment candidate bitmap if `filter` yields
/// a proven bound on the active identity clustering key column.
pub(in crate::dataset) fn clustering_candidate_ids(
    dataset: &Dataset,
    filter: &Expr,
) -> Option<RoaringBitmap> {
    let scope = IdentityClusteringScope::try_new(dataset, filter)?;
    dataset
        .fragments()
        .iter()
        .filter(|fragment| scope.retains(fragment))
        .map(|fragment| u32::try_from(fragment.id))
        .collect::<Result<RoaringBitmap, _>>()
        .ok()
}

impl Scanner {
    /// Compute the pruned fragment list for `filter` using enforced identity
    /// clustering metadata, or `None` if pruning is disabled, ineligible, or
    /// retains all current target fragments.
    pub(super) fn clustering_pruned_fragments(&self, filter: &Expr) -> Option<Vec<Fragment>> {
        if !self.use_clustering_pruning
            || self.include_deleted_rows
            || self.external_row_mask.is_some()
            || self.physical_row_addr_prefilter.is_some()
            || self.scalar_index_selection.is_some()
        {
            return None;
        }
        let scope = IdentityClusteringScope::try_new(&self.dataset, filter)?;
        let current = self.dataset.fragments();
        let fragments = self
            .fragments
            .as_deref()
            .unwrap_or_else(|| current.as_slice());
        let retains = |fragment: &Fragment| {
            // Explicit fragments can carry a stale or caller-supplied label.
            // Compare the entire record with the selected snapshot before using it.
            (self.fragments.is_some() && self.dataset.find_fragment(fragment.id) != Some(fragment))
                || scope.retains(fragment)
        };
        if fragments.iter().all(retains) {
            return None;
        }
        Some(
            fragments
                .iter()
                .filter(|fragment| retains(fragment))
                .cloned()
                .collect(),
        )
    }

    /// Return a cloned scanner scoped to the identity-clustering candidate
    /// fragments for `filter`, or `None` when no fragments can be excluded.
    pub(super) fn with_clustering_pruned_fragments(&self, filter: &Expr) -> Option<Self> {
        let pruned = self.clustering_pruned_fragments(filter)?;
        let mut scanner = self.clone();
        scanner.with_fragments(pruned);
        Some(scanner)
    }
}

fn compile_key_predicate(
    expr: &Expr,
    column: &str,
    key_type: IdentityKeyType,
) -> Option<KeyPredicate> {
    match expr {
        Expr::Literal(ScalarValue::Boolean(Some(false) | None) | ScalarValue::Null, _) => {
            Some(KeyPredicate::False)
        }
        Expr::BinaryExpr(binary) if binary.op == Operator::And => {
            let left = compile_key_predicate(&binary.left, column, key_type);
            let right = compile_key_predicate(&binary.right, column, key_type);
            match (left, right) {
                (Some(KeyPredicate::False), _) | (_, Some(KeyPredicate::False)) => {
                    Some(KeyPredicate::False)
                }
                (Some(l), Some(r)) => Some(KeyPredicate::And(Box::new(l), Box::new(r))),
                (Some(p), None) | (None, Some(p)) => Some(p),
                (None, None) => None,
            }
        }
        Expr::BinaryExpr(binary) if binary.op == Operator::Or => {
            let left = compile_key_predicate(&binary.left, column, key_type)?;
            let right = compile_key_predicate(&binary.right, column, key_type)?;
            Some(KeyPredicate::Or(Box::new(left), Box::new(right)))
        }
        Expr::BinaryExpr(binary) => {
            let (op, literal_expr) = if is_column(&binary.left, column) {
                (binary.op, binary.right.as_ref())
            } else if is_column(&binary.right, column) {
                (flip_comparison(binary.op)?, binary.left.as_ref())
            } else {
                return None;
            };
            let literal = extract_literal(literal_expr, key_type)?;
            match literal {
                None => {
                    // SQL comparisons against NULL yield UNKNOWN (never true in WHERE).
                    match op {
                        Operator::Eq
                        | Operator::NotEq
                        | Operator::Lt
                        | Operator::LtEq
                        | Operator::Gt
                        | Operator::GtEq => Some(KeyPredicate::False),
                        _ => None,
                    }
                }
                Some(value) => match op {
                    Operator::Eq => Some(KeyPredicate::Eq(value)),
                    Operator::NotEq => Some(KeyPredicate::NotEq(value)),
                    Operator::Lt => Some(KeyPredicate::Range {
                        lower: Unbounded,
                        upper: Excluded(value),
                    }),
                    Operator::LtEq => Some(KeyPredicate::Range {
                        lower: Unbounded,
                        upper: Included(value),
                    }),
                    Operator::Gt => Some(KeyPredicate::Range {
                        lower: Excluded(value),
                        upper: Unbounded,
                    }),
                    Operator::GtEq => Some(KeyPredicate::Range {
                        lower: Included(value),
                        upper: Unbounded,
                    }),
                    _ => None,
                },
            }
        }
        Expr::InList(in_list) if is_column(&in_list.expr, column) => {
            let mut values = BTreeSet::new();
            let mut has_null = false;
            for item in &in_list.list {
                match extract_literal(item, key_type)? {
                    Some(value) => {
                        values.insert(value);
                    }
                    None => {
                        has_null = true;
                    }
                }
            }
            if in_list.negated {
                if has_null {
                    // `x NOT IN (..., NULL)` is never true in SQL, but retain conservatively
                    // if unsure; returning False is also sound because key column is non-null.
                    Some(KeyPredicate::False)
                } else {
                    Some(KeyPredicate::NotIn(values))
                }
            } else if values.is_empty() {
                Some(KeyPredicate::False)
            } else {
                Some(KeyPredicate::In(values))
            }
        }
        Expr::Between(between) if !between.negated && is_column(&between.expr, column) => {
            let low = extract_literal(&between.low, key_type)?;
            let high = extract_literal(&between.high, key_type)?;
            match (low, high) {
                (Some(low), Some(high)) => {
                    if low > high {
                        Some(KeyPredicate::False)
                    } else {
                        Some(KeyPredicate::Range {
                            lower: Included(low),
                            upper: Included(high),
                        })
                    }
                }
                _ => Some(KeyPredicate::False),
            }
        }
        Expr::IsNull(inner) if is_column(inner, column) => {
            // Every verified identity-clustered fragment has strictly non-null keys.
            Some(KeyPredicate::False)
        }
        _ => None,
    }
}

fn is_column(expr: &Expr, column: &str) -> bool {
    matches!(expr, Expr::Column(col) if col.name == column)
}

fn flip_comparison(op: Operator) -> Option<Operator> {
    match op {
        Operator::Eq => Some(Operator::Eq),
        Operator::NotEq => Some(Operator::NotEq),
        Operator::Lt => Some(Operator::Gt),
        Operator::LtEq => Some(Operator::GtEq),
        Operator::Gt => Some(Operator::Lt),
        Operator::GtEq => Some(Operator::LtEq),
        _ => None,
    }
}

/// Extract a typed literal from `expr`.
///
/// Returns `Some(Some(val))` for a valid non-null literal, `Some(None)` for a
/// SQL NULL literal, and `None` if `expr` is not a supported literal for `key_type`.
fn extract_literal(expr: &Expr, key_type: IdentityKeyType) -> Option<Option<IdentityKeyValue>> {
    let Expr::Literal(scalar, _) = expr else {
        return None;
    };
    if scalar.is_null() {
        return Some(None);
    }
    let value = match (key_type, scalar) {
        (
            IdentityKeyType::Utf8,
            ScalarValue::Utf8(Some(s))
            | ScalarValue::LargeUtf8(Some(s))
            | ScalarValue::Utf8View(Some(s)),
        ) => IdentityKeyValue::Utf8(s.clone()),
        (IdentityKeyType::Int32, ScalarValue::Int32(Some(v))) => IdentityKeyValue::Int32(*v),
        (IdentityKeyType::Int32, ScalarValue::Int64(Some(v))) => {
            IdentityKeyValue::Int32(i32::try_from(*v).ok()?)
        }
        (IdentityKeyType::Int64, ScalarValue::Int64(Some(v))) => IdentityKeyValue::Int64(*v),
        (IdentityKeyType::Int64, ScalarValue::Int32(Some(v))) => {
            IdentityKeyValue::Int64(i64::from(*v))
        }
        _ => return None,
    };
    Some(Some(value))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{RecordBatchIterator, record_batch};
    use datafusion_expr::{col, lit};
    use lance_table::feature_flags::{FLAG_ENFORCED_CLUSTERING, FLAG_OBJECT_METADATA};
    use lance_table::format::clustering::IDENTITY_VALUE_KEY;

    use super::*;

    async fn clustered_dataset() -> Dataset {
        let batch = record_batch!(("collection", Utf8, ["manuals", "tickets"])).unwrap();
        let schema = batch.schema();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([], schema.clone()),
            "memory://",
            None,
        )
        .await
        .unwrap();
        let field_id = dataset.schema().field("collection").unwrap().id;
        dataset
            .enable_identity_clustering(field_id, Default::default(), true)
            .await
            .unwrap();
        dataset
            .append(RecordBatchIterator::new([Ok(batch)], schema), None)
            .await
            .unwrap();
        assert_eq!(dataset.fragments().len(), 2);
        dataset
    }

    #[tokio::test]
    async fn test_identity_pruning_retains_non_authoritative_fragments() {
        let dataset = clustered_dataset().await;
        let filter = col("collection").eq(lit("manuals"));
        let fragments = dataset.fragments();
        let (matching, excluded) = if fragments[0].metadata[IDENTITY_VALUE_KEY] == "manuals" {
            (&fragments[0], &fragments[1])
        } else {
            (&fragments[1], &fragments[0])
        };

        let mut absent = excluded.clone();
        absent.id = matching.id.max(excluded.id) + 1;
        let mut different = matching.clone();
        different
            .metadata
            .insert(IDENTITY_VALUE_KEY.into(), "tickets".into());

        let mut scanner = dataset.scan();
        scanner.with_fragments(vec![
            absent.clone(),
            excluded.clone(),
            different.clone(),
            matching.clone(),
        ]);
        let pruned = scanner.clustering_pruned_fragments(&filter).unwrap();
        assert_eq!(pruned, vec![absent, different, matching.clone()]);
    }

    #[tokio::test]
    async fn test_identity_pruning_requires_active_writer_guarantee() {
        let dataset = clustered_dataset().await;
        let filter = col("collection").eq(lit("manuals"));
        assert_eq!(
            clustering_candidate_ids(&dataset, &filter).unwrap().len(),
            1
        );

        for flag in [FLAG_ENFORCED_CLUSTERING, FLAG_OBJECT_METADATA] {
            let mut manifest = dataset.manifest().clone();
            manifest.writer_feature_flags &= !flag;
            let snapshot = dataset.with_manifest_view(Arc::new(manifest));
            assert!(clustering_candidate_ids(&snapshot, &filter).is_none());
        }

        let mut manifest = dataset.manifest().clone();
        manifest
            .table_metadata
            .insert("lance.clustering.enforced".into(), "[]".into());
        let snapshot = dataset.with_manifest_view(Arc::new(manifest));
        assert!(clustering_candidate_ids(&snapshot, &filter).is_none());
    }

    #[test]
    fn test_compile_and_match_utf8_and_int64_predicates() {
        let expr = col("collection")
            .in_list(vec![lit("manuals"), lit("tickets")], false)
            .and(col("quality").gt_eq(lit(0.8_f32)));
        let pred = compile_key_predicate(&expr, "collection", IdentityKeyType::Utf8).unwrap();
        assert!(pred.matches(&IdentityKeyValue::Utf8("manuals".into())));
        assert!(pred.matches(&IdentityKeyValue::Utf8("tickets".into())));
        assert!(!pred.matches(&IdentityKeyValue::Utf8("faqs".into())));

        // OR with an unbounded branch cannot prune.
        let unbounded_or = col("collection")
            .eq(lit("manuals"))
            .or(col("quality").gt_eq(lit(0.8_f32)));
        assert!(
            compile_key_predicate(&unbounded_or, "collection", IdentityKeyType::Utf8).is_none()
        );

        // Int64 range & != predicates use numeric ordering (not string ordering).
        let int_expr = col("tenant_id")
            .gt_eq(lit(-5_i64))
            .and(col("tenant_id").lt(lit(10_i64)))
            .and(col("tenant_id").not_eq(lit(0_i64)));
        let pred = compile_key_predicate(&int_expr, "tenant_id", IdentityKeyType::Int64).unwrap();
        assert!(pred.matches(&IdentityKeyValue::Int64(-5)));
        assert!(pred.matches(&IdentityKeyValue::Int64(2)));
        assert!(!pred.matches(&IdentityKeyValue::Int64(0)));
        assert!(!pred.matches(&IdentityKeyValue::Int64(10)));
        assert!(!pred.matches(&IdentityKeyValue::Int64(-6)));
    }
}
