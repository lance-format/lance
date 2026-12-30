// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use datafusion::catalog::{CatalogProvider, SchemaProvider};
use datafusion::error::Result;
use datafusion::execution::SessionStateBuilder;
use datafusion::execution::context::{SessionConfig, SessionContext};
use datafusion::execution::runtime_env::RuntimeEnv;
use datafusion::optimizer::Optimizer;
use datafusion::physical_optimizer::optimizer::PhysicalOptimizer;
use lance_datafusion::filter_pushdown::guard_filter_pushdown_rules;
use lance_datafusion::simplify_expressions::replace_simplify_expressions_rule;
use std::sync::Arc;

use crate::LanceCatalogProvider;
use crate::catalog::LanceCatalogProviderList;
use crate::namespace_level::NamespaceLevel;

/// Builder for configuring a `SessionContext` with Lance namespaces.
#[derive(Clone, Debug, Default)]
pub struct SessionBuilder {
    /// Optional root namespace exposed via a dynamic
    /// `LanceCatalogProviderList`.
    root: Option<NamespaceLevel>,
    /// Explicit catalogs to register by name.
    catalogs: Vec<(String, NamespaceLevel)>,
    /// Optional DataFusion session configuration.
    config: Option<SessionConfig>,
    /// Optional default catalog name.
    /// It will override the default catalog name in [`SessionBuilder::config`] if set
    default_catalog: Option<String>,
    /// Optional default catalog provider.
    default_catalog_provider: Option<Arc<dyn CatalogProvider>>,
    /// Optional default schema name.
    /// It will override the default schema name in [`SessionBuilder::config`] if set
    default_schema: Option<String>,
    /// Optional default schema provider.
    default_schema_provider: Option<Arc<dyn SchemaProvider>>,
}

impl SessionBuilder {
    /// Create a new builder with no namespaces or configuration.
    pub fn new() -> Self {
        Self::default()
    }

    /// Attach a root `LanceNamespace` that is exposed as a dynamic
    /// catalog list via `LanceCatalogProviderList`.
    pub fn with_root(mut self, ns: NamespaceLevel) -> Self {
        self.root = Some(ns);
        self
    }

    /// Register an additional catalog backed by the given namespace.
    ///
    /// The catalog is identified by `name` and can later be combined
    /// with schemas via `SessionBuilder::add_schema` using the same
    /// namespace.
    pub fn add_catalog(mut self, name: &str, ns: NamespaceLevel) -> Self {
        self.catalogs.push((name.to_string(), ns));
        self
    }

    /// Provide an explicit `SessionConfig` for the underlying
    /// `SessionContext`.
    pub fn with_config(mut self, config: SessionConfig) -> Self {
        self.config = Some(config);
        self
    }

    /// Override the default catalog name used by the session.
    pub fn with_default_catalog(
        mut self,
        name: &str,
        catalog_provider: Option<Arc<dyn CatalogProvider>>,
    ) -> Self {
        self.default_catalog = Some(name.to_string());
        self.default_catalog_provider = catalog_provider;
        self
    }

    /// Override the default schema name used by the session.
    pub fn with_default_schema(
        mut self,
        name: &str,
        schema_provider: Option<Arc<dyn SchemaProvider>>,
    ) -> Self {
        self.default_schema = Some(name.to_string());
        self.default_schema_provider = schema_provider;
        self
    }

    /// Build a `SessionContext` with all configured namespaces.
    pub async fn build(self) -> Result<SessionContext> {
        self.check_params_valid()?;
        let config = self.config.unwrap_or_default();
        let options = config.options();
        let default_catalog = self
            .default_catalog
            .unwrap_or_else(|| options.catalog.default_catalog.clone());
        let default_schema = self
            .default_schema
            .unwrap_or_else(|| options.catalog.default_schema.clone());

        let config = config
            .with_default_catalog_and_schema(default_catalog.as_str(), default_schema.as_str());
        let state = SessionStateBuilder::new()
            .with_config(config)
            .with_runtime_env(Arc::new(RuntimeEnv::default()))
            .with_default_features()
            .with_optimizer_rules(replace_simplify_expressions_rule(Optimizer::new().rules))
            .with_physical_optimizer_rules(guard_filter_pushdown_rules(
                PhysicalOptimizer::new().rules,
            ))
            .build();
        let ctx = SessionContext::new_with_state(state);

        if let Some(root) = self.root {
            let catalog_list = Arc::new(LanceCatalogProviderList::try_new(root).await?);
            ctx.register_catalog_list(catalog_list);
        }

        for (catalog_name, namespace) in self.catalogs {
            ctx.register_catalog(
                catalog_name,
                Arc::new(LanceCatalogProvider::try_new(namespace).await?),
            );
        }
        if let Some(catalog_provider) = self.default_catalog_provider {
            if let Some(schema_provider) = self.default_schema_provider {
                catalog_provider.register_schema(default_schema.as_str(), schema_provider)?;
            }
            ctx.register_catalog(default_catalog.as_str(), catalog_provider);
        }

        Ok(ctx)
    }

    fn check_params_valid(&self) -> Result<()> {
        if let (None, Some(schema)) = (&self.default_catalog, &self.default_schema) {
            return Err(datafusion::error::DataFusionError::Internal(format!(
                "Default SchemaProvider {} must be used together with a default CatalogProvider",
                schema
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::SessionBuilder;
    use std::sync::Arc;

    use arrow_array::cast::AsArray;
    use arrow_array::record_batch;
    use arrow_array::types::{Int32Type, Int64Type};
    use arrow_array::{
        ArrayRef, Decimal128Array, Int32Array, Int64Array, RecordBatch, TimestampSecondArray,
    };
    use datafusion::catalog::SchemaProvider;
    use datafusion::catalog::memory::{MemoryCatalogProvider, MemorySchemaProvider};
    use datafusion::datasource::MemTable;
    use datafusion::error::Result;

    #[tokio::test]
    async fn default_catalog_and_schema_are_used_for_sql_queries() -> Result<()> {
        // Construct a simple in-memory orders table using the same style as tests/sql.rs.
        let batch = record_batch!(
            ("order_id", Int32, vec![101, 102, 103]),
            ("customer_id", Int32, vec![1, 2, 3]),
            ("amount", Int32, vec![100, 200, 300])
        )?;
        let schema = batch.schema();
        let table = Arc::new(MemTable::try_new(schema, vec![vec![batch]])?);

        // Create DataFusion's in-memory schema and catalog providers.
        let sales_schema = Arc::new(MemorySchemaProvider::new());
        let retail_catalog = Arc::new(MemoryCatalogProvider::new());
        sales_schema.register_table("orders".to_string(), table)?;

        // Build a SessionContext that uses the memory catalog/schema as defaults.
        let ctx = SessionBuilder::new()
            .with_default_catalog("retail", Some(retail_catalog))
            .with_default_schema("sales", Some(sales_schema))
            .build()
            .await?;

        let extract_count = |batches: &[RecordBatch]| -> i64 {
            let batch = &batches[0];
            let array = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("COUNT should return Int64Array");
            assert_eq!(array.len(), 1);
            array.value(0)
        };

        // Query using explicit schema name.
        let df_with_schema = ctx.sql("SELECT COUNT(*) AS c FROM sales.orders").await?;
        let batches_with_schema = df_with_schema.collect().await?;

        // Query relying on default catalog and schema.
        let df_without_schema = ctx.sql("SELECT COUNT(*) AS c FROM orders").await?;
        let batches_without_schema = df_without_schema.collect().await?;

        let count_with_schema = extract_count(&batches_with_schema);
        let count_without_schema = extract_count(&batches_without_schema);

        assert_eq!(count_with_schema, 3);
        assert_eq!(count_without_schema, 3);
        assert_eq!(count_with_schema, count_without_schema);

        Ok(())
    }

    #[tokio::test]
    async fn sql_simplification_safeguards_applied_to_registered_batches() -> Result<()> {
        let d = Decimal128Array::from(vec![Some(0), Some(100), Some(150), Some(199), Some(200)])
            .with_precision_and_scale(10, 2)?;
        let batch = RecordBatch::try_from_iter([
            (
                "id",
                Arc::new(Int32Array::from(vec![0, 1, 2, 3, 4])) as ArrayRef,
            ),
            (
                "ts",
                Arc::new(TimestampSecondArray::from(vec![0, 1, 2, 3, 4])),
            ),
            ("d", Arc::new(d)),
            (
                "big",
                Arc::new(Int64Array::from(vec![
                    Some(0),
                    Some(5),
                    Some(1_i64 << 40),
                    Some(7),
                    None,
                ])),
            ),
            (
                "x",
                Arc::new(Int32Array::from(vec![
                    Some(1),
                    Some(3),
                    Some(5),
                    None,
                    Some(2),
                ])),
            ),
        ])?;
        let ctx = SessionBuilder::new().build().await?;
        ctx.register_batch("t", batch)?;

        let ids = |batches: &[RecordBatch]| -> Vec<i32> {
            batches
                .iter()
                .flat_map(|b| {
                    b.column(0)
                        .as_primitive::<Int32Type>()
                        .values()
                        .iter()
                        .copied()
                })
                .collect()
        };

        let ts_eq = ctx
            .sql("SELECT id FROM t WHERE ts = TIMESTAMP '1970-01-01 00:00:01.5'")
            .await?
            .collect()
            .await?;
        assert!(ids(&ts_eq).is_empty(), "got {:?}", ids(&ts_eq));

        let ts_lt = ctx
            .sql("SELECT COUNT(*) FROM t WHERE ts < TIMESTAMP '1970-01-01 00:00:01.5'")
            .await?
            .collect()
            .await?;
        let count = ts_lt[0].column(0).as_primitive::<Int64Type>().value(0);
        assert_eq!(count, 2);

        let cast_eq = ctx
            .sql("SELECT id FROM t WHERE CAST(d AS INT) = 1 ORDER BY id")
            .await?
            .collect()
            .await?;
        assert_eq!(ids(&cast_eq), vec![1, 2, 3]);

        let try_cast_ne = ctx
            .sql("SELECT id FROM t WHERE TRY_CAST(big AS INT) != 5 ORDER BY id")
            .await?
            .collect()
            .await?;
        assert_eq!(ids(&try_cast_ne), vec![0, 3]);

        let cast_overflow = match ctx
            .sql("SELECT id FROM t WHERE CAST(big AS INT) != 5")
            .await
        {
            Ok(df) => df.collect().await,
            Err(err) => Err(err),
        };
        let err_msg = cast_overflow
            .expect_err("overflowing narrowing CAST must fail instead of unwrapping")
            .to_string()
            .to_ascii_lowercase();
        assert!(
            err_msg.contains("can't cast value 1099511627776 to type int32")
                && !err_msg.contains("stands for a cast"),
            "{err_msg}"
        );

        let combined_not_in = ctx
            .sql("SELECT id FROM t WHERE x NOT IN (1, 2) OR x NOT IN (3, 4) ORDER BY id")
            .await?
            .collect()
            .await?;
        assert_eq!(ids(&combined_not_in), vec![0, 1, 2, 4]);

        let plan = ctx
            .sql("SELECT SUM(big + 1), SUM(big + 2) FROM t")
            .await?
            .into_optimized_plan()?
            .display_indent()
            .to_string();
        assert!(plan.contains("count(t.big)"), "{plan}");

        Ok(())
    }
}
