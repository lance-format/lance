// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use lance::dataset::builder::DatasetBuilder;
use lance::session::Session;
use lance::{Dataset, Result};
use lance_namespace::LanceNamespace;
use lance_namespace::models::{ListNamespacesRequest, ListTablesRequest};

const DEFAULT_NAMESPACE_NAME: &str = "lance";

/// The token to request the next page of a listing with, or `None` at its
/// end. The spec ends a listing at a missing or empty token.
fn next_page_token(page_token: Option<String>) -> Option<String> {
    page_token.filter(|token| !token.is_empty())
}

/// Lightweight wrapper around a Lance namespace handle and identifier.
#[derive(Debug, Clone)]
pub struct NamespaceLevel {
    root: Arc<dyn LanceNamespace>,
    /// Full namespace identifier, e.g. [catalog, schema].
    namespace_id: Option<Vec<String>>,
}

impl From<Arc<dyn LanceNamespace>> for NamespaceLevel {
    fn from(lance_namespace: Arc<dyn LanceNamespace>) -> Self {
        Self::from_root(Arc::clone(&lance_namespace))
    }
}

impl From<(Arc<dyn LanceNamespace>, String)> for NamespaceLevel {
    fn from(lance_namespace: (Arc<dyn LanceNamespace>, String)) -> Self {
        Self::from_namespace(Arc::clone(&lance_namespace.0), vec![lance_namespace.1])
    }
}

impl From<(Arc<dyn LanceNamespace>, Vec<String>)> for NamespaceLevel {
    fn from(lance_namespace: (Arc<dyn LanceNamespace>, Vec<String>)) -> Self {
        Self::from_namespace(Arc::clone(&lance_namespace.0), lance_namespace.1)
    }
}

impl NamespaceLevel {
    /// Construct a namespace rooted at the top-level Lance namespace.
    pub fn from_root(root: Arc<dyn LanceNamespace>) -> Self {
        Self {
            root,
            namespace_id: None,
        }
    }

    /// Construct a namespace for a specific child identifier under the root.
    pub fn from_namespace(root: Arc<dyn LanceNamespace>, namespace_id: Vec<String>) -> Self {
        Self {
            root,
            namespace_id: Some(namespace_id),
        }
    }

    /// Return the full namespace identifier.
    pub fn id(&self) -> Vec<String> {
        self.namespace_id.clone().unwrap_or_default()
    }

    /// Name for this namespace (last component or default).
    pub fn name(&self) -> &str {
        self.namespace_id
            .as_deref()
            .and_then(|v| v.last())
            .map_or(DEFAULT_NAMESPACE_NAME, |relative_name| {
                relative_name.as_str()
            })
    }

    fn child_id(&self, child_name: String) -> Vec<String> {
        match &self.namespace_id {
            Some(namespace_id) => {
                let mut child_namespace = namespace_id.clone();
                child_namespace.push(child_name);
                child_namespace
            }
            None => vec![child_name],
        }
    }

    /// List direct child namespaces.
    pub async fn children(&self) -> Result<Vec<Self>> {
        let namespace_id = self.namespace_id.clone().unwrap_or_default();
        let mut namespaces = Vec::new();
        let mut page_token = None;
        loop {
            let request = ListNamespacesRequest {
                id: Some(namespace_id.clone()),
                page_token,
                limit: None,
                ..Default::default()
            };
            let response = self.root.list_namespaces(request).await?;
            namespaces.extend(response.namespaces);
            page_token = next_page_token(response.page_token);
            if page_token.is_none() {
                break;
            }
        }

        Ok(namespaces
            .into_iter()
            .map(|relative_ns_id| {
                Self::from_namespace(Arc::clone(&self.root), self.child_id(relative_ns_id))
            })
            .collect())
    }

    /// List table names under this namespace.
    pub async fn tables(&self) -> Result<Vec<String>> {
        let namespace_id = self.namespace_id.clone().unwrap_or_default();
        let mut tables = Vec::new();
        let mut page_token = None;
        loop {
            let request = ListTablesRequest {
                id: Some(namespace_id.clone()),
                page_token,
                limit: None,
                ..Default::default()
            };
            let response = self.root.list_tables(request).await?;
            tables.extend(response.tables);
            page_token = next_page_token(response.page_token);
            if page_token.is_none() {
                return Ok(tables);
            }
        }
    }

    /// Load a Lance dataset for the given table name in this namespace.
    pub async fn load_dataset(&self, table_name: &str) -> Result<Dataset> {
        self.load_dataset_in(table_name, None).await
    }

    /// [`Self::load_dataset`], with the caches of `session` if given.
    pub(crate) async fn load_dataset_in(
        &self,
        table_name: &str,
        session: Option<Arc<Session>>,
    ) -> Result<Dataset> {
        let mut builder = DatasetBuilder::from_namespace(
            Arc::clone(&self.root),
            self.child_id(table_name.to_string()),
        )
        .await?;
        if let Some(session) = session {
            builder = builder.with_session(session);
        }
        builder.load().await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use lance_derive::async_trait;
    use lance_namespace::models::{ListNamespacesResponse, ListTablesResponse};

    /// A namespace that returns one name per page, as a server may when it
    /// decides the page size itself.
    #[derive(Debug)]
    struct OnePerPageNamespace {
        names: Vec<String>,
    }

    impl OnePerPageNamespace {
        fn page(&self, page_token: Option<String>) -> (Vec<String>, Option<String>) {
            let start = page_token.map_or(0, |token| token.parse::<usize>().unwrap());
            let next = start + 1;
            let token = (next < self.names.len()).then(|| next.to_string());
            (self.names[start..next].to_vec(), token)
        }
    }

    #[async_trait]
    impl LanceNamespace for OnePerPageNamespace {
        async fn list_namespaces(
            &self,
            request: ListNamespacesRequest,
        ) -> Result<ListNamespacesResponse> {
            let (namespaces, page_token) = self.page(request.page_token);
            Ok(ListNamespacesResponse {
                namespaces,
                page_token,
                ..Default::default()
            })
        }

        async fn list_tables(&self, request: ListTablesRequest) -> Result<ListTablesResponse> {
            let (tables, page_token) = self.page(request.page_token);
            Ok(ListTablesResponse {
                tables,
                page_token,
                ..Default::default()
            })
        }

        fn namespace_id(&self) -> String {
            "OnePerPageNamespace".to_string()
        }
    }

    #[tokio::test]
    async fn test_listing_follows_page_tokens() {
        let names = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        let level = NamespaceLevel::from_root(Arc::new(OnePerPageNamespace {
            names: names.clone(),
        }));

        let children = level.children().await.unwrap();
        let child_names = children.iter().map(|c| c.name()).collect::<Vec<_>>();
        assert_eq!(child_names, vec!["a", "b", "c"]);

        assert_eq!(level.tables().await.unwrap(), names);
    }
}
