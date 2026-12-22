// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

use lance_core::error::{Error, Result};
use lance_derive::async_trait;
use object_store::{CredentialProvider, Result as ObjectStoreResult};

use crate::object_store::StorageOptionsAccessor;
#[cfg(any(test, feature = "aws"))]
use crate::object_store::StorageOptionsProvider;
#[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
use crate::object_store::storage_options::find_option;

#[cfg(feature = "aws")]
use object_store::aws::AwsCredential as ObjectStoreAwsCredential;
#[cfg(feature = "azure")]
use object_store::azure::{AzureAccessKey, AzureCredential};
#[cfg(feature = "gcp")]
use object_store::gcp::GcpCredential;

/// Raw dynamic storage options fetched from a credential-vending source.
///
/// Callers must convert this bag into a cloud-specific credential type via
/// `TryFrom<DynamicCredentials>`.
#[derive(Clone)]
pub struct DynamicCredentials(pub HashMap<String, String>);

impl fmt::Debug for DynamicCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("DynamicCredentials")
            .field(&format_args!("[{} keys redacted]", self.0.len()))
            .finish()
    }
}

#[derive(Clone)]
pub struct NamespaceCredentialsProvider<T> {
    accessor: Arc<StorageOptionsAccessor>,
    _credential: PhantomData<T>,
}

impl<T> fmt::Debug for NamespaceCredentialsProvider<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NamespaceCredentialsProvider")
            .field("accessor", &self.accessor)
            .field("credential_type", &std::any::type_name::<T>())
            .finish()
    }
}

impl<T> NamespaceCredentialsProvider<T> {
    pub fn new(accessor: Arc<StorageOptionsAccessor>) -> Self {
        Self {
            accessor,
            _credential: PhantomData,
        }
    }

    #[cfg(any(test, feature = "aws"))]
    pub fn from_provider(provider: Arc<dyn StorageOptionsProvider>) -> Self {
        Self::new(Arc::new(StorageOptionsAccessor::with_provider(provider)))
    }

    #[cfg(feature = "aws")]
    pub fn from_provider_with_initial(
        provider: Arc<dyn StorageOptionsProvider>,
        initial_options: HashMap<String, String>,
    ) -> Self {
        Self::new(Arc::new(StorageOptionsAccessor::with_initial_and_provider(
            initial_options,
            provider,
        )))
    }
}

/// Build a dynamic credential provider for any cloud type, returning `None`
/// if the accessor has no provider or the provider options are incompatible with `T`.
pub async fn build_dynamic_credential_provider<T>(
    accessor: Option<Arc<StorageOptionsAccessor>>,
) -> Result<Option<Arc<dyn CredentialProvider<Credential = T>>>>
where
    T: TryFrom<DynamicCredentials, Error = Error> + fmt::Debug + Send + Sync + 'static,
{
    let Some(accessor) = accessor.filter(|a| a.has_provider()) else {
        return Ok(None);
    };

    let compatible = if let Some(initial) = accessor.initial_storage_options()
        && T::try_from(DynamicCredentials(initial.clone())).is_ok()
    {
        true
    } else {
        let fetched = accessor.refresh_storage_options().await?.0;
        T::try_from(DynamicCredentials(fetched)).is_ok()
    };

    if !compatible {
        return Ok(None);
    }

    Ok(Some(
        Arc::new(NamespaceCredentialsProvider::<T>::new(accessor))
            as Arc<dyn CredentialProvider<Credential = T>>,
    ))
}

fn map_credential_error(error: Error) -> object_store::Error {
    object_store::Error::Generic {
        store: "NamespaceCredentialsProvider",
        source: Box::new(error),
    }
}

#[async_trait]
impl<T> CredentialProvider for NamespaceCredentialsProvider<T>
where
    T: TryFrom<DynamicCredentials, Error = Error> + fmt::Debug + Send + Sync + 'static,
{
    type Credential = T;

    async fn get_credential(&self) -> ObjectStoreResult<Arc<Self::Credential>> {
        let storage_options = self
            .accessor
            .get_storage_options()
            .await
            .map_err(map_credential_error)?;

        let credential = match T::try_from(DynamicCredentials(storage_options.0)) {
            Ok(credential) => credential,
            Err(_) if self.accessor.has_provider() => {
                let storage_options = self
                    .accessor
                    .refresh_storage_options()
                    .await
                    .map_err(map_credential_error)?;
                T::try_from(DynamicCredentials(storage_options.0)).map_err(map_credential_error)?
            }
            Err(error) => return Err(map_credential_error(error)),
        };

        Ok(Arc::new(credential))
    }
}

fn missing_dynamic_credential(kind: &str) -> Error {
    Error::invalid_input(format!(
        "Missing required {kind} credential fields in dynamic storage options"
    ))
}

#[cfg(feature = "azure")]
fn split_azure_sas(sas: &str) -> Result<Vec<(String, String)>> {
    let pairs = url::form_urlencoded::parse(sas.trim_start_matches('?').as_bytes())
        .map(|(key, value)| (key.into_owned(), value.into_owned()))
        .collect::<Vec<_>>();

    if pairs.is_empty() {
        return Err(Error::invalid_input(
            "Azure SAS token is empty or invalid in dynamic storage options",
        ));
    }

    Ok(pairs)
}

#[cfg(feature = "aws")]
impl TryFrom<DynamicCredentials> for ObjectStoreAwsCredential {
    type Error = Error;

    fn try_from(credentials: DynamicCredentials) -> Result<Self> {
        let find = |spellings: &[&str]| find_option(&credentials.0, spellings).cloned();
        let key_id = find(&["aws_access_key_id", "access_key_id"]);
        let secret_key = find(&["aws_secret_access_key", "secret_access_key"]);
        let token = find(&[
            "aws_session_token",
            "aws_token",
            "aws_security_token",
            "session_token",
            "token",
        ]);

        match (key_id, secret_key) {
            (Some(key_id), Some(secret_key)) => Ok(Self {
                key_id,
                secret_key,
                token,
            }),
            _ => Err(missing_dynamic_credential("AWS")),
        }
    }
}

#[cfg(feature = "azure")]
impl TryFrom<DynamicCredentials> for AzureCredential {
    type Error = Error;

    fn try_from(credentials: DynamicCredentials) -> Result<Self> {
        let find = |spellings: &[&str]| find_option(&credentials.0, spellings);
        if let Some(sas) = find(&[
            "azure_storage_sas_token",
            "azure_storage_sas_key",
            "sas_token",
            "sas_key",
        ]) {
            return Ok(Self::SASToken(split_azure_sas(sas)?));
        }

        if let Some(token) = find(&["azure_storage_token", "bearer_token", "token"]) {
            return Ok(Self::BearerToken(token.clone()));
        }

        if let Some(access_key) = find(&[
            "azure_storage_account_key",
            "azure_storage_access_key",
            "azure_storage_master_key",
            "access_key",
            "master_key",
            "account_key",
        ]) {
            return Ok(Self::AccessKey(
                AzureAccessKey::try_new(access_key).map_err(|source| {
                    Error::invalid_input(format!("Invalid Azure access key: {source}"))
                })?,
            ));
        }

        Err(missing_dynamic_credential("Azure"))
    }
}

#[cfg(feature = "gcp")]
impl TryFrom<DynamicCredentials> for GcpCredential {
    type Error = Error;

    fn try_from(credentials: DynamicCredentials) -> Result<Self> {
        let bearer = find_option(&credentials.0, &["google_storage_token"])
            .cloned()
            .ok_or_else(|| missing_dynamic_credential("GCP"))?;

        Ok(Self { bearer })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use rstest::rstest;

    use super::*;
    use crate::object_store::BaseScopedStorageOptionsProvider;
    use crate::object_store::test_utils::StaticMockStorageOptionsProvider;

    /// The credentials base 1 gets when `scoped` overrides `shared` for it.
    async fn base_1_credential<T>(shared: &[(&str, &str)], scoped: &[(&str, &str)]) -> Arc<T>
    where
        T: TryFrom<DynamicCredentials, Error = Error> + fmt::Debug + Send + Sync + 'static,
    {
        let shared = shared.iter().map(|(k, v)| (k.to_string(), v.to_string()));
        let scoped = scoped
            .iter()
            .map(|(k, v)| (format!("base_1.{k}"), v.to_string()));
        let parent = StorageOptionsAccessor::with_static_options(shared.chain(scoped).collect());
        let provider = BaseScopedStorageOptionsProvider::new(Arc::new(parent), Some(1));
        NamespaceCredentialsProvider::<T>::from_provider(Arc::new(provider))
            .get_credential()
            .await
            .expect("base credentials should convert")
    }

    #[cfg(feature = "aws")]
    #[rstest]
    #[case::canonical("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN")]
    #[case::short("ACCESS_KEY_ID", "SECRET_ACCESS_KEY", "TOKEN")]
    #[case::mixed_case("Access_Key_Id", "Aws_Secret_Access_Key", "Session_Token")]
    #[tokio::test]
    async fn test_scoped_aws_credentials_in_any_case(
        #[case] key_id: &str,
        #[case] secret: &str,
        #[case] token: &str,
    ) {
        let shared = [
            ("aws_access_key_id", "shared"),
            ("aws_secret_access_key", "shared"),
            ("aws_session_token", "shared"),
        ];
        let scoped = [(key_id, "id"), (secret, "secret"), (token, "token")];
        let credential = base_1_credential::<ObjectStoreAwsCredential>(&shared, &scoped).await;
        assert_eq!(credential.key_id, "id");
        assert_eq!(credential.secret_key, "secret");
        assert_eq!(credential.token.as_deref(), Some("token"));
    }

    /// `aws_security_token` is read as the session token too, so a scoped token
    /// must replace it, and a scoped `aws_security_token` must replace the shared
    /// token.
    #[cfg(feature = "aws")]
    #[rstest]
    #[case::shared_security_token("AWS_SECURITY_TOKEN", "session_token")]
    #[case::scoped_security_token("aws_session_token", "aws_security_token")]
    #[tokio::test]
    async fn test_scoped_aws_token_replaces_security_token(
        #[case] shared_token: &str,
        #[case] scoped_token: &str,
    ) {
        let shared = [
            ("aws_access_key_id", "shared"),
            ("aws_secret_access_key", "shared"),
            (shared_token, "shared"),
        ];
        let scoped = [
            ("aws_access_key_id", "id"),
            ("aws_secret_access_key", "secret"),
            (scoped_token, "token"),
        ];
        let credential = base_1_credential::<ObjectStoreAwsCredential>(&shared, &scoped).await;
        assert_eq!(credential.key_id, "id");
        assert_eq!(credential.token.as_deref(), Some("token"));
    }

    #[cfg(feature = "azure")]
    #[rstest]
    #[case::sas("azure_storage_sas_token", "AZURE_STORAGE_SAS_KEY", "sig=base1")]
    #[case::bearer("azure_storage_token", "BEARER_TOKEN", "base1")]
    #[case::access_key("azure_storage_account_key", "ACCOUNT_KEY", "YmFzZTE=")]
    #[tokio::test]
    async fn test_scoped_azure_credentials_in_any_case(
        #[case] shared_key: &str,
        #[case] scoped_key: &str,
        #[case] value: &str,
    ) {
        let shared = [(shared_key, "c2hhcmVk")];
        let credential =
            base_1_credential::<AzureCredential>(&shared, &[(scoped_key, value)]).await;
        match credential.as_ref() {
            AzureCredential::SASToken(pairs) => {
                assert_eq!(pairs, &[("sig".to_string(), "base1".to_string())])
            }
            AzureCredential::BearerToken(token) => assert_eq!(token, value),
            AzureCredential::AccessKey(key) => {
                assert_eq!(key, &AzureAccessKey::try_new(value).unwrap())
            }
        }
    }

    #[cfg(feature = "gcp")]
    #[tokio::test]
    async fn test_scoped_gcp_credentials_in_any_case() {
        let shared = [("google_storage_token", "shared")];
        let scoped = [("GOOGLE_STORAGE_TOKEN", "base1")];
        let credential = base_1_credential::<GcpCredential>(&shared, &scoped).await;
        assert_eq!(credential.bearer, "base1");
    }

    #[cfg(feature = "aws")]
    #[tokio::test]
    async fn test_dynamic_aws_credentials() {
        let provider = Arc::new(StaticMockStorageOptionsProvider {
            options: HashMap::from([
                ("aws_access_key_id".to_string(), "AKID".to_string()),
                ("aws_secret_access_key".to_string(), "SECRET".to_string()),
                ("aws_session_token".to_string(), "TOKEN".to_string()),
            ]),
        });

        let credentials =
            NamespaceCredentialsProvider::<ObjectStoreAwsCredential>::from_provider(provider)
                .get_credential()
                .await
                .expect("aws credentials should convert");

        assert_eq!(credentials.key_id, "AKID");
        assert_eq!(credentials.secret_key, "SECRET");
        assert_eq!(credentials.token.as_deref(), Some("TOKEN"));
    }

    #[cfg(feature = "aws")]
    #[tokio::test]
    async fn test_dynamic_aws_credentials_aws_token_alias() {
        let provider = Arc::new(StaticMockStorageOptionsProvider {
            options: HashMap::from([
                ("aws_access_key_id".to_string(), "AKID".to_string()),
                ("aws_secret_access_key".to_string(), "SECRET".to_string()),
                ("aws_token".to_string(), "TOKEN".to_string()),
            ]),
        });

        let credentials =
            NamespaceCredentialsProvider::<ObjectStoreAwsCredential>::from_provider(provider)
                .get_credential()
                .await
                .expect("aws credentials should convert");

        assert_eq!(credentials.token.as_deref(), Some("TOKEN"));
    }

    #[cfg(feature = "aws")]
    #[tokio::test]
    async fn test_dynamic_credentials_fetch_provider_when_initial_has_metadata_only() {
        let provider = Arc::new(StaticMockStorageOptionsProvider {
            options: HashMap::from([
                ("aws_access_key_id".to_string(), "AKID".to_string()),
                ("aws_secret_access_key".to_string(), "SECRET".to_string()),
            ]),
        });
        let accessor = Arc::new(StorageOptionsAccessor::with_initial_and_provider(
            HashMap::from([("region".to_string(), "us-west-2".to_string())]),
            provider,
        ));

        let credentials =
            build_dynamic_credential_provider::<ObjectStoreAwsCredential>(Some(accessor))
                .await
                .expect("dynamic credential provider should build")
                .expect("provider should be returned")
                .get_credential()
                .await
                .expect("provider-vended aws credentials should convert");

        assert_eq!(credentials.key_id, "AKID");
        assert_eq!(credentials.secret_key, "SECRET");
    }

    #[cfg(feature = "azure")]
    #[tokio::test]
    async fn test_dynamic_azure_credentials() {
        let provider = Arc::new(StaticMockStorageOptionsProvider {
            options: HashMap::from([(
                "azure_storage_sas_token".to_string(),
                "?sv=2022-11-02&sp=rl&sig=test".to_string(),
            )]),
        });

        let credentials = NamespaceCredentialsProvider::<AzureCredential>::from_provider(provider)
            .get_credential()
            .await
            .expect("azure credentials should convert");

        match credentials.as_ref() {
            AzureCredential::SASToken(pairs) => {
                assert!(
                    pairs
                        .iter()
                        .any(|(key, value)| key == "sv" && value == "2022-11-02")
                );
                assert!(
                    pairs
                        .iter()
                        .any(|(key, value)| key == "sig" && value == "test")
                );
            }
            other => panic!("expected SAS token, got {other:?}"),
        }
    }

    #[cfg(feature = "azure")]
    #[tokio::test]
    async fn test_dynamic_azure_credentials_short_sas_aliases() {
        for key in ["sas_token", "sas_key"] {
            let provider = Arc::new(StaticMockStorageOptionsProvider {
                options: HashMap::from([(
                    key.to_string(),
                    "?sv=2022-11-02&sp=rl&sig=short".to_string(),
                )]),
            });

            let credentials =
                NamespaceCredentialsProvider::<AzureCredential>::from_provider(provider)
                    .get_credential()
                    .await
                    .unwrap_or_else(|_| panic!("azure credentials should convert for key '{key}'"));

            match credentials.as_ref() {
                AzureCredential::SASToken(pairs) => {
                    assert!(
                        pairs.iter().any(|(k, v)| k == "sig" && v == "short"),
                        "SAS token from key '{key}' should contain sig=short"
                    );
                }
                other => panic!("expected SAS token for key '{key}', got {other:?}"),
            }
        }
    }

    #[cfg(feature = "gcp")]
    #[tokio::test]
    async fn test_dynamic_gcp_credentials() {
        let provider = Arc::new(StaticMockStorageOptionsProvider {
            options: HashMap::from([("google_storage_token".to_string(), "gcp-token".to_string())]),
        });

        let credentials = NamespaceCredentialsProvider::<GcpCredential>::from_provider(provider)
            .get_credential()
            .await
            .expect("gcp credentials should convert");

        assert_eq!(credentials.bearer, "gcp-token");
    }
}
