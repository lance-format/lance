// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::{
    Mutex, Weak,
    atomic::{AtomicBool, Ordering},
};

use object_store::aws::AwsCredential;

use super::*;
use crate::storage::storage_options::{
    EXPIRES_AT_MILLIS_KEY, REFRESH_OFFSET_MILLIS_KEY, StorageOptionsProvider,
};
use crate::storage::{
    is_same_registered_base_authority, parse_base_scoped_key, resolve_base_scoped_options,
    uri_to_url,
};

// Private to the bounded snapshot cache. Preserve the namespace's original
// default lease before using the standard expiry field as a cache deadline.
const SOURCE_EXPIRY: &str = "__lance_local_aws_base_source_expiry";

fn binding_error() -> Error {
    Error::invalid_input("An inherited S3 base needs an independent per-URI storage binding")
}

fn provider_error() -> object_store::Error {
    object_store::Error::Generic {
        store: "S3",
        source: Box::new(io::Error::other(
            "The authorized S3 base credential binding is invalid or unavailable",
        )),
    }
}

/// Compare only options that select the AWS route. Credential values and
/// request tuning must not enter this comparison.
#[derive(PartialEq, Eq)]
struct AwsRoute {
    endpoint: Option<String>,
    region: Option<String>,
    default_region: Option<String>,
    routing: HashMap<AmazonS3ConfigKey, String>,
    host_headers: HashMap<String, String>,
    profile: Option<String>,
    opendal: bool,
}

impl AwsRoute {
    fn from_options(mut options: StorageOptions) -> Self {
        use AmazonS3ConfigKey::*;
        use object_store::ClientConfigKey::{
            AllowHttp, AllowInvalidCertificates, NoSystemCertificates, ProxyCaCertificate,
            ProxyExcludes, ProxyUrl,
        };
        options.with_env_s3();
        let mut s3 = options.as_s3_options();
        let endpoint = effective_s3_endpoint(&s3).map(ToOwned::to_owned);
        // The unset explicit region can trigger bucket discovery even when a
        // default region exists. These keys do not select the same route.
        let region = s3.remove(&Region);
        let default_region = s3.remove(&DefaultRegion);
        s3.retain(|key, value| match key {
            Bucket | Client(ProxyUrl | ProxyCaCertificate | ProxyExcludes) => true,
            Client(AllowHttp | AllowInvalidCertificates | NoSystemCertificates)
            | VirtualHostedStyleRequest
            | UseDualstackEndpoint
            | S3Express
            | SkipSignature => str_is_truthy(value),
            _ => false,
        });
        for (key, value) in &mut s3 {
            if matches!(
                key,
                Client(AllowHttp | AllowInvalidCertificates | NoSystemCertificates)
                    | VirtualHostedStyleRequest
                    | UseDualstackEndpoint
                    | S3Express
                    | SkipSignature
            ) {
                *value = "true".to_string();
            }
        }
        Self {
            endpoint,
            region,
            default_region,
            routing: s3,
            host_headers: options
                .0
                .iter()
                .filter(|(key, _)| {
                    key.strip_prefix("headers.")
                        .is_some_and(|name| name.eq_ignore_ascii_case("host"))
                })
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect(),
            profile: explicit_s3_profile(&options).map(ToOwned::to_owned),
            opendal: options
                .get("use_opendal")
                .is_some_and(|value| str_is_truthy(value)),
        }
    }

    fn for_base(options: &HashMap<String, String>, base_id: Option<u32>) -> Self {
        Self::from_options(StorageOptions(resolve_base_scoped_options(
            options, base_id,
        )))
    }
}

fn scoped_options(
    options: &HashMap<String, String>,
    base_id: u32,
    default_expiry: Option<&String>,
) -> StorageOptions {
    let mut scoped = StorageOptions(
        options
            .iter()
            .filter_map(|(key, value)| {
                let (id, key) = parse_base_scoped_key(key)?;
                (id == base_id).then(|| (key.to_string(), value.clone()))
            })
            .collect(),
    );
    if has_scoped_auth(&scoped)
        && let Some(expiry) = default_expiry
    {
        scoped
            .0
            .entry(EXPIRES_AT_MILLIS_KEY.into())
            .or_insert_with(|| expiry.clone());
    }
    scoped
}

/// A scoped grant must be complete on its own. In particular, a token by
/// itself cannot be paired with an unscoped key or with ambient credentials.
fn has_scoped_auth(options: &StorageOptions) -> bool {
    options.0.keys().any(|key| {
        matches!(
            AmazonS3ConfigKey::from_str(&key.to_ascii_lowercase()),
            Ok(AmazonS3ConfigKey::AccessKeyId
                | AmazonS3ConfigKey::SecretAccessKey
                | AmazonS3ConfigKey::Token
                | AmazonS3ConfigKey::WebIdentityTokenFile
                | AmazonS3ConfigKey::RoleArn
                | AmazonS3ConfigKey::RoleSessionName
                | AmazonS3ConfigKey::ContainerCredentialsRelativeUri
                | AmazonS3ConfigKey::ContainerCredentialsFullUri
                | AmazonS3ConfigKey::ContainerAuthorizationTokenFile)
        ) || key.eq_ignore_ascii_case("aws_security_token")
            || key.eq_ignore_ascii_case("aws_profile")
            || key.eq_ignore_ascii_case("aws_provider_scheme")
            || key.eq_ignore_ascii_case(EXPIRES_AT_MILLIS_KEY)
    })
}

fn checked_grant(options: &StorageOptions) -> ObjectStoreResult<Arc<AwsCredential>> {
    if options
        .0
        .keys()
        .any(|key| key.eq_ignore_ascii_case("aws_provider_scheme"))
        && !matches!(
            options.aws_provider_scheme(),
            Ok(Some(AwsProviderScheme::Token))
        )
    {
        return Err(provider_error());
    }
    let s3 = options.as_s3_options();
    if explicit_s3_profile(options).is_some()
        || s3.keys().any(|key| {
            matches!(
                key,
                AmazonS3ConfigKey::ContainerCredentialsRelativeUri
                    | AmazonS3ConfigKey::ContainerCredentialsFullUri
                    | AmazonS3ConfigKey::ContainerAuthorizationTokenFile
                    | AmazonS3ConfigKey::WebIdentityTokenFile
                    | AmazonS3ConfigKey::RoleArn
                    | AmazonS3ConfigKey::RoleSessionName
            )
        })
    {
        return Err(provider_error());
    }
    if let Some(expiry) = options.get(EXPIRES_AT_MILLIS_KEY)
        && expiry
            .parse::<u128>()
            .map_or(true, |expiry| expiry <= now_millis())
    {
        return Err(provider_error());
    }
    let required = |key| {
        s3.get(&key)
            .filter(|value| !value.is_empty())
            .cloned()
            .ok_or_else(provider_error)
    };
    let token = match s3.get(&AmazonS3ConfigKey::Token) {
        Some(value) => {
            if value.is_empty() {
                return Err(provider_error());
            }
            Some(value.clone())
        }
        None => None,
    };
    Ok(Arc::new(AwsCredential {
        key_id: required(AmazonS3ConfigKey::AccessKeyId)?,
        secret_key: required(AmazonS3ConfigKey::SecretAccessKey)?,
        token,
    }))
}

fn now_millis() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
}

type WeakCredentials = Weak<dyn CredentialProvider<Credential = AwsCredential>>;

#[derive(Hash, PartialEq, Eq)]
struct BindingKey {
    primary_uri: String,
    base_uri: String,
    base_id: u32,
    allocation: usize,
}

struct BindingEntry {
    local: WeakCredentials,
    bound: Option<WeakCredentials>,
    saw_grant: Arc<AtomicBool>,
}

/// Lives on the raw accessor shared by a table and its checked base bindings.
/// Only weak provider references are kept, so this does not retain stores or
/// form a cycle. Observed revocation survives reconstruction of a base store.
#[derive(Default)]
pub(crate) struct LocalAwsBaseBindings(Mutex<BaseBindings>);

#[derive(Default)]
struct BaseBindings {
    entries: HashMap<BindingKey, BindingEntry>,
    snapshots: Weak<StorageOptionsAccessor>,
}

pub(crate) fn base_aws_credentials(
    primary: &StorageParams,
    base: &StorageParams,
    primary_uri: Option<&str>,
    base_uri: &str,
    base_id: u32,
    trusted_native_branch: bool,
) -> Result<Option<AwsCredentialProvider>> {
    let Some(local) = &primary.aws_credentials else {
        return Ok(None);
    };
    let primary_uri = primary_uri.ok_or_else(binding_error)?;
    let primary_url = uri_to_url(primary_uri)?;
    let base_url = uri_to_url(base_uri)?;
    if !matches!(primary_url.scheme(), "s3" | "s3+ddb")
        || primary_url.scheme() != base_url.scheme()
        || primary_url.query() != base_url.query()
        || !is_same_registered_base_authority(primary_uri, primary.storage_options(), base_uri)?
    {
        return Err(binding_error());
    }
    let empty = HashMap::new();
    let options = primary.storage_options().unwrap_or(&empty);
    let route = AwsRoute::for_base(options, Some(base_id));
    if AwsRoute::for_base(options, None) != route {
        return Err(binding_error());
    }

    let initial_grant = scoped_options(options, base_id, options.get(EXPIRES_AT_MILLIS_KEY));
    let has_grant = has_scoped_auth(&initial_grant);
    let accessor = primary.storage_options_accessor.as_ref();
    let dynamic = accessor.is_some_and(|accessor| accessor.has_provider());
    if dynamic && !trusted_native_branch {
        return Err(binding_error());
    }
    if has_grant && !dynamic {
        checked_grant(&initial_grant).map_err(|_| binding_error())?;
    }
    if !dynamic && !has_grant {
        return Ok(Some(local.clone()));
    }
    let mut effective_base = StorageOptions(base.storage_options().cloned().unwrap_or_default());
    effective_base.with_env_s3();
    validate_explicit_s3_binding(&effective_base)?;
    let accessor = accessor.expect("a scoped grant requires a storage options accessor");
    let key = BindingKey {
        primary_uri: primary_uri.to_string(),
        base_uri: base_uri.to_string(),
        base_id,
        allocation: Arc::as_ptr(local).cast::<()>() as usize,
    };
    let mut bindings = accessor.local_aws_bases.0.lock().unwrap();
    let BaseBindings { entries, snapshots } = &mut *bindings;
    entries.retain(|_, entry| entry.local.strong_count() > 0);
    let entry = entries.entry(key).or_insert_with(|| BindingEntry {
        local: Arc::downgrade(local),
        bound: None,
        saw_grant: Arc::new(AtomicBool::new(has_grant)),
    });
    if let Some(provider) = entry.bound.as_ref().and_then(Weak::upgrade) {
        return Ok(Some(provider));
    }

    let renewable_options = dynamic.then(|| {
        if let Some(snapshot) = snapshots.upgrade() {
            return snapshot;
        }
        let snapshot = Arc::new(StorageOptionsAccessor::with_initial_and_provider(
            HashMap::from([
                (EXPIRES_AT_MILLIS_KEY.into(), "0".into()),
                (REFRESH_OFFSET_MILLIS_KEY.into(), "0".into()),
            ]),
            Arc::new(BaseOptionsSnapshot {
                accessor: accessor.clone(),
            }),
        ));
        *snapshots = Arc::downgrade(&snapshot);
        snapshot
    });
    let provider: AwsCredentialProvider = Arc::new(BaseCredentials {
        base_id,
        route,
        local: local.clone(),
        initial_grant,
        renewable_options,
        saw_grant: entry.saw_grant.clone(),
    });
    entry.bound = Some(Arc::downgrade(&provider));
    Ok(Some(provider))
}

/// Short bounded snapshot reuse coalesces concurrent signed requests. The
/// internal cache deadline does not extend or replace a scoped grant expiry.
#[derive(Debug)]
struct BaseOptionsSnapshot {
    accessor: Arc<StorageOptionsAccessor>,
}

#[lance_derive::async_trait]
impl StorageOptionsProvider for BaseOptionsSnapshot {
    async fn fetch_storage_options(&self) -> Result<Option<HashMap<String, String>>> {
        let mut options = match self.accessor.fetch_local_aws_base_options().await {
            Ok(Some(options)) => options,
            Ok(None) => {
                let mut initial = self
                    .accessor
                    .initial_storage_options()
                    .cloned()
                    .unwrap_or_default();
                initial.retain(|key, _| parse_base_scoped_key(key).is_none());
                initial
            }
            Err(_) => return Err(Error::invalid_input("The S3 base options refresh failed")),
        };
        // The wrapper needs a deadline even if the namespace supplies only
        // routing options. Individual grants keep their original deadline.
        options.remove(SOURCE_EXPIRY);
        if let Some(expiry) = options.insert(
            EXPIRES_AT_MILLIS_KEY.into(),
            (now_millis() + 1000).to_string(),
        ) {
            options.insert(SOURCE_EXPIRY.into(), expiry);
        }
        Ok(Some(options))
    }

    fn provider_id(&self) -> String {
        "local-s3-base-options".to_string()
    }
}

struct BaseCredentials {
    base_id: u32,
    route: AwsRoute,
    local: AwsCredentialProvider,
    initial_grant: StorageOptions,
    renewable_options: Option<Arc<StorageOptionsAccessor>>,
    saw_grant: Arc<AtomicBool>,
}

impl std::fmt::Debug for BaseCredentials {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BaseCredentials(..)")
    }
}

#[lance_derive::async_trait]
impl CredentialProvider for BaseCredentials {
    type Credential = AwsCredential;

    async fn get_credential(&self) -> ObjectStoreResult<Arc<AwsCredential>> {
        let Some(accessor) = &self.renewable_options else {
            return checked_grant(&self.initial_grant);
        };
        let options = accessor
            .get_local_aws_base_snapshot()
            .await
            .map_err(|_| provider_error())?;
        let grant = scoped_options(&options.0, self.base_id, options.0.get(SOURCE_EXPIRY));
        let has_grant = has_scoped_auth(&grant);
        if has_grant {
            self.saw_grant.store(true, Ordering::Release);
        }
        if AwsRoute::for_base(&options.0, Some(self.base_id)) != self.route {
            return Err(provider_error());
        }
        if has_grant {
            checked_grant(&grant)
        } else if self.saw_grant.load(Ordering::Acquire) {
            Err(provider_error())
        } else {
            let credential = self
                .local
                .get_credential()
                .await
                .map_err(|_| provider_error())?;
            // A concurrent refresh may have observed a grant while resolving
            // the local provider. Never return the fallback after that point.
            if self.saw_grant.load(Ordering::Acquire) {
                return Err(provider_error());
            }
            Ok(credential)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::{Storage, StorageRegistry};
    use mock_instant::thread_local::MockClock;
    use std::sync::atomic::AtomicUsize;
    use wiremock::{Mock, MockServer, ResponseTemplate, matchers::method};

    #[derive(Debug)]
    struct NamespaceOptions(Mutex<Option<HashMap<String, String>>>, AtomicUsize);

    #[lance_derive::async_trait]
    impl StorageOptionsProvider for NamespaceOptions {
        async fn fetch_storage_options(&self) -> Result<Option<HashMap<String, String>>> {
            self.1.fetch_add(1, Ordering::Relaxed);
            Ok(self.0.lock().unwrap().clone())
        }

        fn provider_id(&self) -> String {
            "test-namespace-options".into()
        }
    }

    fn credentials(key: &str) -> AwsCredentialProvider {
        Arc::new(StaticCredentialProvider::new(AwsCredential {
            key_id: key.into(),
            secret_key: "fixture-secret".into(),
            token: None,
        }))
    }

    fn scoped_grant(route: &HashMap<String, String>, key: &str) -> HashMap<String, String> {
        let mut options = route.clone();
        options.extend([
            ("base_7.access_key_id".into(), key.into()),
            (
                "base_7.secret_access_key".into(),
                "fixture-grant-secret".into(),
            ),
            (
                "base_7.aws_security_token".into(),
                "fixture-grant-token".into(),
            ),
        ]);
        options
    }

    #[tokio::test]
    async fn renewable_base_binding_is_exact_and_observes_revocation() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(200).set_body_string("payload"))
            .mount(&server)
            .await;
        MockClock::set_system_time(Duration::from_secs(100_000));
        let route = HashMap::from([
            ("aws_endpoint".into(), server.uri()),
            ("aws_allow_http".into(), "true".into()),
            ("aws_region".into(), "us-east-1".into()),
            ("base_7.region".into(), "us-east-1".into()),
        ]);
        let namespace = Arc::new(NamespaceOptions(
            Mutex::new(Some(route.clone())),
            AtomicUsize::new(0),
        ));
        let primary = StorageParams {
            aws_credentials: Some(credentials("ROOT")),
            storage_options_accessor: Some(Arc::new(
                StorageOptionsAccessor::with_initial_and_provider(route.clone(), namespace.clone()),
            )),
            ..Default::default()
        };
        let main = "s3://bucket/orders";
        let base = "s3://bucket/orders/tree/blue";
        let registry = Arc::new(StorageRegistry::default());
        let (store, path) = {
            let scoped = primary
                .for_inherited_base(Some(main), base, 7, true)
                .unwrap();
            assert!(
                scoped
                    .validate_local_aws_base(&uri_to_url(base).unwrap(), Some(8))
                    .is_err()
            );
            assert!(
                Storage::from_uri_and_params(
                    registry.clone(),
                    "s3://bucket/orders/tree/green",
                    &scoped,
                )
                .await
                .is_err()
            );
            let (store, path) = Storage::from_uri_and_params(registry.clone(), base, &scoped)
                .await
                .unwrap();
            let again = primary
                .for_inherited_base(Some(main), base, 7, true)
                .unwrap();
            let (again, _) = Storage::from_uri_and_params(registry.clone(), base, &again)
                .await
                .unwrap();
            assert!(Arc::ptr_eq(&store, &again));
            (store, path)
        };
        store.read_one_all(&path).await.unwrap();

        *namespace.0.lock().unwrap() = Some(scoped_grant(&route, "GRANT1"));
        MockClock::advance_system_time(Duration::from_secs(2));
        store.read_one_all(&path).await.unwrap();

        *namespace.0.lock().unwrap() = Some(scoped_grant(&route, "GRANT2"));
        MockClock::advance_system_time(Duration::from_secs(2));
        store.read_one_all(&path).await.unwrap();

        let alternate = primary
            .for_inherited_base(Some(main), base, 8, true)
            .unwrap();
        let (alternate, _) = Storage::from_uri_and_params(registry.clone(), base, &alternate)
            .await
            .unwrap();
        assert!(!Arc::ptr_eq(&store, &alternate));
        alternate.read_one_all(&path).await.unwrap();

        let mut expired = scoped_grant(&route, "EXPIRED");
        expired.insert(EXPIRES_AT_MILLIS_KEY.into(), "1".into());
        *namespace.0.lock().unwrap() = Some(expired);
        MockClock::advance_system_time(Duration::from_secs(2));
        assert!(store.read_one_all(&path).await.is_err());

        let mut wrong_route = scoped_grant(&route, "OTHER");
        wrong_route.insert(
            "base_7.aws_endpoint_url_s3".into(),
            "http://127.0.0.1:1".into(),
        );
        *namespace.0.lock().unwrap() = Some(wrong_route);
        MockClock::advance_system_time(Duration::from_secs(2));
        assert!(store.read_one_all(&path).await.is_err());

        *namespace.0.lock().unwrap() = None;
        MockClock::advance_system_time(Duration::from_secs(2));
        assert!(store.read_one_all(&path).await.is_err());
        drop((store, registry, alternate));
        let rebound = primary
            .for_inherited_base(Some(main), base, 7, true)
            .unwrap();
        let (rebound, _) = Storage::from_uri_and_params(Arc::default(), base, &rebound)
            .await
            .unwrap();
        assert!(rebound.read_one_all(&path).await.is_err());

        let requests = server.received_requests().await.unwrap();
        let authorizations = requests
            .iter()
            .map(|request| request.headers["authorization"].to_str().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(authorizations.len(), 4);
        for (authorization, key) in authorizations
            .into_iter()
            .zip(["ROOT", "GRANT1", "GRANT2", "ROOT"])
        {
            assert!(authorization.contains(&format!("Credential={key}/")));
        }
    }

    #[tokio::test]
    async fn an_expired_sibling_does_not_invalidate_the_shared_snapshot() {
        MockClock::set_system_time(Duration::from_secs(100_000));
        let route = HashMap::from([("aws_region".into(), "us-east-1".into())]);
        let mut options = scoped_grant(&route, "CURRENT");
        options.extend([
            ("base_8.access_key_id".into(), "EXPIRED".into()),
            ("base_8.secret_access_key".into(), "fixture-secret".into()),
            ("base_8.expires_at_millis".into(), "1".into()),
        ]);
        let namespace = Arc::new(NamespaceOptions(
            Mutex::new(Some(options)),
            AtomicUsize::new(0),
        ));
        let primary = StorageParams {
            aws_credentials: Some(credentials("ROOT")),
            storage_options_accessor: Some(Arc::new(
                StorageOptionsAccessor::with_initial_and_provider(route, namespace.clone()),
            )),
            ..Default::default()
        };
        let main = "s3://bucket/orders";
        let current = primary
            .for_inherited_base(Some(main), main, 7, true)
            .unwrap()
            .aws_credentials
            .unwrap();
        let expired = primary
            .for_inherited_base(Some(main), main, 8, true)
            .unwrap()
            .aws_credentials
            .unwrap();
        assert_eq!(current.get_credential().await.unwrap().key_id, "CURRENT");
        assert!(expired.get_credential().await.is_err());
        assert_eq!(current.get_credential().await.unwrap().key_id, "CURRENT");
        assert_eq!(namespace.1.load(Ordering::Relaxed), 1);
        MockClock::advance_system_time(Duration::from_secs(2));
        assert_eq!(current.get_credential().await.unwrap().key_id, "CURRENT");
        assert_eq!(namespace.1.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn inherited_binding_requires_same_route_and_complete_scoped_auth() {
        let primary_uri = "s3://bucket/orders";
        let base_uri = "s3://bucket/data";
        let fallback = credentials("ROOT");
        let params = |options: &[(&str, &str)]| StorageParams {
            aws_credentials: Some(fallback.clone()),
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                options
                    .iter()
                    .map(|(key, value)| (key.to_string(), value.to_string()))
                    .collect(),
            ))),
            ..Default::default()
        };
        let neutral = params(&[("aws_region", "us-east-1"), ("base_7.region", "us-east-1")]);
        let scoped = neutral
            .for_inherited_base(Some(primary_uri), base_uri, 7, false)
            .unwrap();
        assert!(Arc::ptr_eq(
            scoped.aws_credentials.as_ref().unwrap(),
            &fallback
        ));
        assert!(
            neutral
                .for_inherited_base(Some(primary_uri), "s3://other/data", 7, false)
                .is_err()
        );
        assert!(
            neutral
                .for_inherited_base(None, base_uri, 7, false)
                .is_err()
        );

        let changed = params(&[
            ("aws_endpoint", "https://a"),
            ("base_7.aws_endpoint_url_s3", "https://b"),
        ]);
        assert!(
            changed
                .for_inherited_base(Some(primary_uri), base_uri, 7, false)
                .is_err()
        );
        let partial = params(&[
            ("base_7.aws_session_token", "scoped"),
            ("aws_access_key_id", "global"),
        ]);
        assert!(
            partial
                .for_inherited_base(Some(primary_uri), base_uri, 7, false)
                .is_err()
        );
    }

    #[tokio::test]
    async fn local_provider_errors_are_redacted_and_keep_timeout_classification() {
        #[derive(Debug)]
        struct FailingProvider;

        #[lance_derive::async_trait]
        impl CredentialProvider for FailingProvider {
            type Credential = AwsCredential;

            async fn get_credential(&self) -> ObjectStoreResult<Arc<AwsCredential>> {
                Err(object_store::Error::Generic {
                    store: "fixture",
                    source: Box::new(io::Error::new(io::ErrorKind::TimedOut, "fixture secret")),
                })
            }
        }

        let error = redact_local_aws_credentials(Arc::new(FailingProvider))
            .get_credential()
            .await
            .unwrap_err();
        assert!(!format!("{error:?}").contains("fixture secret"));
        let source = std::error::Error::source(&error)
            .unwrap()
            .downcast_ref::<io::Error>()
            .unwrap();
        assert_eq!(source.kind(), io::ErrorKind::TimedOut);
    }
}
