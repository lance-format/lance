# Object Store Configuration

Lance supports object stores such as AWS S3 (and compatible stores), Azure Blob Store,
and Google Cloud Storage. Which object store to use is determined by the URI scheme of
the dataset path. For example, `s3://bucket/path` will use S3, `az://bucket/path`
will use Azure, and `gs://bucket/path` will use GCS.

These object stores take additional configuration objects. There are two ways to
specify these configurations: by setting environment variables or by passing them
as storage options when opening or writing a dataset in Python, Rust, or Java.
So for example, to globally set a higher timeout,
you would run in your shell:

```bash
export TIMEOUT=60s
```

If you only want to set the timeout for a single dataset, you can pass it as a
storage option:

=== "Python"

    ```python
    import lance

    ds = lance.dataset("s3://path", storage_options={"timeout": "60s"})
    ```

=== "Rust"

    ```rust
    use std::collections::HashMap;
    use lance::dataset::builder::DatasetBuilder;

    let storage_options = HashMap::from([("timeout".to_string(), "60s".to_string())]);
    let ds = DatasetBuilder::from_uri("s3://path")
        .with_storage_options(storage_options)
        .load()
        .await?;
    ```

=== "Java"

    ```java
    import org.lance.Dataset;
    import org.lance.ReadOptions;
    import java.util.Map;

    ReadOptions options =
        new ReadOptions.Builder()
            .setStorageOptions(Map.of("timeout", "60s"))
            .build();
    try (Dataset ds = Dataset.open("s3://path", options)) {
      // read from ds
    }
    ```

## General Configuration

Lance's native S3, GCS, and Azure backends are built on Apache Arrow [`object_store`](https://docs.rs/object_store/latest/object_store/) and forward recognized [`ClientConfigKey`](https://docs.rs/object_store/latest/object_store/client/enum.ClientConfigKey.html) and provider-specific configuration keys from `storage_options` and environment variables (unknown keys are ignored by the `object_store` parser).

These options apply to all object stores.

| Key                                  | Description                                                                                                                                                                                                                                                                                             |
|--------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `allow_http`                         | Allow non-TLS, i.e. non-HTTPS connections. Default, `False`.                                                                                                                                                                                                                                            |
| `allow_invalid_certificates`         | Skip certificate validation on https connections. Default, `False`. Warning: This is insecure and should only be used for testing.                                                                                                                                                                      |
| `disable_system_certificates`        | Disable certificate validation using the operating system's certificate facilities. Default, `False`.                                                                                                                                                                                                   |
| `block_size`                         | Gap in bytes below which two reads of one file are merged into a single request. Default, `4096` for local files and `65536` for object stores. Larger values cut the request count of scattered reads (for example a `take` of rows spread across a file) at the cost of reading the bytes in between. |
| `download_retry_count`               | Number of times to retry a download. Default, `3`. This limit is applied when the HTTP request succeeds but the response is not fully downloaded, typically due to a violation of `timeout`. Streaming reads share this budget across request and body failures.                                          |
| `connect_timeout`                    | Timeout for only the connect phase of a Client. Default, `5s`.                                                                                                                                                                                                                                          |
| `read_timeout`                       | Timeout applied to each read operation, resetting after a successful read. Useful for detecting stalled connections when response size is unknown beforehand.                                                                                                                                            |
| `timeout`                            | Timeout for the entire request, from connection until the response body has finished. Default, `30s`. This applies to each individual request, so on a large write it must cover one complete multipart part upload; raise it alongside `LANCE_INITIAL_UPLOAD_SIZE`.                                    |
| `default_content_type`               | Default HTTP `Content-Type` header used for uploads.                                                                                                                                                                                                                                                    |
| `http1_only`                         | Only use HTTP/1 connections.                                                                                                                                                                                                                                                                            |
| `http2_only`                         | Only use HTTP/2 connections.                                                                                                                                                                                                                                                                            |
| `http2_keep_alive_interval`          | Interval at which HTTP/2 ping frames are sent to keep a connection alive.                                                                                                                                                                                                                               |
| `http2_keep_alive_timeout`           | Timeout for receiving an acknowledgement of an HTTP/2 keep-alive ping.                                                                                                                                                                                                                                  |
| `http2_keep_alive_while_idle`        | Enable HTTP/2 keep-alive pings for idle connections.                                                                                                                                                                                                                                                    |
| `http2_max_frame_size`               | Maximum HTTP/2 frame size to use.                                                                                                                                                                                                                                                                       |
| `pool_idle_timeout`                  | Length of time an idle connection is kept alive in the connection pool.                                                                                                                                                                                                                                 |
| `pool_max_idle_per_host`             | Maximum number of idle connections maintained per host.                                                                                                                                                                                                                                                 |
| `randomize_addresses`                | Randomize the order of addresses yielded by DNS resolution to spread connections across servers.                                                                                                                                                                                                          |
| `user_agent`                         | User agent string to use in requests.                                                                                                                                                                                                                                                                   |
| `proxy_url`                          | URL of a proxy server to use for requests. Default, `None`.                                                                                                                                                                                                                                             |
| `proxy_ca_certificate`               | PEM-formatted CA certificate for proxy connections.                                                                                                                                                                                                                                                     |
| `proxy_excludes`                     | List of hosts that bypass proxy. This is a comma separated list of domains and IP masks. Any subdomain of the provided domain will be bypassed. For example, `example.com, 192.168.1.0/24` would bypass `https://api.example.com`, `https://www.example.com`, and any IP in the range `192.168.1.0/24`. |
| `client_max_retries`                 | Number of times for the object store client to retry the request. Default, `3`.                                                                                                                                                                                                                         |
| `client_retry_timeout`               | Timeout for the object store client to retry the request in seconds. Default, `180`.                                                                                                                                                                                                                    |
| `scheduler_error_mode`               | Scheduler error handling. `best_effort` preserves the default behavior. `fail_fast` returns the first observed error and cancels the remaining physical reads in the same logical request. Other requests are not cancelled.                                                                            |
| `object_store_cache_prune_threshold` | Smallest number of cached object stores at which a session's object store cache sweeps out entries for stores that are no longer in use. Default, `64`; `0` disables the sweep. The cache is shared by every dataset opened with the same session, and the last value seen applies to all of them. Mainly relevant when a shared session opens many tables with distinct storage options, such as tables opened through a namespace that vends per-table credentials. |

The native S3, Azure and GCS clients also accept these retry backoff settings.
Each storage option takes precedence over its environment variable and then the default.
These settings do not configure OpenDAL's retry layer.

| Storage option | Environment variable | Default | Description |
| --- | --- | --- | --- |
| `client_backoff_init_ms` | `LANCE_CLIENT_BACKOFF_INIT_MS` | `100` | Initial retry delay in milliseconds. Must be positive and no greater than the maximum. |
| `client_backoff_max_ms` | `LANCE_CLIENT_BACKOFF_MAX_MS` | `15000` | Maximum retry delay in milliseconds. |
| `client_backoff_base` | `LANCE_CLIENT_BACKOFF_BASE` | `2.0` | Decorrelated jitter multiplier. Must be finite and greater than 1; multiplying the maximum delay in seconds by this value must remain finite. |

The first retry waits for the initial delay. Subsequent delays are sampled between
the initial delay and the previous delay multiplied by the base, then capped at
the maximum. These client settings are independent of
[AIMD retry backoff](performance.md#cloud-store-throttling).

Streaming downloads resume from the first undelivered byte using the original
ETag or object version, including when copying a whole object or a byte range.
Body errors propagate if no identifier can be used with a conditional request
supported by the provider. Resumed responses with a different object identity,
size, or byte range are rejected.

An engine can apply `scheduler_error_mode` to every operation in a session by
adding it to the storage options used for every dataset open. For example, a
Python-based engine can merge the session setting before calling Lance:

```python
session_storage_options = {"scheduler_error_mode": "fail_fast"}
dataset = lance.dataset(uri, storage_options=session_storage_options)
```

The engine-facing configuration name is engine-specific. It must ultimately be
forwarded to Lance as the `scheduler_error_mode` storage option.

For example, a Lance Spark catalog named `lance` forwards settings below its
`storage` prefix:

```bash
spark-sql --conf "spark.sql.catalog.lance.storage.scheduler_error_mode=fail_fast"
```

### Local file reads

For a local path or `file://` URI, select a reader through `storage_options`.
No extra provider registration is needed. The options leave the dataset URI
and write behavior unchanged.

| `local_read_mode` | `local_read_engine` | Behavior |
| --- | --- | --- |
| `buffered` (default) | `standard` (default) | Read through the OS page cache. |
| `direct` | `standard` | Request `O_DIRECT` on Linux to bypass the page cache. |
| `buffered` | `io_uring` | Submit buffered reads through Linux io_uring. |
| `direct` | `io_uring` | Unsupported combination. Opening the dataset fails. |

```python
import lance

dataset = lance.dataset("/data/frames.lance", storage_options={"local_read_mode": "direct"})
```

Direct I/O can help with large reads of data that will not be reused soon.
Repeated small reads may benefit more from the page cache. Files no larger
than the read block size may be buffered in full. If the filesystem reports
that direct I/O is unavailable, Lance logs a warning and uses buffered reads.

Both Linux options require an unwrapped native local store. The existing
`file+uring://` scheme implies `local_read_engine=io_uring`. A registered
`file+direct://` scheme implies `local_read_mode=direct`. Conflicting options
raise an error.

### Local tag coordination

Local tag writers that use an external lock can set `local_tag_external_coordination` to `"true"` to bypass Lance's tag lock. All writers of the same tag must participate in that coordination. See [Tags and branches](tags_and_branches.md).

### Concurrent local dataset creation

On a supported native filesystem, Lance coordinates the first manifest of a
new dataset across both manifest naming schemes. The first writer to publish
wins. If two callers submit the same staged transaction, the second caller can
recover the committed version by reading it back.

Deep clones on these filesystems also hold the publication lock while copying
data and managed blobs whose destination names are reused. A competing writer
can proceed after the clone publishes or releases the lock.

This guarantee requires each writer to use the native initial-commit protocol
through a supported local mount. Older writers, custom commit handlers, and
remote or unverified mounts may use per-manifest-path publication. For those
configurations, coordinate initial creation outside Lance.

### Local filesystem durability

Set `local_fsync` to `"true"` for local datasets when writes must be durable
before they return:

=== "Python"

    ```python
    import lance
    import pyarrow as pa

    lance.write_dataset(
        pa.table({"id": [1]}),
        "/path/to/data.lance",
        storage_options={"local_fsync": "true"},
    )
    ```

=== "Rust"

    ```rust
    use std::collections::HashMap;
    use std::sync::Arc;
    use lance::dataset::{WriteMode, WriteParams};
    use lance::io::{StorageParams, StorageOptionsAccessor};
    use lance::Dataset;

    let storage_options = HashMap::from([("local_fsync".to_string(), "true".to_string())]);
    let write_params = WriteParams {
        mode: WriteMode::Overwrite,
        store_params: Some(StorageParams {
            storage_options_accessor: Some(Arc::new(
                StorageOptionsAccessor::with_static_options(storage_options),
            )),
            ..Default::default()
        }),
        ..Default::default()
    };
    let ds = Dataset::write(reader, "/path/to/data.lance", Some(write_params)).await?;
    ```

=== "Java"

    ```java
    import org.lance.Dataset;
    import org.lance.WriteParams;
    import java.util.Map;

    try (Dataset ds =
        Dataset.write()
            .allocator(allocator)
            .reader(reader)
            .uri("/path/to/data.lance")
            .mode(WriteParams.WriteMode.OVERWRITE)
            .storageOptions(Map.of("local_fsync", "true"))
            .execute()) {
      // durable write committed
    }
    ```

The default is `"false"`. When enabled, Lance syncs local data, transaction,
and manifest files before reporting successful writes, including copied files
during deep clones. Local copies use the destination's setting. On Unix it also
syncs their directory entries, including newly created directories. This increases
write latency. Pass the option again when reopening a dataset for later writes;
it is a store setting, not a dataset property. Only `"true"` and `"false"` are accepted.

### Local writer thread

Set `local_writer_thread` to `"true"` to write local files from a dedicated
thread instead of tokio's per-write blocking tasks. This is much faster for
large sequential writes. The default is `"false"`. Only `"true"` and `"false"` are accepted.

With the thread enabled, `flush` only means the data is queued, and a write
error can surface on a later write, flush or shutdown. Files are published only
after shutdown has waited for the thread, so writers that finish normally are
unaffected. Each writer also holds up to a few multiples of its write size in
queued chunks, plus the one being filled and the one being written.

### Bulk copy strategy

Lance streams bulk index-file movement and dataset deep-clone files through
read and write APIs by default. This avoids requiring a provider-native copy
operation and works across different object stores.

Set `LANCE_IO_SERVER_SIDE_COPY_ENABLED` to a truthy value (`1`, `true`, `on`,
`yes`, or `y`, case-insensitive) to opt cloud copies whose source and destination
share the same object-store client into the provider-native server-side copy
operation. Cross-client, cross-store, and local copies do not use this setting.
Native copy can reduce client bandwidth and transfer cost, but it requires copy
support from the object-store integration and is subject to the provider
request's timeout and retry behavior.

Deep clone bounds non-local file movement to four concurrent files by default.
Set `LANCE_DEEP_CLONE_STREAM_CONCURRENCY` to a positive integer to override this
operation-specific limit. The bound also applies when server-side copy is
enabled because S3 and GCS copies above the provider's single-copy size limit
fall back to streaming through Lance.

## Per-Base Configuration

A dataset can register additional base paths that store part of its data, and each
base may live in a different bucket, account, or storage provider. A storage option
key of the form `base_<id>.<key>` applies `<key>` only to the base path with that
manifest id. Every base inherits the unscoped options; base-scoped entries add to or
override them for that base only, whichever accepted spelling of the S3, Azure or GCS
option each side uses.

```python
import lance
ds = lance.dataset(
    "az://account-a/path",
    storage_options={
        # Shared defaults, used by the primary dataset and inherited by bases
        "account_name": "account-a",
        "account_key": "key-a",
        # Overrides for the base path with id 1
        "base_1.account_name": "account-b",
        "base_1.account_key": "key-b",
    },
)
```

Base ids are assigned when bases are registered (`initial_bases` ids are assigned
sequentially starting at 1, in order) and can be inspected with
`ds.base_paths()`. The returned dictionary maps each base id to its registered
`DatasetBasePath`; its iteration order is unspecified, and it does not include the
primary storage unless that path was explicitly registered as a base.

Keys that do not match `base_<id>.<key>` exactly (e.g. `base_url`) are treated as
regular storage options. Per-base parameter maps (`base_store_params`, keyed
by base path URI or URI prefix) take precedence over base-scoped keys for that base.

## S3 Configuration

S3 (and S3-compatible stores) have additional configuration options that configure
authorization and S3-specific features (such as server-side encryption).

AWS credentials can be set in the environment variables `AWS_ACCESS_KEY_ID`,
`AWS_SECRET_ACCESS_KEY`, and `AWS_SESSION_TOKEN`. Alternatively, they can be
passed as parameters to the `storage_options` parameter:

=== "Python"

    ```python
    import lance

    ds = lance.dataset(
        "s3://bucket/path",
        storage_options={
            "access_key_id": "my-access-key",
            "secret_access_key": "my-secret-key",
            "session_token": "my-session-token",
        },
    )
    ```

=== "Rust"

    ```rust
    use std::collections::HashMap;
    use lance::dataset::builder::DatasetBuilder;

    let storage_options = HashMap::from([
        ("access_key_id".to_string(), "my-access-key".to_string()),
        ("secret_access_key".to_string(), "my-secret-key".to_string()),
        ("session_token".to_string(), "my-session-token".to_string()),
    ]);
    let ds = DatasetBuilder::from_uri("s3://bucket/path")
        .with_storage_options(storage_options)
        .load()
        .await?;
    ```

=== "Java"

    ```java
    import org.lance.Dataset;
    import org.lance.ReadOptions;
    import java.util.Map;

    ReadOptions options =
        new ReadOptions.Builder()
            .setStorageOptions(
                Map.of(
                    "access_key_id", "my-access-key",
                    "secret_access_key", "my-secret-key",
                    "session_token", "my-session-token"))
            .build();
    try (Dataset ds = Dataset.open("s3://bucket/path", options)) {
      // read from ds
    }
    ```

If you are using AWS SSO, set the `aws_profile` storage option or the
`AWS_PROFILE` environment variable. An explicit `aws_profile` takes precedence
over the environment variable.

The following keys can be used as both environment variables or keys in the
`storage_options` parameter (see [`AmazonS3ConfigKey`](https://docs.rs/object_store/latest/object_store/aws/enum.AmazonS3ConfigKey.html) for the full upstream reference, including encryption keys; general HTTP client options in [General Configuration](#general-configuration) can also be prefixed with `aws_`):

| Key                                                                         | Description                                                                                                                                      |
|-----------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------|
| `aws_region` / `region`                                                     | The AWS region the bucket is in. This can be automatically detected when using AWS S3, but must be specified for S3-compatible stores.           |
| `aws_profile`                                                               | The AWS shared profile used for credentials. Native S3 also uses its region and endpoint when unset. Defaults to `AWS_PROFILE`.                  |
| `aws_access_key_id` / `access_key_id`                                       | The AWS access key ID to use.                                                                                                                    |
| `aws_secret_access_key` / `secret_access_key`                               | The AWS secret access key to use.                                                                                                                |
| `aws_session_token` / `aws_token` / `session_token` / `token`               | The AWS session token to use.                                                                                                                    |
| `aws_endpoint` / `aws_endpoint_url` / `endpoint` / `endpoint_url`           | The endpoint to use for S3-compatible stores.                                                                                                    |
| `aws_endpoint_url_s3`                                                       | Service-specific S3 endpoint URL; takes precedence over `aws_endpoint` when set.                                                                 |
| `aws_conditional_put` / `conditional_put`                                   | Set to `etag` (default) to require `If-Match` for tag retargets and metadata replacements, or `disabled` for unconditional updates. The native S3 client also applies this setting to conditional creates. |
| `aws_copy_if_not_exists` / `copy_if_not_exists`                             | Strategy used to perform atomic `copy_if_not_exists` operations (for example `multipart`, `header:<name>:<value>`, or `header-with-status:<name>:<value>:<status>`). |
| `aws_virtual_hosted_style_request` / `virtual_hosted_style_request`         | Whether to use virtual hosted-style requests, where bucket name is part of the endpoint. Meant to be used with `aws_endpoint`. Default, `False`. |
| `aws_use_dualstack_endpoint` / `use_dualstack_endpoint`                     | Whether to use AWS dual-stack (IPv4/IPv6) endpoints. Default, `False`.                                                                           |
| `aws_s3_express` / `s3_express`                                             | Whether to use S3 Express One Zone endpoints. Default, `False`. See more details below.                                                          |
| `aws_request_payer` / `request_payer`                                       | Set to `true` to enable S3 Requester Pays (`x-amz-request-payer: requester`).                                                                    |
| `aws_unsigned_payload` / `unsigned_payload`                                 | Avoid computing the payload checksum when calculating SigV4 signatures (`UNSIGNED-PAYLOAD`).                                                      |
| `aws_checksum_algorithm` / `checksum_algorithm`                             | Checksum algorithm to include in S3 upload requests (for example `sha256`).                                                                      |
| `aws_skip_signature` / `skip_signature`                                     | Skip signing requests, useful for anonymous access to public buckets.                                                                            |
| `aws_disable_tagging` / `disable_tagging`                                   | Ignore object tags on writes when the backing S3-compatible store does not support tagging.                                                      |
| `aws_disable_bulk_delete` / `disable_bulk_delete`                           | Issue single-object `DELETE` requests instead of bulk `DeleteObjects` (`POST /?delete`), useful for S3-compatible providers that omit `DeleteObjects`. |
| `aws_server_side_encryption` / `server_side_encryption`                     | The server-side encryption algorithm to use. Must be one of `"AES256"`, `"aws:kms"`, `"aws:kms:dsse"`, or `"sse-c"`. Default, `None`.          |
| `aws_sse_kms_key_id` / `sse_kms_key_id`                                     | The KMS key ID to use for server-side encryption. If set, `aws_server_side_encryption` must be `"aws:kms"` or `"aws:kms:dsse"`.                  |
| `aws_sse_bucket_key_enabled` / `sse_bucket_key_enabled`                     | Whether to use bucket keys for server-side encryption.                                                                                           |
| `aws_sse_customer_key_base64` / `sse_customer_key_base64`                   | Base64-encoded 256-bit customer-provided encryption key; requires `aws_server_side_encryption="sse-c"`.                                          |

Native S3 authentication uses Lance's AWS SDK credential chain rather than upstream `object_store`'s IMDS, ECS, or IRSA `storage_options` keys. Configure container, web-identity, and EC2 metadata credentials with the standard AWS SDK environment variables (`AWS_CONTAINER_CREDENTIALS_RELATIVE_URI`, `AWS_CONTAINER_CREDENTIALS_FULL_URI`, `AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE`, `AWS_CONTAINER_AUTHORIZATION_TOKEN`, `AWS_WEB_IDENTITY_TOKEN_FILE`, `AWS_ROLE_ARN`, `AWS_ROLE_SESSION_NAME`, `AWS_EC2_METADATA_SERVICE_ENDPOINT`, `AWS_EC2_METADATA_SERVICE_ENDPOINT_MODE`, and `AWS_EC2_METADATA_DISABLED`), and use `aws_provider_scheme` when selecting a specific provider per dataset — see [Credential provider selection](#credential-provider-selection).

With conditional PUT enabled, the native S3 client sends `If-None-Match: *`
when writing an ordinary V2 dataset data file under a generated name in a
single PUT. On a store that honors this precondition, the request fails if
the destination already exists.

For ordinary `s3://` buckets, Lance still discovers the bucket region when neither
`aws_region` / `region` nor a custom endpoint is set. The profile's region is used
only when a custom endpoint is configured.

When `aws_endpoint` / `endpoint` is unset, the selected profile's top-level
`endpoint_url` is used for the S3 store. Service-specific endpoints under
`[services]` are not read by this path.

`aws_profile` is a static storage option and participates in the object store
cache identity. With a dynamic `StorageOptionsProvider`, cache identity is the
provider's `provider_id`; a provider that can return different profiles must
include that in its ID.

The OpenDAL (`use_opendal`) path accepts `aws_profile` as an alias for OpenDAL's
`profile`, but still requires an explicit region for S3-compatible endpoints.

`aws_profile` applies to the S3 object store and to the DynamoDB commit handler
for `s3+ddb://`. The DynamoDB client uses the same explicit profile credentials
and signing region when `aws_region` / `region` is not set. Its endpoint remains
`dynamodb_endpoint` / `DYNAMODB_ENDPOINT` and is independent of the S3 profile
endpoint. The ordinary S3 endpoint/region discovery described above is unchanged.

### Credential provider selection

By default, Lance uses the standard AWS credential provider chain (environment
variables, shared config file, web identity tokens, ECS, EC2 instance metadata).

The `aws_provider_scheme` storage option pins a dataset to a specific credential
provider, which is useful when two datasets in the same process need different
AWS auth (for example, one bucket using IRSA and another using ECS container
credentials).

| Value | Behavior |
|-------|----------|
| `token` | Use static access-key credentials. Returns an error if `aws_access_key_id` and `aws_secret_access_key` are not set. |
| `ecs` | Use the ECS/Pod Identity container credential endpoint. Reads `AWS_CONTAINER_CREDENTIALS_FULL_URI` or `AWS_CONTAINER_CREDENTIALS_RELATIVE_URI` (and `AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE` or `AWS_CONTAINER_AUTHORIZATION_TOKEN` if set) from the environment. |
| `irsa` | Use IRSA (IAM Roles for Service Accounts) web identity token credentials. Reads `AWS_WEB_IDENTITY_TOKEN_FILE`, `AWS_ROLE_ARN`, and optionally `AWS_ROLE_SESSION_NAME` from the environment. |

```python
import lance

# Bucket A — use IRSA (web identity token from the environment)
ds_a = lance.dataset(
    "s3://bucket-a/path",
    storage_options={"aws_provider_scheme": "irsa"},
)

# Bucket B — use ECS container credentials
ds_b = lance.dataset(
    "s3://bucket-b/path",
    storage_options={"aws_provider_scheme": "ecs"},
)
```

### S3-compatible stores

Lance can also connect to S3-compatible stores, such as MinIO. To do so, you must
specify both region and endpoint:

=== "Python"

    ```python
    import lance

    ds = lance.dataset(
        "s3://bucket/path",
        storage_options={
            "region": "us-east-1",
            "endpoint": "http://minio:9000",
        },
    )
    ```

=== "Rust"

    ```rust
    use std::collections::HashMap;
    use lance::dataset::builder::DatasetBuilder;

    let storage_options = HashMap::from([
        ("region".to_string(), "us-east-1".to_string()),
        ("endpoint".to_string(), "http://minio:9000".to_string()),
    ]);
    let ds = DatasetBuilder::from_uri("s3://bucket/path")
        .with_storage_options(storage_options)
        .load()
        .await?;
    ```

=== "Java"

    ```java
    import org.lance.Dataset;
    import org.lance.ReadOptions;
    import java.util.Map;

    ReadOptions options =
        new ReadOptions.Builder()
            .setStorageOptions(
                Map.of(
                    "region", "us-east-1",
                    "endpoint", "http://minio:9000"))
            .build();
    try (Dataset ds = Dataset.open("s3://bucket/path", options)) {
      // read from ds
    }
    ```

This can also be done with the `AWS_ENDPOINT` and `AWS_DEFAULT_REGION` environment variables.

!!! warning

    Safe concurrent writes through `s3://` require the store to atomically enforce
    create-only `PutObject` requests with `If-None-Match: *`. Some S3-compatible
    stores, including Garage, accept this header but ignore the condition and
    overwrite existing objects. Concurrent writers can then both report success
    while silently losing acknowledged data.

    Lance does not check whether the store enforces this condition. Before using
    concurrent writers, verify that your provider supports atomic conditional
    writes, or configure a [custom distributed commit lock](#custom-commit-locks)
    shared by every writer. Reads do not require a commit lock.

    The default native S3 `copy_if_not_exists` implementation uses multipart copy
    and also requires `CompleteMultipartUpload` to enforce the destination
    `If-None-Match: *` condition. Configurations using conditional `CopyObject`
    require the same condition on that API. Support for conditional `PutObject`
    does not imply support for either copy API. S3 namespace reservation and
    deregistration markers use conditional `PutObject`, but other conditional-copy
    consumers still depend on the configured copy API's enforcement.

#### Custom commit locks

In Python, pass `commit_lock` to `lance.write_dataset` when creating or appending
to a dataset, and to `lance.dataset` when opening a dataset for subsequent writes.
The callback accepts the manifest version to commit and returns a context manager
that acquires a distributed lock on entry and releases it on exit. Hold the lock
for the entire context and release it even if the commit raises an exception.

Every writer to the same dataset must use the same lock service and lock key for
that dataset (optionally including the manifest version). The lock must coordinate
writers across all processes and machines; a process-local lock is insufficient.

Rust applications can provide a
[`CommitLock`](https://docs.rs/lance-table/latest/lance_table/io/commit/trait.CommitLock.html)
implementation or a custom
[`CommitHandler`](https://docs.rs/lance-table/latest/lance_table/io/commit/trait.CommitHandler.html).

!!! note "Custom commit handlers and retention"

    Cleanup and version expiry resolve the snapshots they retain through
    `resolve_cleanup_location`. If a custom `CommitHandler`'s
    `resolve_version_location` registers, finalizes, or repairs a missing
    version, override `resolve_cleanup_location` with a read-only lookup.
    Otherwise `cleanup(...).explain()` or `explain_expire_versions()`
    can publish a version simply by inspecting the table. Override
    `cleanup_manifest` as well when a listed copy needs the same read-only
    treatment.

    ```rust
    async fn resolve_cleanup_location(
        &self,
        base: &Path,
        version: Option<u64>,
        storage: &Storage,
    ) -> Result<ManifestLocation> {
        // Read the catalog or storage without registering, finalizing, or
        // repairing a version. Delegate to the inner handler rather than to
        // `self.resolve_version_location` when that method can repair.
        ...
    }
    ```

### S3 Express (Directory Bucket)

Lance supports [S3 Express One Zone](https://aws.amazon.com/s3/storage-classes/express-one-zone/) buckets,
a.k.a. S3 directory buckets.
S3 Express buckets only support connecting from an EC2 instance within the same
region.
By default, Lance automatically recognize the `--x-s3` suffix of an express bucket,
there is no special configuration needed.

In case of an access point or private link that hides the bucket name,
you can configure express bucket access explicitly through storage option `s3_express`.

```python
import lance
ds = lance.dataset(
    "s3://my-bucket--use1-az4--x-s3/path/imagenet.lance",
    storage_options={
        "region": "us-east-1",
        "s3_express": "true",
    }
)
```

## Google Cloud Storage Configuration

GCS credentials are configured by setting the `GOOGLE_SERVICE_ACCOUNT` environment
variable to the path of a JSON file containing the service account credentials.
Alternatively, you can pass the path to the JSON file in the `storage_options`

```python
import lance
ds = lance.dataset(
    "gs://my-bucket/my-dataset",
    storage_options={
        "service_account": "path/to/service-account.json",
    }
)
```

!!! note

    By default, GCS uses HTTP/1 for communication, as opposed to HTTP/2. This improves
    maximum throughput significantly. However, if you wish to use HTTP/2 for some reason,
    you can set the environment variable `HTTP1_ONLY` to `false`.

The following keys can be used as both environment variables or keys in the
`storage_options` parameter (see [`GoogleConfigKey`](https://docs.rs/object_store/latest/object_store/gcp/enum.GoogleConfigKey.html) for the full upstream reference; general HTTP client options in [General Configuration](#general-configuration) can also be prefixed with `google_`):

| Key | Description |
|-----|-------------|
| `google_service_account` / `google_service_account_path` / `service_account` / `service_account_path` | Path to the service account JSON file. |
| `google_service_account_key` / `service_account_key` | The serialized service account key. |
| `google_application_credentials` / `application_credentials` | Path to the application credentials. |
| `google_bearer_token` / `bearer_token` | Explicit static OAuth bearer token (not refreshed automatically). |
| `google_base_url` / `base_url` | Override the base URL used for GCS API requests (useful for emulators or Private Service Connect endpoints). |
| `google_skip_signature` / `skip_signature` | Skip request signing, useful for anonymous access to public buckets. |
| `google_disable_bulk_delete` / `disable_bulk_delete` | Disable JSON batch delete requests (`POST /batch/storage/v1`) and delete objects individually instead. |

## Azure Blob Storage Configuration

### Dataset URIs

Lance uses the same Azure URI resolver in Rust, Python, and Java builds with Azure
support. The table and examples below use the default Azure backend.

| Service | Dataset URI | Account configuration |
|---------|-------------|-----------------------|
| Azure Blob Storage | `az://<container>/<path>` | Set `account_name` in storage options or `AZURE_STORAGE_ACCOUNT_NAME` in the environment. |
| Azure Blob Storage | `az://<container>@<account>.blob.core.windows.net/<path>` | The URI supplies the account. This form also accepts the `dfs.core.windows.net` suffix. |
| Azure Data Lake Storage Gen2 | `abfss://<filesystem>@<account>.dfs.core.windows.net/<path>` | The URI supplies the account. |
| Azure Data Lake Storage Gen2 | `abfss://<filesystem>/<path>` | Set `account_name` in storage options or `AZURE_STORAGE_ACCOUNT_NAME` in the environment. |
| Microsoft Fabric OneLake | `abfss://<workspace>@onelake.dfs.fabric.microsoft.com/<item>.lakehouse/Files/<path>` | The URI supplies the account and selects the Fabric endpoint. |

Use the default Azure backend (`use_opendal=false`) for datasets with a non-empty
URI path. With `use_opendal=true`, requests for `az://` and `abfss://` can repeat
the dataset prefix in the object path.

The qualified `az://` form requires a full account hostname. A bare authority
such as `az://container@account/path` fails Azure URL validation. The default
registry returns an unsupported-scheme error for `abfs://`, `adl://`, and direct
`https://` URLs for Azure Blob Storage, ADLS Gen2, and OneLake.

For example, with Azure credentials configured, open an ADLS Gen2 dataset using
its filesystem name and account hostname.

```python
import lance

ds = lance.dataset(
    "abfss://myfilesystem@storageaccount.dfs.core.windows.net/example.lance"
)
```

For OneLake, provide a Microsoft Entra token for the Storage audience. If the
workspace name contains spaces, use
`abfss://<workspace-guid>@onelake.dfs.fabric.microsoft.com/<item-guid>/Files/<path>`.
See
[Connecting to Microsoft OneLake](https://learn.microsoft.com/en-us/fabric/onelake/onelake-access-api).

```python
import os

import lance

ds = lance.dataset(
    "abfss://analytics@onelake.dfs.fabric.microsoft.com/events.lakehouse/Files/example.lance",
    storage_options={"azure_storage_token": os.environ["AZURE_STORAGE_TOKEN"]},
)
```

### Credentials and storage options

Azure Blob Storage credentials can be configured by setting the `AZURE_STORAGE_ACCOUNT_NAME`
and `AZURE_STORAGE_ACCOUNT_KEY` environment variables. Alternatively, you can pass
the account name and key in the `storage_options` parameter:

```python
import lance
ds = lance.dataset(
    "az://my-container/my-dataset",
    storage_options={
        "account_name": "some-account",
        "account_key": "some-key",
    }
)
```

To authenticate with `DefaultAzureCredential` from the `azure-identity` Python package, fetch a bearer token for Azure Storage and pass it in `azure_storage_token`. Because `storage_options` only accepts string values, pass the token string rather than the `DefaultAzureCredential` instance.

```python
from azure.identity import DefaultAzureCredential
import lance

token = DefaultAzureCredential().get_token("https://storage.azure.com/.default").token
ds = lance.dataset(
    "az://my-container/my-dataset",
    storage_options={
        "account_name": "some-account",
        "azure_storage_token": token,
    },
)
```

`get_token` returns a short-lived bearer token that is not refreshed automatically by `storage_options`. For long-running workloads, fetch a fresh token before it expires and reopen the dataset.

These keys can be used as both environment variables or keys in the `storage_options` parameter (see [`AzureConfigKey`](https://docs.rs/object_store/latest/object_store/azure/enum.AzureConfigKey.html) for the full upstream reference; general HTTP client options in [General Configuration](#general-configuration) can also be prefixed with `azure_`):

| Key | Description |
|-----|-------------|
| `azure_storage_account_name` / `account_name` | The name of the azure storage account. |
| `azure_storage_account_key` / `azure_storage_access_key` / `azure_storage_master_key` / `account_key` / `access_key` / `master_key` | The serialized service account key. |
| `azure_storage_client_id` / `azure_client_id` / `client_id` | Service principal client id for authorizing requests. |
| `azure_storage_client_secret` / `azure_client_secret` / `client_secret` | Service principal client secret for authorizing requests. |
| `azure_storage_tenant_id` / `azure_storage_authority_id` / `azure_tenant_id` / `azure_authority_id` / `tenant_id` / `authority_id` | Tenant id used in oauth flows. |
| `azure_storage_authority_host` / `azure_authority_host` / `authority_host` | OAuth authority host used for sovereign or private Azure clouds. |
| `azure_storage_sas_key` / `azure_storage_sas_token` / `sas_key` / `sas_token` | Shared access signature. The signature is expected to be percent-encoded, much like they are provided in the azure storage explorer or azure portal. |
| `azure_storage_token` / `bearer_token` / `token` | Bearer token. |
| `azure_credential_type` / `credential_type` | Force a specific authentication method when multiple credentials are present: `auto` (default), `bearer_token`, `access_key`, `client_secret`, `workload_identity`, `sas_token`, `azure_cli`, or `managed_identity`. |
| `azure_storage_use_emulator` / `object_store_use_emulator` / `use_emulator` | Use object store with azurite storage emulator. |
| `azure_storage_endpoint` / `azure_endpoint` / `endpoint` | Override the endpoint used to communicate with blob storage. |
| `azure_use_fabric_endpoint` / `use_fabric_endpoint` | Use the Microsoft Fabric endpoint for native Azure requests. A qualified Fabric URI selects this endpoint automatically. |
| `azure_msi_endpoint` / `azure_identity_endpoint` / `identity_endpoint` / `msi_endpoint` | Endpoint to request a imds managed identity token. |
| `azure_object_id` / `object_id` | Object id for use with managed identity authentication. |
| `azure_msi_resource_id` / `msi_resource_id` | Msi resource id for use with managed identity authentication. |
| `azure_federated_token_file` / `federated_token_file` | File containing token for Azure AD workload identity federation. |
| `azure_use_azure_cli` / `use_azure_cli` | Use azure cli for acquiring access token. |
| `azure_skip_signature` / `skip_signature` | Skip signing requests, useful for anonymous access to public containers. |
| `azure_disable_tagging` / `disable_tagging` | Disables tagging objects. This can be desirable if not supported by the backing store. |
| `azure_storage_encryption_key` / `encryption_key` | Base64-encoded customer-provided encryption key (CPK). |
| `azure_fabric_token_service_url` / `fabric_token_service_url` | Microsoft Fabric token service URL. |
| `azure_fabric_workload_host` / `fabric_workload_host` | Microsoft Fabric workload host. |
| `azure_fabric_session_token` / `fabric_session_token` | Microsoft Fabric session token. |
| `azure_fabric_cluster_identifier` / `fabric_cluster_identifier` | Microsoft Fabric cluster identifier. | 

## AliCloud Object Storage Service Configuration

OSS credentials can be set in the environment variables `OSS_ACCESS_KEY_ID`,
`OSS_ACCESS_KEY_SECRET`, `OSS_REGION`, and `OSS_SECURITY_TOKEN`. Alternatively, they can be
passed as parameters to the `storage_options` parameter:

```python
import lance
ds = lance.dataset(
    "oss://bucket/path",
    storage_options={
        "oss_region": "oss-region",
        "oss_endpoint": "oss-endpoint",
        "oss_access_key_id": "my-access-key",
        "oss_secret_access_key": "my-secret-key",
        "oss_security_token": "my-session-token",
    }
)
```

| Key | Description |
|-----|-------------|
| `oss_endpoint` | OSS endpoint. Required (for example, `https://oss-cn-hangzhou.aliyuncs.com`). |
| `oss_access_key_id` | Access key ID used for OSS authentication. Optional if credentials are provided by environment. |
| `oss_secret_access_key` | Access key secret used for OSS authentication. Optional if credentials are provided by environment. |
| `oss_region` | OSS region (for example, `cn-hangzhou`). Optional. |
| `oss_security_token` | Security token for temporary credentials (STS). Optional. |

## Volcengine TOS Configuration

TOS credentials can be set in the environment variables `TOS_ACCESS_KEY_ID`,
`TOS_SECRET_ACCESS_KEY`, `TOS_ENDPOINT`, `TOS_REGION`, and `TOS_SECURITY_TOKEN`.
Lance also accepts the corresponding `VOLCENGINE_` environment variable prefix.
Alternatively, credentials can be passed as parameters to the `storage_options`
parameter; explicit `storage_options` override environment variables:

```python
import lance
ds = lance.dataset(
    "tos://bucket/path",
    storage_options={
        "tos_endpoint": "https://tos-cn-beijing.volces.com",
        "tos_region": "cn-beijing",
        "tos_access_key_id": "my-access-key",
        "tos_secret_access_key": "my-secret-key",
        "tos_security_token": "my-session-token",
    }
)
```

| Key | Description |
|-----|-------------|
| `tos_endpoint` | TOS endpoint. Required (for example, `https://tos-cn-beijing.volces.com`). |
| `tos_region` | TOS signing region (for example, `cn-beijing`). Optional. |
| `tos_access_key_id` | Access key ID used for TOS authentication. Optional if credentials are provided by environment. |
| `tos_secret_access_key` | Secret access key used for TOS authentication. Optional if credentials are provided by environment. |
| `tos_security_token` | Security token for temporary credentials. Optional. |

## Tencent Cloud COS Configuration

Use `cos://bucket/path` or the Hadoop-compatible `cosn://bucket/path` for Tencent Cloud [COS (Cloud Object Storage)](https://cloud.tencent.com/product/cos). Credentials can be set in environment variables prefixed
with `COS_` or `TENCENTCLOUD_` (for example, `COS_ENDPOINT`, `COS_SECRET_ID`,
`COS_SECRET_KEY`, `TENCENTCLOUD_REGION`, `TENCENTCLOUD_SECURITY_TOKEN`).
Alternatively, credentials can be passed as parameters to the `storage_options`
parameter; explicit `storage_options` override environment variables:

=== "Python"

    ```python
    import lance
    ds = lance.dataset(
        "cos://bucket/path",
        storage_options={
            "cos_endpoint": "https://cos.ap-guangzhou.myqcloud.com",
            "cos_secret_id": "my-secret-id",
            "cos_secret_key": "my-secret-key",
        }
    )
    ```

=== "Rust"

    In this Lance distribution, `tencent` is already part of the **default
    features** of the `lance` crate, so simply depending on `lance` is enough:

    ```toml
    [dependencies]
    lance = "*"
    ```

    You only need to enable the `tencent` feature explicitly in the following
    cases:

    - You opted out of default features, e.g.
      `lance = { version = "*", default-features = false, features = ["tencent", ...] }`.
    - You depend on `lance-io` directly (without `lance`); `tencent` is **not**
      a default feature of `lance-io`:
      `lance-io = { version = "*", features = ["tencent"] }`.

| Key | Description |
|-----|-------------|
| `cos_endpoint` | COS endpoint (for example, `https://cos.ap-guangzhou.myqcloud.com`). Can also be set via `COS_ENDPOINT`. If omitted, a region is required. |
| `cos_region` | COS region (for example, `ap-guangzhou`), used to construct the default endpoint. Can also be set via `COS_REGION` or `TENCENTCLOUD_REGION`. |
| `cos_secret_id` | Secret ID used for COS authentication. Optional if credentials are provided by environment. |
| `cos_secret_key` | Secret key used for COS authentication. Optional if credentials are provided by environment. |
| `cos_security_token` | Session token for temporary COS credentials. Can also be supplied via `TENCENTCLOUD_SECURITY_TOKEN`. |
| `cos_enable_versioning` | Whether to enable object versioning on the bucket. Optional. |

!!! warning

    Tencent COS does not reliably enforce put-if-not-exists on buckets that have
    ever had versioning enabled, even if versioning is now suspended. To prevent
    silent manifest overwrites, Lance requires a custom distributed commit lock
    for COS writes. Pass the same `commit_lock` implementation to every Python
    writer, or provide a custom `CommitHandler` in Rust. Reads do not require a
    commit lock.

Namespace-vended COS storage options can include the region, temporary secret
ID/key and session token. Lance refreshes the object store when the namespace
refreshes these credentials.

## Hugging Face Configuration

Use `hf://datasets/<owner>/<repo>/<path>` to read a Lance dataset hosted on
Hugging Face. Append `@<revision>` to the repository to pin a commit, branch,
or tag: `hf://datasets/<owner>/<repo>@<revision>/<path>`. An `@` later in the
path is part of the path, not part of the revision. A revision in the URL
cannot contain `/`, `@`, or percent escapes; pass such a revision through
`hf_revision` or `revision` instead. If either option is also supplied, it must
name the same revision; a conflicting value is rejected. Pass these options
through `storage_options`:

| Key | Description |
| --- | --- |
| `hf_token` | Hugging Face access token. Falls back to `HF_TOKEN` or `HUGGINGFACE_TOKEN` when omitted. |
| `hf_revision` | Repository revision, such as a commit ID, branch, or tag. Defaults to `main`. |
| `hf_download_mode` | `http` (default) or `xet`. |
| `hf_enable_resolve_cache` | `"true"` reuses resolved HTTP download URLs and XET file metadata across readers. Defaults to `"false"`. |

These options also accept names without the `hf_` prefix. The prefixed name
takes precedence when both are supplied. `hf_enable_resolve_cache` accepts only
the strings `"true"` and `"false"`.

Enable the resolve cache only when existing files will not change. Updates,
including changes behind a moving branch or tag, may remain invisible while
cached results are reused. HTTP download URLs refresh near expiry, and issued
URLs may remain usable until expiry after Hub permissions change. The cache
reduces Hub resolution requests; it does not cache file contents.

```python
import lance

ds = lance.dataset(
    "hf://datasets/owner/repo/data.lance",
    storage_options={"hf_enable_resolve_cache": "true"},
)
```

## GooseFS Configuration

[GooseFS](https://cloud.tencent.com/product/goosefs) is a distributed caching
filesystem. Lance accesses GooseFS through its Master gRPC service. The URL
format is either:

- `goosefs://host:port/path`, where `host:port` is the GooseFS Master address
  (default port: `9200`, may be omitted, e.g. `goosefs://10.0.0.1/path`)
- `goosefs:///path`, with an empty authority, when the master address comes
  from `goosefs_master_addr`, `GOOSEFS_MASTER_ADDR`, or
  `goosefs-site.properties`

`/path` is the filesystem path within GooseFS.

Manifest commits on `goosefs://` use `ConditionalPutCommitHandler`
(`PutMode::Create` / if-not-exists), backed by GooseFS master's atomic
no-replace rename so concurrent writers cannot clobber each other's
versioned manifests.

!!! warning "Mixed-version writers are NOT safe"

    The `if-not-exists` guarantee only holds when **every** writer for a
    dataset routes through this new handler. A writer running an older
    Lance release still selects `UnsafeCommitHandler` for `goosefs://`
    and writes the version path unconditionally, which can overwrite a
    manifest that an upgraded writer has already won. Safe concurrent
    commits therefore require:

    - all writers for the dataset run a Lance release that includes this
      routing change, **or**
    - writers share an external coordination boundary (e.g. a single-writer
      queue, table-level lock, or a gateway that serializes commits) that
      prevents the old code path from racing the new one.

    When upgrading in place, quiesce all writers (drain jobs, scale
    clients to zero, or route traffic through a writer coordinator) before
    rolling out the new Lance version, then bring writers back on the new
    version together.

!!! note "About the dataset path"

    `/path` is just an arbitrary directory inside GooseFS — Lance does **not**
    require the path to end with a `.lance` suffix. Any valid GooseFS directory
    works, for example:

    - `goosefs://10.0.0.1:9200/data/my-dataset`
    - `goosefs://10.0.0.1:9200/data/my-dataset.lance`
    - `goosefs://10.0.0.1:9200/lance-test/lance-io`

    The `.lance` suffix used in the examples below is only a naming convention
    that makes it easy to recognize a Lance dataset directory at a glance; it
    has no special meaning to Lance itself. The only requirement is that the
    same path is used consistently for reads and writes of a given dataset.

=== "Python"

    ```python
    import lance

    ds = lance.dataset(
        "goosefs://10.0.0.1:9200/data/my-dataset.lance",
        storage_options={
            "goosefs_auth_type": "simple",
            "goosefs_auth_username": "lance",
        },
    )
    ```

=== "Rust"

    In this Lance distribution, `goosefs` is already part of the **default
    features** of the `lance` crate, so simply depending on `lance` is enough:

    ```toml
    [dependencies]
    lance = "*"
    ```

    You only need to enable the `goosefs` feature explicitly in the following
    cases:

    - You opted out of default features, e.g.
      `lance = { version = "*", default-features = false, features = ["goosefs", ...] }`.
    - You depend on `lance-io` directly (without `lance`); `goosefs` is **not**
      a default feature of `lance-io`:
      `lance-io = { version = "*", features = ["goosefs"] }`.

    Open the underlying `lance_io::storage::Storage` directly (mirrors
    the integration test in `rust/lance-io/tests/goosefs_integration.rs`):

    ```rust
    use lance_io::storage::Storage;

    let uri = "goosefs://10.0.0.1:9200/lance-test/lance-io";
    let (store, path) = Storage::from_uri(uri).await?;

    store.put(&path, b"hello").await?;
    let bytes = store.read_one_all(&path).await?;
    ```

    Open a Lance dataset with custom storage options:

    ```rust
    use std::collections::HashMap;
    use lance::dataset::builder::DatasetBuilder;

    let mut storage_options = HashMap::new();
    storage_options.insert("goosefs_master_addr".to_string(), "10.0.0.1:9200".to_string());
    storage_options.insert("goosefs_auth_type".to_string(), "simple".to_string());
    storage_options.insert("goosefs_auth_username".to_string(), "lance".to_string());

    let dataset = DatasetBuilder::from_uri("goosefs://10.0.0.1:9200/data/my-dataset.lance")
        .with_storage_options(storage_options)
        .load()
        .await?;
    ```

=== "Java"

    Pass the GooseFS configuration through `ReadOptions.setStorageOptions`
    when opening the dataset:

    ```java
    import org.lance.Dataset;
    import org.lance.ReadOptions;

    import java.util.HashMap;
    import java.util.Map;

    Map<String, String> storageOptions = new HashMap<>();
    storageOptions.put("goosefs_master_addr", "10.0.0.1:9200");
    storageOptions.put("goosefs_auth_type", "simple");
    storageOptions.put("goosefs_auth_username", "lance");

    ReadOptions options = new ReadOptions.Builder()
        .setStorageOptions(storageOptions)
        .build();

    try (Dataset dataset = Dataset.open()
            .uri("goosefs://10.0.0.1:9200/data/my-dataset.lance")
            .readOptions(options)
            .build()) {
        // ... use the dataset
    }
    ```

    For writes, the same `storageOptions(...)` setter is available on
    `WriteDatasetBuilder` and `WriteFragmentBuilder`.

The Master address is resolved at OpenDAL build time (highest priority first):

1. The `GOOSEFS_MASTER_ADDR` environment variable.
2. `goosefs.master.rpc.addresses` or `goosefs.master.hostname` in
   `goosefs-site.properties` (discovered via `$GOOSEFS_CONFIG_FILE`,
   `$GOOSEFS_CONF_DIR`, `$GOOSEFS_HOME/conf`, `~/.goosefs`, and
   `/etc/goosefs`). This is the same file the GooseFS SDK already loads;
   a Hadoop-style `goosefs:///path` URL relies on it.
3. The `goosefs_master_addr` storage option (supports HA:
   `"addr1:port,addr2:port"`).
4. The host and port from the URL authority.

Lance forwards `goosefs_master_addr` and the URL authority as OpenDAL's
`master_addr`. It does **not** require a host in the URL, so
`goosefs:///path` can rely on `goosefs-site.properties`. OpenDAL fails the
store build only when none of the sources above supply an address.

A site file that declares masters outranks the URL authority because the file
can carry a full HA master list, which a single URI host cannot express.

`storage_options` keys **must be lowercase**. Uppercase or mixed-case spellings
such as `GOOSEFS_MASTER_ADDR` are rejected with an explicit error — they are
not ignored, and they are not treated as the matching environment variable.
Environment variables keep the `GOOSEFS_*` form.

| storage_options key | env var | Description |
|---------------------|---------|-------------|
| `goosefs_master_addr` | `GOOSEFS_MASTER_ADDR` | GooseFS Master address. Supports a single address (`host:port`) or comma-separated HA addresses (`addr1:port,addr2:port`). Optional if the address is provided in the URL, `GOOSEFS_MASTER_ADDR`, or `goosefs-site.properties`. |
| `goosefs_write_type` | `GOOSEFS_WRITE_TYPE` | Write type, e.g. `MUST_CACHE`, `CACHE_THROUGH`, `THROUGH`, `ASYNC_THROUGH`. Optional. |
| `goosefs_block_size` | `GOOSEFS_BLOCK_SIZE` | GooseFS block size (this is the GooseFS-side block size, not Lance's I/O block size). Accepts a raw byte count or GooseFS suffixes such as `64MB` (binary units: `1KB = 1024`). Optional. |
| `goosefs_chunk_size` | `GOOSEFS_CHUNK_SIZE` | Chunk size used when reading or writing files. Accepts a raw byte count or GooseFS suffixes such as `4MB` (binary units: `1KB = 1024`). Optional. |
| `goosefs_auth_type` | `GOOSEFS_AUTH_TYPE` | Authentication type. Either `nosasl` or `simple` (case-insensitive; the value is passed through to OpenDAL). Optional. |
| `goosefs_auth_username` | `GOOSEFS_AUTH_USERNAME` | Username used in `simple` authentication mode. Optional. |

!!! note "Running the GooseFS integration tests"

    The Rust integration tests for GooseFS live at
    `rust/lance-io/tests/goosefs_integration.rs` and are gated behind feature
    flags. They require a reachable GooseFS cluster (configured via the
    `GOOSEFS_MASTER_ADDR` and `GOOSEFS_AUTH_TYPE` environment variables) and
    can be run with:

    ```bash
    cargo test -p lance-io --features "goosefs goosefs-test" \
        --test goosefs_integration -- --ignored --nocapture --test-threads=1
    ```

### Apache Ozone Configuration

[Apache Ozone](https://ozone.apache.org/) is a Scalable, reliable, distributed storage system 
optimized for data analytics and object store workloads.  Its S3 Gateway service exposes the standard S3
REST API, so Lance uses it through the existing S3 code path with no additional
Rust features required.

#### Prerequisites

1. A secure Ozone cluster(>= 2.2.0 version) with the S3 Gateway service running (default HTTP port `9878`, HTTPS port `9879`).
2. An Ozone bucket created for Lance datasets, for example:

    ```bash
    # both OBS (flat) and FSO (file-system-optimized) bucket layouts are supported
    ozone sh bucket create /s3v/lance
    ```

3. Credential based on your kerberos keytab via:

    ```bash
    kinit -kt /etc/security/keytabs/<user>.keytab <user>@YOUR.REALM
    ozone s3 getsecret
    # → awsAccessKey=<user>@YOUR.REALM
    #   awsSecret=<long‑hex‑string>
    ```

   The command prints an `awsAccessKey` / `awsSecret` pair
   that maps to the Ozone user's S3 access credentials.

#### Connection

Point `endpoint` at the S3 Gateway address. By default, Ozone's S3 Gateway
only handles path-style requests (`http://host:port/bucket/key`), so set
`virtual_hosted_style_request` to `false`. Virtual-hosted style
(`http://bucket.host:port/key`) is also supported when the gateway is
configured with `ozone.s3g.domain.name`; in that case you can omit this
option or set it to `true`.

```python
import lance

ds = lance.dataset(
    "s3://lance/path/to/dataset.lance",
    storage_options={
        "endpoint": "http://ozone-s3g-host:9878",
        "region": "us-east-1",               # any non-empty string
        "access_key_id": "<ozone-access-key>",
        "secret_access_key": "<ozone-secret-key>",
        "virtual_hosted_style_request": "false",
        "allow_http": "true",                # omit when TLS is enabled
    },
)
```

When writing a new dataset:

```python
import lance
import pyarrow as pa

table = pa.table({"id": [1, 2, 3], "value": [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]})
ds = lance.write_dataset(
    table,
    "s3://lance/path/to/dataset.lance",
    storage_options={
        "endpoint": "http://ozone-s3g-host:9878",
        "region": "us-east-1",
        "access_key_id": "<ozone-access-key>",
        "secret_access_key": "<ozone-secret-key>",
        "virtual_hosted_style_request": "false",
        "allow_http": "true",
    },
)
```

| Key | Description |
|-----|-------------|
| `endpoint` | Ozone S3 Gateway address (for example, `http://ozone-s3g-host:9878`). Required. |
| `region` | Any non-empty string (for example, `us-east-1`). Required for S3-compatible stores. |
| `access_key_id` | Ozone S3 access key obtained via `ozone s3 getsecret`. Required. |
| `secret_access_key` | Ozone S3 secret key obtained via `ozone s3 getsecret`. Required. |
| `virtual_hosted_style_request` | Set to `false` for path-style requests (the default Ozone mode). Set to `true` when the gateway is configured with `ozone.s3g.domain.name`. Default, `false`. |
| `allow_http` | Set to `true` for non-TLS connections. Omit when TLS is enabled. Default, `false`. |

## Other Object Stores (OpenDAL)

Lance's built-in S3, GCS, and Azure providers accept `use_opendal="true"` in
`storage_options` to select the OpenDAL implementation. See the S3 and Azure
notes above for provider-specific caveats.

## Rust storage API

Use [`lance_io::storage`](https://github.com/lance-format/lance/blob/main/rust/lance-io/src/storage.rs)
to open a `Storage` handle or register a custom `StorageProvider`. To use an
Apache Arrow `object_store::ObjectStore` implementation, including one supplied
by [`object_store_opendal`](https://docs.rs/object_store_opendal/latest/object_store_opendal/),
adapt it with `backend::object_store::from_object_store` in your provider.
See the [Rust storage migration guide](migration.md#unreleased-rust-storage-api)
for renamed APIs and credential refresh.
