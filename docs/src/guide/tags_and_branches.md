# Manage Tags and Branches

Lance provides Git-like tag and branch capabilities across the Python (`dataset.tags` / `dataset.branches`), Rust (`dataset.tags()` / `dataset.branches()`), and Java (`dataset.tags()` / `dataset.branches()`) SDKs.

## Tags
Tags label specific versions within a branch's history.

`Tags` are particularly useful for tracking the evolution of datasets,
especially in machine learning workflows where datasets are frequently updated.
For example, you can `create`, `update`,
and `delete` or `list` tags.

The `reference` parameter (used in `create`, `update`, and `checkout_version`) accepts:

- An **integer**: version number in the **current branch** (e.g., `1`)
- A **string**: tag name (e.g., `"stable"`)
- A **tuple** `(branch_name, version)`: a specific version in a named branch
  - `(None, 2)` means version 2 on the default branch
  - `("main", 2)` means version 2 on the default branch (explicit)
  - `("experiment", 3)` means version 3 on the experiment branch
  - `("branch-name", None)` means the latest version on that branch

In reference contexts, `"main"` is an alias for the default branch and is equivalent to `None`.

!!! note

    Creating or deleting tags does not generate new dataset versions.
    Tags exist as auxiliary metadata stored in a separate directory.

A tag retarget or metadata replacement can report a conflict when another writer changes the same tag. Read the tag again before retrying.

An S3 dataset written with both the native and OpenDAL adapters can contain two
records for the same Unicode tag. `tags.list()` gives the usual name to the
current adapter's record and an escaped key to the other record. Pass that key
to `tags.get()` or `checkout_version()` on the same dataset and adapter to read
the selected record. For typical S3 prefixes,
a native reader can use `ds.checkout_version("%C3%A9")` to read an OpenDAL tag
named `é`. An OpenDAL reader can use `"%25C3%25A9"` for the native spelling.
If only one record exists, the list displays its logical name. A missing-name
error on S3 includes the possible read selectors. Use the writer's adapter and
the original tag name to update or delete that record.

If an S3 update returns a storage error during publication, the outcome may be unknown. Another writer may already have changed the tag. Read the current tag and retry only if the intended change still makes sense for that state.

The native and OpenDAL S3 clients send `If-Match` by default, including on multipart completion. S3-compatible endpoints must enforce this condition. The in-memory store also checks the tag's ETag.

For local files, Lance writers lock the tag before replacing or deleting it on APFS and HFS on Apple platforms and on ext2/3/4, XFS, Btrfs, F2FS, OverlayFS and tmpfs on Linux and Android.

Coordinate writers externally on other filesystems, on GCS or Azure, and whenever a client overwrites tags unconditionally. If one writer accesses an exported directory locally and another through NFS or SMB, both must use the same external coordination.

On Linux, a restricted process may be unable to identify the filesystem of an opened tag. If Lance reports this, make the dataset mount visible in `/proc/self/mountinfo`, or coordinate every writer externally and set `local_tag_external_coordination` to `"true"` on local clients. This option bypasses Lance's tag locks.

=== "Python"

    ```python
    import lance

    ds = lance.dataset("./tags.lance")
    ds.tags.create("v1-prod", (None, 1))
    print(ds.tags.list())
    # {'v1-prod': {'version': 1, 'created_at': ..., 'updated_at': ..., 'manifest_size': ...}}

    ds.tags.update("v1-prod", (None, 2))
    print(ds.tags.list_ordered())
    # [('v1-prod', {'version': 2, 'created_at': ..., 'updated_at': ..., 'manifest_size': ...})]

    ds.tags.delete("v1-prod")
    ```

=== "Rust"

    ```rust
    use lance::Dataset;

    let ds = Dataset::open("./tags.lance").await?;
    ds.tags().create("v1-prod", (None, Some(1))).await?;
    let tags = ds.tags().list().await?;

    ds.tags().update("v1-prod", (None, Some(2))).await?;
    ds.tags().delete("v1-prod").await?;
    ```

=== "Java"

    ```java
    import org.lance.Dataset;
    import org.lance.Ref;
    import org.lance.Tag;
    import java.util.List;

    try (Dataset ds = Dataset.open("./tags.lance", allocator)) {
      ds.tags().create("v1-prod", Ref.ofMain(1L));
      List<Tag> tags = ds.tags().list();

      ds.tags().update("v1-prod", Ref.ofMain(2L));
      ds.tags().delete("v1-prod");
    }
    ```

!!! note

    Tagged versions are exempted from the `LanceDataset.cleanup_old_versions()`
    process.

    To remove a version that has been tagged, you must first `LanceDataset.tags.delete()`
    the associated tag. 

### Publish a validated snapshot

`update` retains the old metadata. A later `replace_metadata` by name could
apply the validation result to a different release. Use `publish` to replace the
target and all metadata together if the observed tag is still current.

```python
release = ds.tags.observe("prod")
try:
    target = ds.checkout_version(("candidate", 2))
    if validate(target):
        release.publish(target, metadata={"qa": "passed", "run": "r17"})
finally:
    release.close()
```

Keep the checkout unchanged throughout validation and publication. An empty
map clears all metadata. Lance rereads the committed manifest and checks the
branch generation before writing the tag. After a conflict, observe the tag
again and reconsider the release. If the response is lost, first read the tag
to see whether publication succeeded.

This requires a native write-once manifest with a transaction and timestamp.
The same storage limits as `observe` apply. Use native memory, supported local
Unix filesystems with Lance coordination, or native GCS or Azure with the
default HTTP transport. Cloud writes must fit a single PUT. Coordinate cleanup
and table deletion separately while validating and publishing a version.

## Branches

Branches manage parallel lines of dataset evolution. You can create a branch from an existing version or tag, read and write to it independently, and checkout different branches. You can `create`, `delete`, `list`, and `checkout` branches.

The `reference` parameter works the same as for Tags (see above).

!!! note

    Creating or deleting branches does not generate new dataset versions.
    New versions are created by writes (append/overwrite/index operations).

    Each branch maintains its own linear version history, so version numbers may overlap across branches. Use `(branch_name, version_number)` tuples as global identifiers for operations like `checkout_version` and `tags.create`.

    `"main"` is reserved for the default branch. Use `"main"` or `None` when referring to the default branch in reference tuples or checkout APIs, but choose a different name when creating, deleting, or updating branches.

### Opening a managed branch from Rust

A namespace that manages table versions must keep branch references under
`_refs/branches/` at the table root to support direct reads from the Rust SDK.
`DatasetBuilder::from_namespace(...)` uses the catalog to locate the
manifest. For a non-main branch, the SDK also reads the branch reference to
distinguish a branch from one later created under the same name.

For example, if `_refs/branches/dev.json` is missing, loading a dataset with
`with_branch("dev", Some(2))` fails with `RefNotFound` even if the catalog
returns a readable manifest for version 2. Opening the latest version with
`with_branch("dev", None)` requires the same reference. Delegated
`QueryTable` requests are outside the scope of this requirement.

### Create and checkout branches

=== "Python"

    ```python
    import lance
    import pyarrow as pa

    # Open dataset
    ds = lance.dataset("/tmp/test.lance")

    # Create branch from the currently checked-out version
    experiment_branch = ds.create_branch("experiment")
    experimental_data = pa.Table.from_pydict({"a": [11], "b": [12]})
    lance.write_dataset(experimental_data, experiment_branch, mode="append")

    # Create tag on the latest version of the experimental branch
    ds.tags.create("experiment-rc", ("experiment", None))

    # Checkout by tag name or (branch, version) tuple
    experiment_rc = ds.checkout_version("experiment-rc")
    experiment_latest = ds.checkout_version(("experiment", None))
    main_latest = ds.checkout_version(("main", None))

    # Create a new branch from a tag
    new_experiment = ds.create_branch("new-experiment", "experiment-rc")
    ```

=== "Rust"

    ```rust
    use lance::Dataset;

    let mut ds = Dataset::open("/tmp/test.lance").await?;
    let current_version = ds.version().version;

    // Create branch from the current default-branch version and append data
    let mut experiment = ds
        .create_branch("experiment", (None, Some(current_version)), None)
        .await?;
    experiment.append(experimental_reader, None).await?;

    // Tag the latest version of the experimental branch
    ds.tags().create("experiment-rc", ("experiment", None)).await?;

    // Checkout by tag name or (branch, version) tuple
    let experiment_rc = ds.checkout_version("experiment-rc").await?;
    let experiment_latest = ds.checkout_version(("experiment", None)).await?;
    let main_latest = ds.checkout_version(("main", None)).await?;

    // Create a new branch from a tag
    let new_experiment = ds
        .create_branch("new-experiment", "experiment-rc", None)
        .await?;
    ```

=== "Java"

    ```java
    import org.lance.Dataset;
    import org.lance.Ref;

    try (Dataset ds = Dataset.open("/tmp/test.lance", allocator);
        Dataset experiment = ds.createBranch("experiment", Ref.ofMain(ds.version()))) {
      ds.tags().create("experiment-rc", Ref.ofBranch("experiment"));

      try (Dataset experimentRc = ds.checkout(Ref.ofTag("experiment-rc"));
          Dataset experimentLatest = ds.checkout(Ref.ofBranch("experiment"));
          Dataset mainLatest = ds.checkout(Ref.ofMain());
          Dataset newExperiment =
              ds.createBranch("new-experiment", Ref.ofTag("experiment-rc"))) {
        // read or write checked-out branches
      }
    }
    ```

### Publish reviewed appends to main

Use a fixed checkout of a direct child branch. The example selects versions 3
and 4, including every ordinary append after version 2 through version 4.
Later branch commits stay on the branch. Main keeps its own concurrent
appends and publishes the selected rows in one new version with fresh
fragment and row identities.

=== "Python"

    ```python
    reviewed = main.checkout_version(("checked", 4))
    published = main.merge_appends(reviewed, after=2, request_id="release-17")
    ```

=== "Rust"

    ```rust
    let reviewed = main.checkout_version(("checked", 4)).await?;
    let published = main.merge_appends(&reviewed, 2, "release-17").await?;
    ```

=== "Java"

    ```java
    try (Dataset reviewed = main.checkout(Ref.ofBranch("checked", 4));
         Dataset published = main.mergeAppends(reviewed, 2, "release-17")) {
      long version = published.version();
    }
    ```

Keep both histories from the fork, the branch and its files until retries
finish. Coordinate cleanup and table replacement separately. A snapshot
check can detect a replaced main during copying, but cannot prevent a table
replacement between the final check and the commit.

If the response is lost, retry with the same checkout, range and request ID.
A replay returns the current main snapshot. Request IDs are shared by
branches forked at the same main version. Within that scope, reusing an ID
for different input fails.
Overlapping an earlier publication from the same branch also fails.

Both histories since the fork must contain only ordinary appends. Deletes,
updates and rewrites require different conflict handling. Publication requires
native write-once manifests, matching schemas and row ID policies, and
self-contained V2 data files without blob, clustering or external lineage
dependencies. Lance can reuse files already owned by main. It copies
branch-owned files into main so a later branch deletion cannot remove them.

### List branches

=== "Python"

    ```python
    print(ds.branches.list())
    # {'experiment': {...}, 'new-experiment': {...}}
    ```

=== "Rust"

    ```rust
    let branches = ds.branches().list().await?;
    ```

=== "Java"

    ```java
    import org.lance.Branch;
    import java.util.List;

    List<Branch> branches = ds.branches().list();
    ```

### Replace branch metadata

Use `ds.branches.replace_metadata(branch, metadata)` in Python or
`ds.branches().replaceMetadata(branch, metadata)` in Java to replace the branch's
metadata map.

With the native GCS or Azure backend and the default HTTP transport, Lance uses
a conditional single PUT to replace the branch reference. The entire serialized
reference, including its metadata, must fit within 5 MiB by default. Set
`LANCE_INITIAL_UPLOAD_SIZE` in bytes before starting the process to configure the
threshold.

If the reference exceeds the threshold, Python raises `NotImplementedError` and
Java throws `UnsupportedOperationException`. The message includes the threshold
in bytes. Retry with smaller metadata, or store large values separately and keep
references to them in the metadata map.

### Delete a branch

=== "Python"

    ```python
    # A branch cannot be deleted while other branches or tags reference it.
    # "new-experiment" was created from "experiment" and the "experiment-rc" tag
    # points into it, so remove those first.
    ds.branches.delete("new-experiment")
    ds.tags.delete("experiment-rc")
    ds.branches.delete("experiment")
    print(ds.branches.list())
    # {}
    ```

=== "Rust"

    ```rust
    ds.branches().delete("new-experiment", false).await?;
    ds.tags().delete("experiment-rc").await?;
    ds.branches().delete("experiment", false).await?;
    ```

=== "Java"

    ```java
    ds.branches().delete("new-experiment");
    ds.tags().delete("experiment-rc");
    ds.branches().delete("experiment");
    ```

If a local branch deletion reports a path conflict and the branch is still listed, resolve the conflicting path and retry the delete. If cleanup failed after Lance removed the branch reference, ordinary deletion reports that the branch does not exist. To finish cleanup from Rust, resolve the conflict, coordinate with other writers to keep the name unused, verify that the branch is still absent, then call `Dataset::force_delete_branch`.

When a tag write and branch deletion overlap, one or both operations can report a
conflict. Read the branch and tags again before retrying. This also applies to
forced deletion, reserving a child from the source branch, completing a
reservation, and creating branches under a shared top-level directory during
recursive cleanup. A conflict during cleanup can occur after the branch
reference was removed. After resolving the conflict, check whether the branch
still exists before retrying cleanup.

Writers coordinate through temporary objects under `_refs/intents/`. They need
permission to write, list and delete these objects. This requires strongly
consistent reads and listings and clients that all follow the protocol. Coordinate
writers externally when using older clients, storage with delayed visibility,
or different names for the same physical branch.

An interrupted request or a failed cleanup can leave an operation record behind.
The conflict reports its path. Records do not expire because a delayed request
could still complete. Before removing a record manually, stop writers, confirm
that no requests can still take effect, and check the branch reference, tags and
version files to determine what completed. Remove only the confirmed abandoned
record. If you cannot establish the outcome, keep the record and investigate.

!!! note

    When cleaning a parent branch, Lance retains files needed by descendant
    branches in the same dataset root. This protection does not discover shallow
    clones at separate dataset URIs.

    Delete unused branches to allow their referenced files to be cleaned up by `cleanup_old_versions()`.

## Shallow clones and cleanup

!!! warning

    A shallow clone shares its source's data files. The source does not track
    external clones, so running `cleanup_old_versions()` on the source can delete
    files the clone still needs. The clone's next read of those files then fails
    with a not-found error. The same limitation applies to automatic cleanup.

Prefer a [branch](#branches) when both lines of work can share a dataset root.
For a shallow clone at a separate URI, create a tag on the source **before**
cloning and retain that tag for as long as the clone needs the shared files:

```python
import lance

source = lance.dataset("./source.lance")
source.tags.create("clone-snapshot", (None, source.version))
clone = source.shallow_clone("./clone.lance", "clone-snapshot")

# Keep tagged snapshots while cleaning other old versions on the source.
source.cleanup_old_versions(error_if_tagged_old_versions=False)
```

Coordinate tag creation and cloning with source cleanup: a tag cannot recover
files that cleanup has already removed or selected for deletion. For a named
source branch, tag its explicit `(branch_name, version)` reference instead.
`error_if_tagged_old_versions=False` skips tagged versions; it does not authorize
deleting them. Its default, `True`, stops cleanup if a tagged version would
otherwise qualify for removal.

Do not move or delete the source tag while the clone still depends on it. A tag
in the clone protects only the clone's own history; it does not protect files
on the source. If the source itself shares files with another dataset, retain
the corresponding tags on every dataset that owns shared files as well.
The source data must remain available: tags do not protect against deleting
the source storage or forcibly deleting a source branch.

After deleting the clone, or replacing it with an independent copy made with
`deep_clone()`, release the tag so source cleanup can reclaim the files:

```python
# Only after no clone needs this snapshot's shared files.
source.tags.delete("clone-snapshot")
```
