// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use chrono::{DateTime, Utc};
use futures::stream::{StreamExt, TryStreamExt};
use itertools::Itertools;
use lance_io::storage::Storage;
use lance_io::storage::{Error as StorageError, Path, PathPart, UpdateVersion};
use lance_table::format::is_detached_version;
use lance_table::io::commit::{CommitHandler, VERSIONS_DIR};
use lance_table::io::deletion::DELETIONS_DIR;
use lance_table::system_index::mem_wal::is_mem_wal_dir_name;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// The directory and location of branch version chains managed by [`Refs`].
pub use crate::branch_location::{BRANCH_DIR, BranchLocation};
use crate::paths::{BLOBS_DIR, DATA_DIR, FRAG_REUSE_DIR, INDICES_DIR, TRANSACTIONS_DIR};
use crate::refs::Ref::{Tag, Version, VersionNumber};
use lance_core::{Error, Result};
use serde::de::DeserializeOwned;
use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet, hash_map::Entry};
use std::fmt;
use std::fmt::Formatter;
use std::io::ErrorKind;
use std::path::PathBuf;
use uuid::Uuid;

mod intent;
mod tag_listing;
mod target;
use intent::{BranchIntent, Operation};

pub const MAIN_BRANCH: &str = "main";

/// Lance Ref
#[derive(Debug, Clone)]
pub enum Ref {
    // Version number points of the current branch
    VersionNumber(u64),
    // This is a global version identifier present as (branch_name, version_number)
    // if branch_name is None, it points to the main branch
    // if version_number is None, it points to the latest version
    Version(Option<String>, Option<u64>),
    // Tag name points to the global version identifier, could be considered as an alias of specific global version
    Tag(String),
}

impl From<u64> for Ref {
    fn from(reference: u64) -> Self {
        VersionNumber(reference)
    }
}

impl From<&str> for Ref {
    fn from(reference: &str) -> Self {
        Tag(reference.to_string())
    }
}

impl From<(&str, u64)> for Ref {
    fn from(reference: (&str, u64)) -> Self {
        Version(standardize_branch(reference.0), Some(reference.1))
    }
}

impl From<(Option<&str>, Option<u64>)> for Ref {
    fn from(reference: (Option<&str>, Option<u64>)) -> Self {
        Version(reference.0.and_then(standardize_branch), reference.1)
    }
}

impl From<(&str, Option<u64>)> for Ref {
    fn from(reference: (&str, Option<u64>)) -> Self {
        Version(standardize_branch(reference.0), reference.1)
    }
}

impl fmt::Display for Ref {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Version(branch, version_number) => {
                let version_str = version_number
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "latest".to_string());
                write!(f, "{}:{}", normalize_branch(branch.as_deref()), version_str)
            }
            VersionNumber(version_number) => write!(f, "{}", version_number),
            Tag(tag_name) => write!(f, "{}", tag_name),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Refs {
    storage: Arc<Storage>,
    commit_handler: Arc<dyn CommitHandler>,
    base_location: BranchLocation,
    pub(crate) opened: Option<Arc<BranchIdentifier>>,
}

impl Refs {
    pub fn new(
        storage: Arc<Storage>,
        commit_handler: Arc<dyn CommitHandler>,
        base_location: BranchLocation,
    ) -> Self {
        Self {
            storage,
            commit_handler,
            base_location,
            opened: None,
        }
    }

    /// Replace storage for this same table without losing its opened branch generation.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use lance_table_runtime::refs::Refs;
    /// # use lance_io::storage::Storage;
    /// # use lance_table::io::commit::CommitHandler;
    /// # fn example(refs: &mut Refs, store: Arc<Storage>, handler: Arc<dyn CommitHandler>) {
    /// refs.rebind(store, handler);
    /// # }
    /// ```
    #[doc(hidden)]
    pub fn rebind(&mut self, store: Arc<Storage>, handler: Arc<dyn CommitHandler>) {
        self.storage = store;
        self.commit_handler = handler;
    }

    pub fn tags(&self) -> Tags<'_> {
        Tags { refs: self }
    }

    pub fn branches(&self) -> Branches<'_> {
        Branches { refs: self }
    }

    pub fn base(&self) -> &Path {
        &self.base_location.path
    }

    pub fn root(&self) -> Result<BranchLocation> {
        self.base_location.find_main()
    }
}

pub(crate) enum Selector<'a> {
    Explicit(Ref),
    Checkout(crate::TableView<'a>),
}

impl<'a> Selector<'a> {
    pub(crate) fn new(view: crate::TableView<'a>, reference: Option<Ref>) -> Self {
        match reference {
            Some(reference) => Self::Explicit(reference),
            None => Self::Checkout(view),
        }
    }
}

impl crate::TableView<'_> {
    /// Publish a tag at the checkout when the caller omits the selector.
    pub async fn create_tag(
        &self,
        tag: &str,
        reference: Option<Ref>,
        metadata: HashMap<String, String>,
    ) -> Result<()> {
        self.tags()
            .create_at(tag, Selector::new(*self, reference), metadata)
            .await
    }

    /// Move a tag to the checkout when the caller omits the selector.
    pub async fn update_tag(&self, tag: &str, reference: Option<Ref>) -> Result<()> {
        self.tags()
            .update_at(tag, Selector::new(*self, reference))
            .await
    }
}

/// Tags operation
#[derive(Debug, Clone)]
pub struct Tags<'a> {
    refs: &'a Refs,
}

/// A single-use observation of one canonical tag in one dataset.
///
/// The snapshot holds no lock while the caller validates a release. On supported
/// local filesystems it retains one file descriptor until consumed or dropped.
pub struct TagSnapshot {
    refs: Refs,
    name: String,
    contents: TagContents,
    update: TagUpdate,
}

impl TagSnapshot {
    /// The tag contents read alongside the storage precondition.
    pub fn contents(&self) -> &TagContents {
        &self.contents
    }

    /// Delete the tag only if it still has the observed generation.
    ///
    /// Only supported native Unix filesystems can delete by generation.
    /// All writers must use Lance's inode coordination. Other stores return
    /// [`Error::NotSupported`] without deleting the tag, even when they
    /// support conditional updates. A changed or missing tag returns
    /// [`Error::RefConflict`]. Inspect the tag again after an I/O error.
    ///
    /// ```
    /// # async fn retire(refs: &lance_table_runtime::refs::Refs) -> lance_core::Result<()> {
    /// let release = refs.tags().observe("release").await?;
    /// if release.contents().version == 1 {
    ///     release.delete().await?;
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub async fn delete(self) -> Result<()> {
        // A conditional PUT token alone cannot guard a DELETE.
        #[cfg(unix)]
        if let TagUpdate::Local(local) = self.update {
            return delete_local_tag(local, &self.name).await;
        }
        Err(Error::not_supported(format!(
            "configured {} store cannot delete tag {} by generation",
            self.refs.storage.scheme(),
            self.name
        )))
    }

    /// Publish the reference if the tag still has its observed generation.
    /// A concurrent mutation, including deletion and recreation, returns [Error::RefConflict].
    /// After an I/O failure the write may already be visible. Read the tag again
    /// before deciding whether a new promotion is appropriate.
    pub async fn update(self, reference: impl Into<Ref>) -> Result<()> {
        self.refs
            .tags()
            .update_from(
                &self.name,
                Selector::Explicit(reference.into()),
                self.contents,
                self.update,
            )
            .await
    }
}

#[derive(Clone, Copy)]
enum TagRead {
    ForMutation,
    ForObservation,
}

pub(crate) enum BranchCreation {
    // The low-level API can attach metadata to an existing version chain.
    MetadataOnly,
    Reserve(HashMap<String, String>),
}

/// Branches operation
#[derive(Debug, Clone)]
pub struct Branches<'a> {
    refs: &'a Refs,
}

enum DeleteMode<'a> {
    Normal,
    Force,
    IfMatches(&'a BranchIdentifier),
}

/// References observed by [`Branches::deletion_blockers`].
#[derive(Debug, PartialEq, Eq)]
pub struct BranchDeletionBlockers {
    /// Descendant names and the version of the target branch each depends on.
    pub branches: Vec<(String, u64)>,
    /// Tag names and the version each pins on the target branch.
    pub tags: Vec<(String, u64)>,
}

impl Tags<'_> {
    fn storage(&self) -> &Storage {
        &self.refs.storage
    }
}

impl Branches<'_> {
    fn storage(&self) -> &Storage {
        &self.refs.storage
    }
}

async fn put_ref_if_absent(
    storage: &Storage,
    path: &Path,
    contents: Vec<u8>,
    conflict_message: String,
) -> Result<()> {
    storage
        .put_if_absent(path, contents.into())
        .await
        .map_err(|error| match error {
            StorageError::AlreadyExists { .. } | StorageError::Precondition { .. } => {
                Error::RefConflict {
                    message: conflict_message,
                }
            }
            error => error.into(),
        })
}

// Use the logical key, keeping each reference attached to its listed object.
// A branch can disappear between LIST and GET, so advance over the selected
// keys even if none of their metadata reads succeed.
fn select_ref_page(
    entries: &mut Vec<(String, Path)>,
    start_after: Option<&str>,
    limit: Option<usize>,
    canonical_path: impl Fn(&str) -> Path,
) -> Option<String> {
    if start_after.is_none() && limit.is_none() {
        return None;
    }
    if let Some(after) = start_after {
        entries.retain(|(name, _)| name.as_str() > after);
    }
    // Flat and nested paths can decode to the same branch. Prefer the
    // adapter's write path even on the last page or with only a cursor.
    entries.sort_unstable_by(|(a, left), (b, right)| {
        a.cmp(b).then_with(|| {
            let canonical = canonical_path(a);
            (left != &canonical, left).cmp(&(right != &canonical, right))
        })
    });
    entries.dedup_by(|a, b| a.0 == b.0);
    let limit = limit?;
    if entries.len() <= limit {
        return None;
    }
    entries.truncate(limit);
    entries.last().map(|(name, _)| name.clone())
}

impl Tags<'_> {
    pub async fn get_version(&self, tag: &str) -> Result<u64> {
        self.get(tag).await.map(|tag| tag.version)
    }

    pub(crate) async fn confirm_checkout(&self, name: &str, target: &TagContents) -> Result<()> {
        // A namespace can prune and republish a version without recreating its branch.
        let current = self.get(name).await?;
        if current.branch != target.branch
            || current.version != target.version
            || current.created_at != target.created_at
            || current.updated_at != target.updated_at
        {
            return Err(Error::RefConflict {
                message: format!("tag {name} changed during checkout"),
            });
        }
        Ok(())
    }

    fn tag_path(&self, tag: &str) -> Result<Path> {
        check_valid_tag(tag)?;
        Ok(tag_path(&self.refs.root()?.path, tag))
    }

    async fn require_existing(&self, tag: &str, path: &Path) -> Result<()> {
        if !self.storage().exists(path).await? {
            return Err(tag_not_found(tag));
        }
        Ok(())
    }

    /// Read one tag record by name or by an escaped selector from [`Self::list`].
    ///
    /// Escaped selectors address a specific spelling through the current storage
    /// adapter. For example, a native S3 reader can open `"%C3%A9"` for a tag
    /// named `"é"` written with OpenDAL. Mutations require the original tag name.
    pub async fn get(&self, tag: &str) -> Result<TagContents> {
        let name = tag_name_from_selector(tag)?;
        let base = self.refs.root()?.path;
        let path = if tag == name {
            tag_path(&base, tag)
        } else {
            // Invert fetch_tags' collision keys: the once-escaped selector
            // denotes the raw filename, the twice-escaped one denotes itself.
            let stem = if PathPart::from(name.as_ref()).as_ref() == tag {
                name.as_ref()
            } else {
                tag
            };
            let filename = format!("{stem}.json");
            let part = PathPart::parse(&filename).map_err(|err| Error::InvalidRef {
                message: format!("Invalid tag selector '{tag}': {err}"),
            })?;
            base_tags_path(&base).join(part)
        };
        let store = self.storage();
        TagContents::from_path(&path, store).await.map_err(|error| {
            if !error.is_not_found() {
                return error;
            }
            if tag == name && !tag.is_ascii() && matches!(store.scheme(), "s3" | "s3+ddb") {
                let raw = PathPart::from(tag);
                let escaped = PathPart::from(raw.as_ref());
                return Error::RefNotFound {
                    message: format!(
                        "tag {tag} does not exist at its usual location. After switching S3 adapters, \
                         historical records can be read with selectors '{}' or '{}'",
                        raw.as_ref(),
                        escaped.as_ref()
                    ),
                };
            }
            tag_not_found(tag)
        })
    }

    pub async fn create(&self, tag: &str, reference: impl Into<Ref>) -> Result<()> {
        self.create_with_metadata(tag, reference, HashMap::new())
            .await
    }

    /// Create a tag with user metadata in the initial conditional write.
    pub async fn create_with_metadata(
        &self,
        tag: &str,
        reference: impl Into<Ref>,
        metadata: HashMap<String, String>,
    ) -> Result<()> {
        self.create_at(tag, Selector::Explicit(reference.into()), metadata)
            .await
    }

    async fn create_at(
        &self,
        tag: &str,
        reference: Selector<'_>,
        metadata: HashMap<String, String>,
    ) -> Result<()> {
        let tag_file = self.tag_path(tag)?;

        let now = Utc::now();
        let (contents, target) = self
            .build_tag_content_by_ref(reference, Some(now), Some(now), metadata)
            .await?;
        self.publish(tag, &contents, Some(target), TagUpdate::Create(tag_file))
            .await
    }

    /// Observe the tag generation on which a subsequent promotion depends.
    ///
    /// Native memory, supported Unix filesystems, and native GCS and Azure
    /// stores using the default HTTP transport can fence intervening writes.
    /// Other backends return [Error::NotSupported].
    /// Local writers must use Lance's inode coordination. Cloud promotions must fit
    /// the configured single PUT threshold (`LANCE_INITIAL_UPLOAD_SIZE`).
    /// Only canonical tag names can be mutated.
    ///
    /// ```
    /// # use lance_table_runtime::refs::Refs;
    /// # async fn promote(refs: &Refs) -> lance_core::Result<()> {
    /// let observed = refs.tags().observe("release").await?;
    /// if observed.contents().version == 1 {
    ///     observed.update(2).await?;
    /// }
    /// # Ok(()) }
    /// ```
    pub async fn observe(&self, tag: &str) -> Result<TagSnapshot> {
        let (contents, update) = self.read_for_update(tag, TagRead::ForObservation).await?;
        Ok(TagSnapshot {
            refs: self.refs.clone(),
            name: tag.to_owned(),
            contents: contents.with_normalized_branch(),
            update,
        })
    }

    async fn read_for_update(&self, tag: &str, mode: TagRead) -> Result<(TagContents, TagUpdate)> {
        let path = self.tag_path(tag)?;
        let store = self.storage();
        #[cfg(unix)]
        if let Some(local) = store
            .open_local_mutation(&path)
            .await
            .map_err(std::io::Error::from)
            .map_err(|e| match (mode, e.kind()) {
                (TagRead::ForObservation, ErrorKind::Unsupported) => {
                    Error::not_supported(format!("cannot observe tag {tag}: {e}"))
                }
                _ => tag_io_error(e, tag),
            })?
        {
            let current = parse_ref_json(&path, &local.read_all().await?)?;
            return Ok((current, TagUpdate::Local(local)));
        }
        let snapshot = match mode {
            TagRead::ForMutation => store.read_for_update(&path).await,
            TagRead::ForObservation => store.read_for_generation_update(&path).await,
        }
        .map_err(|error| match error {
            StorageError::NotFound { .. } => tag_not_found(tag),
            StorageError::Precondition { .. } => tag_conflict(tag),
            error => error.into(),
        })?;
        if let Some((bytes, version)) = snapshot {
            let current = parse_ref_json(&path, &bytes)?;
            return Ok((current, TagUpdate::Conditional { path, version }));
        }
        if let TagRead::ForObservation = mode {
            return Err(Error::not_supported(format!(
                "configured {} store cannot conditionally promote tag {tag} by generation",
                store.scheme()
            )));
        }
        self.require_existing(tag, &path).await?;
        let current = TagContents::from_path(&path, store).await?;
        Ok((current, TagUpdate::Overwrite(path)))
    }

    pub async fn delete(&self, tag: &str) -> Result<()> {
        let path = self.tag_path(tag)?;
        let store = self.storage();
        #[cfg(unix)]
        if let Some(local) = store
            .open_local_mutation(&path)
            .await
            .map_err(|e| tag_io_error(e.into(), tag))?
        {
            return delete_local_tag(local, tag).await;
        }
        self.require_existing(tag, &path).await?;
        store.delete(&path).await.map_err(Into::into)
    }

    pub async fn update(&self, tag: &str, reference: impl Into<Ref>) -> Result<()> {
        self.update_at(tag, Selector::Explicit(reference.into()))
            .await
    }

    async fn update_at(&self, tag: &str, reference: Selector<'_>) -> Result<()> {
        let (current, update) = self.read_for_update(tag, TagRead::ForMutation).await?;
        self.update_from(tag, reference, current, update).await
    }

    async fn update_from(
        &self,
        tag: &str,
        reference: Selector<'_>,
        current: TagContents,
        update: TagUpdate,
    ) -> Result<()> {
        // A version on the opened branch can lose that branch after we read
        // the tag. A missing source tag or an unrelated branch is still a lookup error.
        let on_current_branch = match &reference {
            Selector::Checkout(_) | Selector::Explicit(VersionNumber(_)) => true,
            Selector::Explicit(Version(branch, _)) => *branch == self.refs.base_location.branch,
            Selector::Explicit(Tag(_)) => false,
        };
        let (contents, target) = self
            .build_tag_content_by_ref(
                reference,
                current.created_at,
                Some(Utc::now()),
                current.metadata,
            )
            .await
            .map_err(|error| match error {
                Error::RefNotFound { message } if on_current_branch => {
                    Error::RefConflict { message }
                }
                other => other,
            })?;
        self.publish(tag, &contents, Some(target), update).await
    }

    pub async fn replace_metadata(
        &self,
        tag: &str,
        metadata: HashMap<String, String>,
    ) -> Result<()> {
        let (mut current, update) = self.read_for_update(tag, TagRead::ForMutation).await?;
        current.metadata = metadata;
        self.publish(tag, &current, None, update).await
    }

    async fn publish(
        &self,
        tag: &str,
        contents: &TagContents,
        target: Option<BranchIdentifier>,
        update: TagUpdate,
    ) -> Result<()> {
        let Some(branch) = contents.branch.as_deref().and_then(standardize_branch) else {
            return update.write(self.storage(), tag, contents).await;
        };
        check_valid_branch(&branch)?;
        let mut intent = BranchIntent::acquire(self.refs, &branch, Operation::Publish).await?;
        let result = async {
            let current = self
                .refs
                .branches()
                .get(&branch)
                .await
                .map_err(|error| match error {
                    Error::RefNotFound { .. } => branch_conflict(&branch),
                    other => other,
                })?;
            if let Some(target) = target {
                // Manifest resolution may have raced a drop and recreation.
                if current.identifier != target {
                    return Err(Error::RefConflict {
                        message: format!("branch {branch} changed while resolving tag {tag}"),
                    });
                }
            } else if matches!(update, TagUpdate::Overwrite(_)) {
                // A metadata-only overwrite must not restore an obsolete target.
                let live = self.get(tag).await?;
                if live.branch != contents.branch || live.version != contents.version {
                    return Err(tag_conflict(tag));
                }
            }
            intent
                .write(update.write(self.storage(), tag, contents))
                .await
        }
        .await;
        intent.finish(result).await
    }

    async fn build_tag_content_by_ref(
        &self,
        reference: Selector<'_>,
        created_at: Option<DateTime<Utc>>,
        updated_at: Option<DateTime<Utc>>,
        metadata: HashMap<String, String>,
    ) -> Result<(TagContents, BranchIdentifier)> {
        let target = self.refs.target(reference).await?;
        let snapshot = self.refs.resolve_target(target).await?;
        let contents = TagContents {
            branch: snapshot.branch,
            version: snapshot.version,
            created_at,
            updated_at,
            manifest_size: snapshot.manifest_size,
            metadata,
        };
        Ok((contents, snapshot.identifier))
    }
}

enum TagUpdate {
    Create(Path),
    #[cfg(unix)]
    Local(lance_io::storage::LocalFileMutation),
    Conditional {
        path: Path,
        version: UpdateVersion,
    },
    Overwrite(Path),
}

impl TagUpdate {
    async fn write(self, store: &Storage, tag: &str, contents: &TagContents) -> Result<()> {
        let bytes = serde_json::to_vec_pretty(contents)?;
        match self {
            Self::Create(path) => {
                put_ref_if_absent(store, &path, bytes, format!("tag {tag} already exists")).await
            }
            #[cfg(unix)]
            Self::Local(local) => {
                local
                    .publish(Some(bytes))
                    .await
                    .map_err(|error| match error.kind() {
                        ErrorKind::WouldBlock => tag_conflict(tag),
                        _ => error.into(),
                    })
            }
            Self::Conditional { path, version } => store
                .replace_if_current(&path, bytes.into(), version)
                .await
                .map(|_| ())
                .map_err(|error| match error {
                    StorageError::Precondition { .. } | StorageError::NotFound { .. } => {
                        tag_conflict(tag)
                    }
                    error => error.into(),
                }),
            Self::Overwrite(path) => store
                .put(&path, &bytes)
                .await
                .map(|_| ())
                .map_err(Into::into),
        }
    }
}

/// The write half of the branch contents update started by
/// [`Branches::read_for_update`]; see the tag counterpart for the design.
enum BranchUpdate {
    #[cfg(unix)]
    Local(lance_io::storage::LocalFileMutation),
    Conditional {
        path: Path,
        version: UpdateVersion,
    },
    Overwrite(Path),
}

impl BranchUpdate {
    async fn write(self, store: &Storage, branch: &str, contents: &BranchContents) -> Result<()> {
        let bytes = serde_json::to_vec_pretty(contents)?;
        match self {
            #[cfg(unix)]
            Self::Local(local) => {
                local
                    .publish(Some(bytes))
                    .await
                    .map_err(|error| match error.kind() {
                        ErrorKind::WouldBlock => branch_conflict(branch),
                        _ => error.into(),
                    })
            }
            Self::Conditional { path, version } => store
                .replace_if_current(&path, bytes.into(), version)
                .await
                .map(|_| ())
                .map_err(|error| match error {
                    StorageError::Precondition { .. } | StorageError::NotFound { .. } => {
                        branch_conflict(branch)
                    }
                    error => error.into(),
                }),
            Self::Overwrite(path) => store
                .put(&path, &bytes)
                .await
                .map(|_| ())
                .map_err(Into::into),
        }
    }
}

fn tag_not_found(tag: &str) -> Error {
    Error::RefNotFound {
        message: format!("tag {tag} does not exist"),
    }
}

fn branch_not_found(branch: &str) -> Error {
    Error::RefNotFound {
        message: format!("branch {branch} does not exist"),
    }
}

fn branch_conflict(branch: &str) -> Error {
    Error::RefConflict {
        message: format!("branch {branch} changed during mutation"),
    }
}

#[cfg(unix)]
fn branch_io_error(error: std::io::Error, branch: &str) -> Error {
    match error.kind() {
        ErrorKind::NotFound => branch_not_found(branch),
        ErrorKind::WouldBlock => branch_conflict(branch),
        _ => error.into(),
    }
}

fn tag_conflict(tag: &str) -> Error {
    Error::RefConflict {
        message: format!("tag {tag} changed during mutation"),
    }
}

#[cfg(unix)]
async fn delete_local_tag(local: lance_io::storage::LocalFileMutation, tag: &str) -> Result<()> {
    local
        .publish(None)
        .await
        .map_err(|error| match error.kind() {
            ErrorKind::WouldBlock => tag_conflict(tag),
            _ => error.into(),
        })
}

#[cfg(unix)]
fn tag_io_error(error: std::io::Error, tag: &str) -> Error {
    match error.kind() {
        ErrorKind::NotFound => tag_not_found(tag),
        ErrorKind::WouldBlock => tag_conflict(tag),
        _ => error.into(),
    }
}

impl Branches<'_> {
    pub(crate) fn is_main_branch(branch: Option<&str>) -> bool {
        branch == Some(MAIN_BRANCH)
    }

    pub(crate) fn contents_path(&self, root: &Path, branch: &str) -> Path {
        if !self.storage().uses_opendal_path_encoding() {
            return branch_contents_path(root, branch);
        }
        // OpenDAL 0.60 decoded the slash in a flat path part into a
        // directory separator. Address those same keys with explicit parts.
        let mut path = base_branches_contents_path(root);
        path.extend(format!("{branch}.json").split('/'));
        path
    }

    pub async fn fetch(&self) -> Result<Vec<(String, BranchContents)>> {
        Ok(self.fetch_page(None, None).await?.0)
    }

    /// Read metadata for at most `limit` branches after an exclusive name boundary.
    /// An absent limit reads all remaining entries. Pass the returned token
    /// unchanged to continue. Each page lists the current names anew.
    ///
    /// ```
    /// # async fn example(refs: &lance_table_runtime::refs::Refs) -> lance_core::Result<()> {
    /// let (page, next) = refs.branches().fetch_page(None, Some(10)).await?;
    /// assert!(page.len() <= 10);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn fetch_page(
        &self,
        start_after: Option<&str>,
        limit: Option<usize>,
    ) -> Result<(Vec<(String, BranchContents)>, Option<String>)> {
        if limit == Some(0) {
            return Ok((Vec::new(), None));
        }
        let root_location = self.refs.root()?;
        let mut branches = self.branch_paths(&root_location.path).await?;

        let next = select_ref_page(&mut branches, start_after, limit, |name| {
            self.contents_path(&root_location.path, name)
        });
        let page = futures::stream::iter(branches)
            .map(|(name, path)| async move {
                // A concurrent delete can remove a ref between LIST and GET.
                let contents =
                    read_listed_ref(|| BranchContents::from_path(&path, self.storage(), &name))
                        .await?;
                Ok::<_, Error>(contents.map(|contents| (name, contents)))
            })
            .buffer_unordered(10)
            .try_filter_map(futures::future::ok)
            .try_collect::<Vec<_>>()
            .await?;
        Ok((page, next))
    }

    async fn branch_paths(&self, root: &Path) -> Result<Vec<(String, Path)>> {
        let base_path = base_branches_contents_path(root);
        // OpenDAL stores hierarchical names in nested keys. Retain the listed
        // locations for the metadata reads so the adapter can reopen them.
        let branch_files = self
            .storage()
            .list(Some(&base_path))
            .try_collect::<Vec<_>>()
            .await?;

        branch_files
            .into_iter()
            .filter_map(|meta| {
                let relative_path = Path::from_iter(meta.location.prefix_match(&base_path)?);
                let name = relative_path.as_ref().strip_suffix(".json")?;
                Some(
                    Path::from_url_path(name)
                        .map_err(|e| Error::InvalidRef {
                            message: format!(
                                "Failed to decode branch name: {} due to exception {}",
                                name, e
                            ),
                        })
                        .map(|path| (path.to_string(), meta.location)),
                )
            })
            .collect()
    }

    pub async fn list(&self) -> Result<HashMap<String, BranchContents>> {
        self.fetch()
            .await
            .map(|branches| branches.into_iter().collect())
    }

    pub async fn get(&self, branch: &str) -> Result<BranchContents> {
        check_valid_branch(branch)?;

        let root_location = self.refs.root()?;
        let branch_file = self.contents_path(&root_location.path, branch);

        BranchContents::from_path(&branch_file, self.storage(), branch)
            .await
            .map_err(|error| match error {
                error if error.is_not_found() => Error::RefNotFound {
                    message: format!("branch {branch} does not exist"),
                },
                error => error,
            })
    }

    pub async fn get_identifier(&self, branch: Option<&str>) -> Result<BranchIdentifier> {
        if let Some(branch_name) = branch {
            let branch_contents = self.get(branch_name).await?;
            Ok(branch_contents.identifier)
        } else {
            Ok(BranchIdentifier::main())
        }
    }

    // Only create branch metadata, returning the contents that were written
    #[doc(hidden)]
    pub async fn create(
        &self,
        branch_name: &str,
        version_number: u64,
        source_branch: Option<&str>,
    ) -> Result<BranchContents> {
        self.create_with_metadata(
            branch_name,
            Selector::Explicit(Version(
                source_branch.map(str::to_owned),
                Some(version_number),
            )),
            BranchCreation::MetadataOnly,
        )
        .await
    }

    pub(crate) async fn create_with_metadata(
        &self,
        branch_name: &str,
        reference: Selector<'_>,
        creation: BranchCreation,
    ) -> Result<BranchContents> {
        check_valid_branch(branch_name)?;
        let target = self.refs.target(reference).await?;
        if matches!(creation, BranchCreation::Reserve(_))
            && let Some(version) = target.version
        {
            ensure_clone_source_attached(version)?;
        }
        let mut intent = BranchIntent::acquire(self.refs, branch_name, Operation::Publish).await?;
        let result = self
            .publish_branch(branch_name, target, creation, &mut intent)
            .await;
        intent.finish(result).await
    }

    async fn publish_branch(
        &self,
        branch_name: &str,
        target: target::Target<'_>,
        creation: BranchCreation,
        intent: &mut BranchIntent<'_>,
    ) -> Result<BranchContents> {
        intent.subtree(branch_name, Operation::Publish).await?;
        // Once the child ref is visible, normal dependency checks pin the source.
        if let Some(parent) = &target.branch {
            check_valid_branch(parent)?;
            intent.register(parent, Operation::Publish).await?;
        }
        let root = self.refs.root()?;
        let branch_file = self.contents_path(&root.path, branch_name);
        let source = self.refs.resolve_target(target).await?;
        let metadata = match creation {
            BranchCreation::MetadataOnly => HashMap::new(),
            BranchCreation::Reserve(metadata) => {
                ensure_clone_source_attached(source.version)?;
                if self.storage().exists(&branch_file).await? {
                    return Err(Error::RefConflict {
                        message: format!("branch {branch_name} already exists"),
                    });
                }
                // A failed cleanup can leave versions but no ref. Check under both
                // intents so a concurrent delete cannot leave files after this read.
                let versions_path = root.find_branch(Some(branch_name))?.path.join(VERSIONS_DIR);
                if crate::base::has_any_entry(self.storage(), &versions_path).await? {
                    return Err(Error::RefConflict {
                        message: format!(
                            "Cannot create branch {branch_name}: {versions_path} contains leftover version data. \
                             Use force_delete_branch to clean up the unused branch before retrying"
                        ),
                    });
                }
                metadata
            }
        };
        let branch_contents = BranchContents {
            parent_branch: source.branch,
            identifier: BranchIdentifier::new(&source.identifier, source.version),
            parent_version: source.version,
            create_at: chrono::Utc::now().timestamp() as u64,
            manifest_size: source.manifest_size,
            metadata,
        };

        let contents = serde_json::to_vec_pretty(&branch_contents)?;
        intent
            .write(put_ref_if_absent(
                self.storage(),
                &branch_file,
                contents,
                format!("branch {} already exists", branch_name),
            ))
            .await?;
        Ok(branch_contents)
    }

    pub async fn replace_metadata(
        &self,
        branch: &str,
        metadata: HashMap<String, String>,
    ) -> Result<()> {
        check_valid_branch(branch)?;
        // Some stores still need an unconditional overwrite. Protect the read
        // and write together so a delayed update cannot resurrect a deleted ref.
        let mut intent = BranchIntent::acquire(self.refs, branch, Operation::Publish).await?;
        let result = async {
            let (mut current, update) = self.read_for_update(branch).await?;
            current.metadata = metadata;
            intent
                .write(update.write(self.storage(), branch, &current))
                .await
        }
        .await;
        intent.finish(result).await
    }

    /// Read the branch contents together with an update handle bound to that
    /// read. Native Unix stores use inode locking. Conditional object stores
    /// bind replacement to the observed ETag or generation.
    async fn read_for_update(&self, branch: &str) -> Result<(BranchContents, BranchUpdate)> {
        check_valid_branch(branch)?;

        let root_location = self.refs.root()?;
        let path = self.contents_path(&root_location.path, branch);
        let store = self.storage();
        #[cfg(unix)]
        if let Some(local) = store
            .open_local_mutation(&path)
            .await
            .map_err(|e| branch_io_error(e.into(), branch))?
        {
            let current = parse_ref_json(&path, &local.read_all().await?)?;
            return Ok((current, BranchUpdate::Local(local)));
        }
        let map_read_error = |error| match error {
            StorageError::NotFound { .. } => branch_not_found(branch),
            StorageError::Precondition { .. } => branch_conflict(branch),
            error => error.into(),
        };
        let snapshot = match store.read_for_update(&path).await.map_err(map_read_error)? {
            Some(snapshot) => Some(snapshot),
            // Native GCS and Azure support generation checks on a single PUT.
            None => store
                .read_for_generation_update(&path)
                .await
                .map_err(map_read_error)?,
        };
        if let Some((bytes, version)) = snapshot {
            let current = parse_ref_json(&path, &bytes)?;
            return Ok((current, BranchUpdate::Conditional { path, version }));
        }
        if !store.exists(&path).await? {
            return Err(branch_not_found(branch));
        }
        let current = BranchContents::from_path(&path, store, branch).await?;
        Ok((current, BranchUpdate::Overwrite(path)))
    }

    // Flat and nested keys can decode to the same branch name. Choosing the
    // last completed read could hide a dependency on the other lineage.
    async fn deletion_lineage(
        &self,
        checked: Option<&str>,
    ) -> Result<HashMap<String, BranchContents>> {
        let entries = self.fetch().await?;
        let mut branches = HashMap::with_capacity(entries.len());
        for (name, contents) in entries {
            match branches.entry(name) {
                Entry::Vacant(entry) => {
                    entry.insert(contents);
                }
                Entry::Occupied(entry) => {
                    // Removing just the canonical key would leave the alias live.
                    if checked == Some(entry.key().as_str()) {
                        return Err(Error::RefConflict {
                            message: format!("Multiple branch records for {}", entry.key()),
                        });
                    }
                    let other = entry.get();
                    if other.identifier != contents.identifier
                        || other.parent_branch != contents.parent_branch
                        || other.parent_version != contents.parent_version
                    {
                        return Err(Error::RefConflict {
                            message: format!("Conflicting branch metadata for {}", entry.key()),
                        });
                    }
                }
            }
        }
        Ok(branches)
    }

    /// List descendants and tags that prevent deleting a named branch.
    ///
    /// This reads all branch and tag metadata without locking or modifying it.
    /// The two listings can observe different instants. Even an empty result
    /// cannot guarantee that [`Self::delete`] will succeed.
    ///
    /// ```
    /// # async fn example(refs: &lance_table_runtime::refs::Refs) -> lance_core::Result<()> {
    /// let blockers = refs.branches().deletion_blockers("dev").await?;
    /// let pinned_versions: Vec<_> = blockers.tags.iter().map(|(_, version)| *version).collect();
    /// # Ok(())
    /// # }
    /// ```
    pub async fn deletion_blockers(&self, branch: &str) -> Result<BranchDeletionBlockers> {
        Ok(self.inspect_deletion(branch).await?.1)
    }

    /// Read the branch generation and deletion blockers in one inspection.
    /// Like [`Self::deletion_blockers`], this is advisory and holds no lock.
    /// Pass the identifier to [`Self::delete_if_matches`] to protect a replacement.
    ///
    /// ```
    /// # async fn example(refs: &lance_table_runtime::refs::Refs) -> lance_core::Result<()> {
    /// let (generation, blockers) = refs.branches().inspect_deletion("dev").await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn inspect_deletion(
        &self,
        branch: &str,
    ) -> Result<(BranchIdentifier, BranchDeletionBlockers)> {
        check_valid_branch(branch)?;
        let (identifier, branches) = {
            let all = self.deletion_lineage(None).await?;
            let target = all.get(branch).ok_or_else(|| branch_not_found(branch))?;
            (
                target.identifier.clone(),
                target.identifier.collect_referenced_versions(&all),
            )
        };
        let mut tags = self.referencing_tags(branch).await?;
        tags.sort_unstable();
        Ok((identifier, BranchDeletionBlockers { branches, tags }))
    }

    async fn referencing_tags(&self, branch: &str) -> Result<Vec<(String, u64)>> {
        // Deleting a branch removes its entire version chain, so every tagged version counts.
        Ok(self
            .refs
            .tags()
            .fetch_tags()
            .await?
            .into_iter()
            .filter_map(|(name, contents)| {
                (contents.branch.as_deref() == Some(branch)).then_some((name, contents.version))
            })
            .collect())
    }

    /// Delete a branch
    ///
    /// If the `BranchContents` does not exist, it will return an error directly unless `force` is true.
    /// If `force` is true, it will try to delete the branch directories no matter `BranchContents` exists or not.
    pub async fn delete(&self, branch: &str, force: bool) -> Result<()> {
        let mode = if force {
            DeleteMode::Force
        } else {
            DeleteMode::Normal
        };
        self.delete_with_mode(branch, mode).await
    }

    /// Delete only the generation returned by [`Self::inspect_deletion`] or
    /// [`Self::get`]. A missing or recreated branch returns [`Error::RefConflict`].
    /// An identifier synthesized for a legacy branch cannot distinguish a
    /// recreation and returns [`Error::NotSupported`].
    ///
    /// Commits and metadata changes preserve the generation. Coordinate with
    /// writers separately if they must also stop. Tags and descendants are
    /// checked again. As with [`Self::delete`], cleanup can fail after the ref
    /// has been removed. Inspect the current state before retrying.
    ///
    /// ```
    /// # async fn example(refs: &lance_table_runtime::refs::Refs) -> lance_core::Result<()> {
    /// let branches = refs.branches();
    /// let (id, blockers) = branches.inspect_deletion("dev").await?;
    /// if blockers.branches.is_empty() && blockers.tags.is_empty() {
    ///     branches.delete_if_matches("dev", &id).await?;
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub async fn delete_if_matches(&self, branch: &str, expected: &BranchIdentifier) -> Result<()> {
        self.delete_with_mode(branch, DeleteMode::IfMatches(expected))
            .await
    }

    async fn delete_with_mode(&self, branch: &str, mode: DeleteMode<'_>) -> Result<()> {
        check_valid_branch(branch)?;

        let mut intent = BranchIntent::acquire(self.refs, branch, Operation::Delete).await?;
        let result = self.delete_inner(branch, mode, &mut intent).await;
        intent.finish(result).await
    }

    async fn delete_inner(
        &self,
        branch: &str,
        mode: DeleteMode<'_>,
        intent: &mut BranchIntent<'_>,
    ) -> Result<()> {
        let force = matches!(mode, DeleteMode::Force);
        let checked = matches!(mode, DeleteMode::IfMatches(_));
        let all_branches = self.deletion_lineage(checked.then_some(branch)).await?;
        let branch_id = all_branches
            .get(branch)
            .map(|contents| &contents.identifier);
        if let DeleteMode::IfMatches(expected) = mode {
            if branch_id != Some(expected) {
                return Err(Error::RefConflict {
                    message: format!("branch {branch} no longer matches the inspected generation"),
                });
            }
            // Only the last hop identifies this branch. A modern child can
            // have a legacy ancestor with a synthetic (version zero) hop.
            if expected
                .version_mapping
                .last()
                .is_none_or(|(version, _)| *version == 0)
            {
                return Err(Error::not_supported(format!(
                    "branch {branch} has no stored generation for checked deletion"
                )));
            }
        }
        if let Some(branch_id) = branch_id {
            let referenced_versions = branch_id.collect_referenced_versions(&all_branches);
            if !referenced_versions.is_empty() {
                return Err(Error::RefConflict {
                    message: format!(
                        "Branch {} is referenced by {:?} versions, can not delete",
                        branch, referenced_versions
                    ),
                });
            }
        } else if !force {
            return Err(Error::RefNotFound {
                message: format!("Branch {} does not exist", branch),
            });
        } else {
            log::warn!("BranchContents of {} does not exist", branch);
        }

        let referenced_tags = self.referencing_tags(branch).await?;
        if !referenced_tags.is_empty() {
            return Err(Error::RefConflict {
                message: format!(
                    "Branch {} is referenced by tags {:?}, can not delete",
                    branch, referenced_tags
                ),
            });
        }

        let root_location = self.refs.root()?;
        let branch_file = self.contents_path(&root_location.path, branch);
        let exists = self.storage().exists(&branch_file).await?;
        if checked && !exists {
            return Err(branch_conflict(branch));
        }
        if exists {
            if self.storage().is_local() || self.storage().scheme() == "file-object-store" {
                let remaining = all_branches
                    .keys()
                    .map(String::as_str)
                    .filter(|name| *name != branch)
                    .collect_vec();
                // A pending reservation can make an alias ambiguous. Check it while
                // the branch is still visible so the caller can fix the path and retry.
                for name in &remaining {
                    let path = self.refs.base_location.find_branch(Some(name))?.path;
                    if self
                        .storage()
                        .canonicalize_local_path(&path)
                        .await?
                        .is_none()
                    {
                        self.cleanup_branch_directories(branch, &remaining, CleanupMode::Check)
                            .await?;
                        break;
                    }
                }
            }
            let store = self.storage();
            // Local deletion and replacement must lock the same file generation.
            #[cfg(unix)]
            let needs_storage_delete = match store.open_local_mutation(&branch_file).await {
                Ok(Some(local)) => {
                    intent
                        .write(async {
                            local
                                .publish(None)
                                .await
                                .map_err(|error| branch_io_error(error, branch))
                        })
                        .await?;
                    false
                }
                Ok(None) => true,
                Err(StorageError::NotFound { .. }) if force => false,
                Err(error) => return Err(branch_io_error(error.into(), branch)),
            };
            #[cfg(not(unix))]
            let needs_storage_delete = true;
            if needs_storage_delete {
                intent
                    .write(async { store.delete(&branch_file).await.map_err(Into::into) })
                    .await?;
            }
        }

        // A clone may have reserved a name since the first listing.
        let surviving = self.list().await?;
        if !surviving.contains_key(branch) {
            let remaining = surviving.keys().map(String::as_str).collect_vec();
            self.cleanup_branch_directories(branch, &remaining, CleanupMode::Remove(intent))
                .await?;
        }
        Ok(())
    }

    pub async fn list_ordered(
        &self,
        order: Option<Ordering>,
    ) -> Result<Vec<(String, BranchContents)>> {
        let mut branches = self.fetch().await?;
        branches.sort_by(|a, b| {
            let desired_ordering = order.unwrap_or(Ordering::Greater);
            let version_ordering = a.1.parent_version.cmp(&b.1.parent_version);
            let version_result = match desired_ordering {
                Ordering::Less => version_ordering,
                _ => version_ordering.reverse(),
            };
            version_result.then_with(|| a.0.cmp(&b.0))
        });
        Ok(branches)
    }

    /// Remove branch files while preserving branches that share directories.
    async fn cleanup_branch_directories(
        &self,
        branch: &str,
        remaining_branches: &[&str],
        mut mode: CleanupMode<'_, '_>,
    ) -> Result<()> {
        let mut cleanup =
            Self::get_cleanup_path(branch, remaining_branches, &self.refs.base_location)?;
        if matches!(cleanup, BranchCleanup::Skip) {
            return Ok(());
        }

        let is_file_object_store = self.storage().scheme() == "file-object-store";
        let has_local_paths = self.storage().is_local() || is_file_object_store;
        let root = self.refs.root()?.path;
        let canonical_root = if has_local_paths {
            self.storage().canonicalize_local_path(&root).await?
        } else {
            None
        };
        let mut retained = self
            .retained_paths(branch, remaining_branches, &root, canonical_root.as_deref())
            .await?;
        if let CleanupMode::Remove(intent) = &mut mode {
            // A reservation can become visible while we resolve pending directories.
            // Freeze this subtree before the final listing. If a branch appeared,
            // re-evaluate ownership as well as the physical paths it protects.
            intent.subtree(branch, Operation::Delete).await?;
            let paths = self.branch_paths(&root).await?;
            let current = paths.iter().map(|(name, _)| name.as_str()).collect_vec();
            let known = remaining_branches.iter().copied().collect::<HashSet<_>>();
            if retained.remaining_paths.len() != remaining_branches.len()
                || current.iter().any(|name| !known.contains(name))
            {
                cleanup = Self::get_cleanup_path(branch, &current, &self.refs.base_location)?;
                if matches!(cleanup, BranchCleanup::Skip) {
                    return Ok(());
                }
                retained = self
                    .retained_paths(branch, &current, &root, canonical_root.as_deref())
                    .await?;
            }
        }
        let RetainedPaths {
            mut remaining_paths,
            has_pending_directory,
            mut unresolved_path,
        } = retained;

        if matches!(mode, CleanupMode::Check) && !has_pending_directory {
            return Ok(());
        }

        if has_local_paths {
            let path = root;
            let canonical_path = canonical_root.clone();
            if canonical_path.is_none() {
                log::warn!(
                    "Keeping branch directories after deleting {branch}: cannot resolve main dataset at {path}"
                );
                return Ok(());
            }
            if let Some(canonical_retained_dirs) =
                self.collect_canonical_retained_dirs(&path, branch).await?
            {
                remaining_paths.push(RemainingBranchPath {
                    path,
                    canonical_path,
                    canonical_retained_dirs,
                    is_named_branch: false,
                });
            } else {
                unresolved_path = Some(path);
            }
        }
        if let Some(path) = unresolved_path {
            if has_pending_directory {
                return Err(Error::RefConflict {
                    message: format!(
                        "Cannot safely clean up branch {branch}: cannot resolve retained storage under {path} while another branch is reserved"
                    ),
                });
            }
            log::warn!(
                "Keeping branch directories after deleting {branch}: cannot resolve retained storage under {path}"
            );
            return Ok(());
        }

        if has_local_paths {
            let path = match &cleanup {
                BranchCleanup::Selective(path) => path,
                BranchCleanup::Skip => return Ok(()),
            };
            cleanup = match self
                .classify_shared_branch_path(path, &remaining_paths)
                .await?
            {
                SharedBranchPath::Remaining => BranchCleanup::Skip,
                SharedBranchPath::Ancestor => BranchCleanup::Selective(path.clone()),
                SharedBranchPath::Unrelated => cleanup,
            };
        }

        match cleanup {
            BranchCleanup::Skip => Ok(()),
            BranchCleanup::Selective(delete_path) => {
                let mut pending = vec![delete_path.clone()];
                while let Some(path) = pending.pop() {
                    let classification = self
                        .classify_shared_branch_path(&path, &remaining_paths)
                        .await?;
                    if matches!(classification, SharedBranchPath::Remaining) {
                        continue;
                    }
                    let is_owned_root = path == delete_path;
                    let is_pending_root = has_pending_directory && is_owned_root;
                    if matches!(classification, SharedBranchPath::Unrelated) {
                        let inspect_children = if is_owned_root {
                            // Only the branch's own files and dataset directories
                            // are removed here, since other branches can be
                            // created below it after the ref listing.
                            true
                        } else if has_pending_directory {
                            // A dangling alias can acquire a target while a clone is writing.
                            is_file_object_store
                        } else {
                            is_file_object_store
                                && self
                                    .recursive_delete_would_touch_retained_data(
                                        &path,
                                        &remaining_paths,
                                    )
                                    .await?
                        };
                        if !inspect_children {
                            mode.remove_directory(self.storage(), path).await?;
                            continue;
                        }
                        if !has_pending_directory && !is_owned_root {
                            log::warn!(
                                "Inspecting branch subtree {path}: recursive deletion would reach retained dataset data"
                            );
                        }
                    }
                    // A shared directory must remain, but the deleted branch's own
                    // files (especially its manifests) must not remain accessible.
                    let entries = self.storage().list_with_delimiter(Some(&path)).await?;
                    if let CleanupMode::Remove(intent) = &mut mode {
                        let deletes = futures::stream::iter(entries.objects.into_iter().map(Ok))
                            .try_for_each_concurrent(
                                self.storage().io_parallelism(),
                                |file| async move {
                                    self.storage()
                                        .delete(&file.location)
                                        .await
                                        .map_err(Into::into)
                                },
                            );
                        intent.write(deletes).await?;
                    }
                    // Hierarchical stores may include the listed directory's marker.
                    let canonical_path = if has_local_paths {
                        self.storage().canonicalize_local_path(&path).await?
                    } else {
                        None
                    };
                    for child in entries
                        .common_prefixes
                        .into_iter()
                        .filter(|child| child != &path && child.prefix_matches(&path))
                    {
                        if is_owned_root && !child.filename().is_some_and(is_dataset_dir) {
                            continue;
                        }
                        if has_local_paths {
                            let canonical_child =
                                self.storage().canonicalize_local_path(&child).await?;
                            let safe_to_visit = canonical_path
                                .as_ref()
                                .zip(canonical_child.as_ref())
                                .is_some_and(|(parent, resolved)| {
                                    if is_pending_root {
                                        // An owned directory may alias a sibling where a new branch can appear.
                                        child
                                            .filename()
                                            .is_some_and(|name| parent.join(name) == *resolved)
                                    } else {
                                        resolved != parent && resolved.starts_with(parent)
                                    }
                                });
                            if !safe_to_visit {
                                if has_pending_directory {
                                    return Err(Error::RefConflict {
                                        message: format!(
                                            "Cannot safely clean up branch {branch}: local subtree {child} is missing or aliased while another branch is reserved"
                                        ),
                                    });
                                }
                                log::warn!(
                                    "Keeping aliased branch subtree {child}: canonical path leaves parent {path}"
                                );
                                continue;
                            }
                        }
                        pending.push(child);
                    }
                }
                if matches!(mode, CleanupMode::Remove(_))
                    && let Some(root) = &canonical_root
                {
                    Self::remove_empty_branch_directories(root, branch).await;
                }
                Ok(())
            }
        }
    }

    async fn retained_paths(
        &self,
        branch: &str,
        remaining_branches: &[&str],
        root: &Path,
        canonical_root: Option<&std::path::Path>,
    ) -> Result<RetainedPaths> {
        let has_local_paths =
            self.storage().is_local() || self.storage().scheme() == "file-object-store";
        let mut has_pending_directory = false;
        let mut unresolved_path = None;
        let mut remaining_paths = Vec::with_capacity(remaining_branches.len() + 1);
        for remaining in remaining_branches {
            let path = self.refs.base_location.find_branch(Some(remaining))?.path;
            let mut canonical_path = self.storage().canonicalize_local_path(&path).await?;
            let canonical_retained_dirs = if has_local_paths {
                let retained_dirs = if canonical_path.is_some() {
                    self.collect_canonical_retained_dirs(&path, branch).await?
                } else if let Some(local_root) = canonical_root {
                    let directory =
                        Self::locate_reserved_directory(local_root, remaining, branch).await;
                    if !self
                        .storage()
                        .exists(&self.contents_path(root, remaining))
                        .await?
                    {
                        continue;
                    }
                    match directory? {
                        ReservedDirectory::Pending(directory) => {
                            has_pending_directory = true;
                            Some(vec![directory])
                        }
                        ReservedDirectory::Exists(directory) => {
                            canonical_path = Some(directory);
                            self.collect_canonical_retained_dirs(&path, branch).await?
                        }
                    }
                } else {
                    None
                };
                let Some(retained_dirs) = retained_dirs else {
                    let remaining_ref = self.contents_path(root, remaining);
                    if !self.storage().exists(&remaining_ref).await? {
                        // Another delete finished after cleanup listed the refs.
                        continue;
                    }
                    unresolved_path = Some(path);
                    continue;
                };
                retained_dirs
            } else {
                Vec::new()
            };
            remaining_paths.push(RemainingBranchPath {
                path,
                canonical_path,
                canonical_retained_dirs,
                is_named_branch: true,
            });
        }
        Ok(RetainedPaths {
            remaining_paths,
            has_pending_directory,
            unresolved_path,
        })
    }

    /// Remove the deleted branch's directory, then each parent up to `tree/`,
    /// while they are empty. Only local file systems keep empty directories.
    /// `remove_dir` refuses a non-empty directory, so a branch created there
    /// in the meantime keeps its directory.
    async fn remove_empty_branch_directories(root: &std::path::Path, branch: &str) {
        let tree = root.join(BRANCH_DIR);
        let mut directory = tree.clone();
        directory.extend(branch.split('/'));
        while directory != tree {
            match tokio::fs::remove_dir(&directory).await {
                Ok(()) => {}
                Err(error) if error.kind() == ErrorKind::NotFound => {}
                Err(_) => return,
            }
            if !directory.pop() {
                return;
            }
        }
    }

    // A reservation can precede its directory. Retain the future path as well
    // as its ancestors, since the creator can start writing during cleanup.
    async fn locate_reserved_directory(
        root: &std::path::Path,
        remaining: &str,
        deleted: &str,
    ) -> Result<ReservedDirectory> {
        check_valid_branch(remaining)?;
        let mut directory = root.to_path_buf();
        let mut components = std::iter::once(BRANCH_DIR).chain(remaining.split('/'));
        while let Some(component) = components.next() {
            let next = directory.join(component);
            match tokio::fs::symlink_metadata(&next).await {
                Ok(metadata) if metadata.is_dir() => directory = next,
                Err(error) if error.kind() == ErrorKind::NotFound => {
                    let mut projected = tokio::fs::canonicalize(directory).await?.join(component);
                    projected.extend(components);
                    return Ok(ReservedDirectory::Pending(projected));
                }
                Ok(_) => {
                    return Err(Error::RefConflict {
                        message: format!(
                            "Cannot safely clean up branch {deleted}: reserved branch {remaining} uses an alias or non-directory at {}. Check the conflicting route",
                            next.display()
                        ),
                    });
                }
                Err(error) => return Err(error.into()),
            }
        }
        // The creator materialized its directory while cleanup was inspecting it.
        Ok(ReservedDirectory::Exists(
            tokio::fs::canonicalize(directory).await?,
        ))
    }

    async fn collect_canonical_retained_dirs(
        &self,
        path: &Path,
        deleted_branch: &str,
    ) -> Result<Option<Vec<PathBuf>>> {
        let mut canonical_retained_dirs = Vec::with_capacity(DATASET_DIRS.len() + 1);
        let mut owned_paths = Vec::with_capacity(DATASET_DIRS.len() + 1);
        owned_paths.extend(
            DATASET_DIRS
                .iter()
                .copied()
                .chain(std::iter::once(REFS_DIR))
                .map(|name| path.clone().join(name)),
        );
        for name in self.storage().read_dir(path.clone()).await? {
            if is_mem_wal_dir_name(&name) {
                owned_paths.push(path.clone().join(name));
            }
        }
        for owned_path in owned_paths {
            let Some(canonical_dir) = self.storage().canonicalize_local_path(&owned_path).await?
            else {
                // Optional dataset directories may not exist for this branch.
                continue;
            };
            let Some(owned_dirs) = Self::collect_local_owned_directories(canonical_dir).await?
            else {
                log::debug!(
                    "Retained storage below {owned_path} disappeared while deleting {deleted_branch}"
                );
                return Ok(None);
            };
            canonical_retained_dirs.extend(owned_dirs);
        }
        Ok(Some(canonical_retained_dirs))
    }

    async fn collect_local_owned_directories(
        canonical_root: PathBuf,
    ) -> Result<Option<Vec<PathBuf>>> {
        let root_description = canonical_root.display().to_string();
        // Stream filesystem entries: object listings would buffer every file in flat data
        // directories. The provider has already mapped the root to a canonical local path.
        let result = tokio::task::spawn_blocking(move || -> std::io::Result<Vec<PathBuf>> {
            let mut protected = HashSet::from([canonical_root.clone()]);
            let mut pending = vec![canonical_root];
            let mut visited = HashSet::new();
            while let Some(directory) = pending.pop() {
                if !visited.insert(directory.clone()) {
                    continue;
                }
                for entry in std::fs::read_dir(&directory)? {
                    let entry = entry?;
                    let file_type = entry.file_type()?;
                    if !file_type.is_dir() && !file_type.is_symlink() {
                        continue;
                    }
                    let target = std::fs::canonicalize(entry.path())?;
                    let is_directory = file_type.is_dir() || std::fs::metadata(&target)?.is_dir();
                    if is_directory {
                        pending.push(target.clone());
                    }
                    if !target.starts_with(&directory) {
                        let owned = if is_directory {
                            target
                        } else if let Some(parent) = target.parent() {
                            // Protect a file alias before cleanup reaches its payload.
                            parent.to_path_buf()
                        } else {
                            return Err(std::io::Error::other(format!(
                                "Retained file alias has no containing directory: {}",
                                target.display()
                            )));
                        };
                        // A deduplicated superset is sufficient and avoids quadratic
                        // prefix pruning when many external aliases are present.
                        protected.insert(owned);
                    }
                }
            }
            Ok(protected.into_iter().collect())
        })
        .await
        .map_err(|error| {
            Error::io(format!(
                "retained directory inspection task failed: {error}"
            ))
        })?;
        match result {
            Ok(directories) => Ok(Some(directories)),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
            Err(error) => Err(Error::io(format!(
                "Cannot inspect retained storage below {root_description}: {error}"
            ))),
        }
    }

    async fn recursive_delete_would_touch_retained_data(
        &self,
        path: &Path,
        remaining_paths: &[RemainingBranchPath],
    ) -> Result<bool> {
        let mut entries = self.storage().list(Some(path));
        while let Some(entry) = entries.next().await {
            let entry = entry?;
            let Some(canonical_file) = self
                .storage()
                .canonicalize_local_path(&entry.location)
                .await?
            else {
                continue;
            };
            if remaining_paths.iter().any(|remaining| {
                remaining
                    .canonical_retained_dirs
                    .iter()
                    .any(|directory| canonical_file.starts_with(directory))
            }) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn get_cleanup_path(
        branch: &str,
        remaining_branches: &[&str],
        base_location: &BranchLocation,
    ) -> Result<BranchCleanup> {
        let deleted_branch = BranchRelativePath::new(branch);

        // Older releases allowed branches like `a/data`, which overlap
        // directories owned by their ancestors. Preserve those directories.
        if let Some(owner) = Self::dataset_dir_owner(&deleted_branch, remaining_branches) {
            log::warn!(
                "Keeping {} after deleting branch {}, since it lies in a dataset directory of branch {}",
                branch,
                branch,
                owner
            );
            return Ok(BranchCleanup::Skip);
        }

        if remaining_branches
            .iter()
            .any(|remaining| BranchRelativePath::new(remaining) == deleted_branch)
        {
            return Ok(BranchCleanup::Skip);
        }

        // Never remove a directory the deleted branch shares with other names:
        // another branch can be created under it after the ref listing.
        // Build the path under `tree/` so that a branch literally named
        // "main" is never interpreted as the alias for the dataset root.
        let tree = base_location.find_main()?.path.join(BRANCH_DIR);
        let absolute_dir = Path::parse(format!("{tree}/{branch}"))?;
        if absolute_dir == tree || !absolute_dir.prefix_matches(&tree) {
            return Err(Error::InvalidRef {
                message: format!("Invalid cleanup path for branch {branch}: {absolute_dir}"),
            });
        }
        Ok(BranchCleanup::Selective(absolute_dir))
    }

    async fn classify_shared_branch_path(
        &self,
        path: &Path,
        remaining_paths: &[RemainingBranchPath],
    ) -> Result<SharedBranchPath> {
        let canonical_path = self.storage().canonicalize_local_path(path).await?;
        if canonical_path.is_none()
            && (self.storage().is_local() || self.storage().scheme() == "file-object-store")
        {
            log::warn!("Keeping local branch directory {path}: cannot resolve filesystem identity");
            return Ok(SharedBranchPath::Remaining);
        }
        let mut is_ancestor = false;
        for remaining in remaining_paths {
            if &remaining.path == path
                || canonical_path
                    .as_ref()
                    .zip(remaining.canonical_path.as_ref())
                    .is_some_and(|(path, remaining)| path == remaining)
            {
                return Ok(SharedBranchPath::Remaining);
            }
            if remaining.canonical_retained_dirs.iter().any(|directory| {
                canonical_path
                    .as_ref()
                    .is_some_and(|current| current.starts_with(directory))
            }) {
                return Ok(SharedBranchPath::Remaining);
            }
            let is_logical_descendant =
                remaining.is_named_branch && remaining.path.prefix_matches(path);
            let is_physical_descendant = canonical_path
                .as_ref()
                .zip(remaining.canonical_path.as_ref())
                .is_some_and(|(path, remaining)| remaining.starts_with(path));
            let has_dataset_dir_descendant = canonical_path.as_ref().is_some_and(|current| {
                remaining
                    .canonical_retained_dirs
                    .iter()
                    .any(|directory| directory.starts_with(current))
            });
            is_ancestor |=
                is_logical_descendant || is_physical_descendant || has_dataset_dir_descendant;
        }
        if is_ancestor {
            Ok(SharedBranchPath::Ancestor)
        } else {
            Ok(SharedBranchPath::Unrelated)
        }
    }

    fn dataset_dir_owner<'a>(
        deleted_branch: &BranchRelativePath<'_>,
        remaining_branches: &[&'a str],
    ) -> Option<&'a str> {
        remaining_branches.iter().copied().find(|remaining| {
            let remaining = BranchRelativePath::new(remaining);
            remaining.is_parent(deleted_branch)
                && is_dataset_dir(deleted_branch.segments[remaining.segments.len()])
        })
    }
}

struct RetainedPaths {
    remaining_paths: Vec<RemainingBranchPath>,
    has_pending_directory: bool,
    unresolved_path: Option<Path>,
}

struct RemainingBranchPath {
    path: Path,
    canonical_path: Option<PathBuf>,
    canonical_retained_dirs: Vec<PathBuf>,
    is_named_branch: bool,
}

enum ReservedDirectory {
    Pending(PathBuf),
    Exists(PathBuf),
}

enum CleanupMode<'a, 'store> {
    Check,
    Remove(&'a mut BranchIntent<'store>),
}

impl CleanupMode<'_, '_> {
    async fn remove_directory(&mut self, store: &Storage, path: Path) -> Result<()> {
        if let Self::Remove(intent) = self {
            intent
                .write(async {
                    match store.remove_dir_all(path).await {
                        Err(StorageError::NotFound { .. }) => {
                            log::debug!("Branch directory already deleted")
                        }
                        result => return result.map_err(Into::into),
                    }
                    Ok(())
                })
                .await?;
        }
        Ok(())
    }
}

enum SharedBranchPath {
    Remaining,
    Ancestor,
    Unrelated,
}

#[derive(Debug)]
enum BranchCleanup {
    Skip,
    Selective(Path),
}

#[derive(Debug, PartialEq)]
struct BranchRelativePath<'a> {
    segments: Vec<&'a str>,
}

impl<'a> BranchRelativePath<'a> {
    fn new(branch_name: &'a str) -> Self {
        let segments = branch_name.split('/').collect_vec();
        Self { segments }
    }

    fn is_parent(&self, other: &Self) -> bool {
        if other.segments.len() <= self.segments.len() {
            false
        } else {
            for (i, segment) in self.segments.iter().enumerate() {
                if other.segments[i] != *segment {
                    return false;
                }
            }
            true
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TagContents {
    pub branch: Option<String>,
    pub version: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub created_at: Option<DateTime<Utc>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub updated_at: Option<DateTime<Utc>>,
    pub manifest_size: usize,
    /// Metadata associated with this tag.
    ///
    /// Missing metadata is deserialized as an empty map.
    #[serde(default)]
    pub metadata: HashMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BranchContents {
    pub parent_branch: Option<String>,
    #[serde(default = "BranchIdentifier::missing_identifier_sentinel")]
    pub identifier: BranchIdentifier,
    pub parent_version: u64,
    pub create_at: u64, // unix timestamp
    pub manifest_size: usize,
    /// Metadata associated with this branch.
    ///
    /// Missing metadata is deserialized as an empty map.
    #[serde(default)]
    pub metadata: HashMap<String, String>,
}

/// A reserved branch name
/// whose branch dataset has not been cloned yet.
///
/// Complete the reservation by cloning the source version into the new branch,
/// or delete the branch to abandon the reservation.
#[derive(Debug)]
#[must_use = "a reserved branch keeps its name until it is completed or deleted"]
pub struct BranchReservation {
    pub(crate) checkout: Option<Box<crate::Table>>,
    pub(crate) branch: String,
    pub(crate) source_branch: Option<String>,
    pub(crate) source_version: u64,
    pub(crate) identifier: BranchIdentifier,
}

impl BranchReservation {
    /// Name of the reserved branch.
    pub fn branch(&self) -> &str {
        &self.branch
    }

    /// Branch that holds the source version. `None` and `Some("main")` both refer to
    /// the default branch.
    pub fn source_branch(&self) -> Option<&str> {
        self.source_branch.as_deref()
    }

    /// Version the branch will be cloned from.
    pub fn source_version(&self) -> u64 {
        self.source_version
    }

    /// Identifier written to the branch metadata when the name was reserved.
    pub fn identifier(&self) -> &BranchIdentifier {
        &self.identifier
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct BranchIdentifier {
    pub version_mapping: Vec<(u64, String)>,
}

impl BranchIdentifier {
    pub fn new(parent: &Self, parent_version: u64) -> Self {
        let mut version_mapping = parent.version_mapping.clone();
        version_mapping.push((parent_version, Uuid::new_v4().simple().to_string()));
        Self { version_mapping }
    }

    /// Creates a sentinel identifier for legacy branch metadata that lacks an explicit
    /// identifier.
    ///
    /// `BranchContents::from_path` replaces this value with a deterministic synthetic
    /// identifier. Keeping this sentinel stable lets us distinguish missing identifiers from
    /// persisted identifiers without changing this field to `Option<BranchIdentifier>`.
    pub fn missing_identifier_sentinel() -> Self {
        Self {
            version_mapping: vec![(0, Uuid::nil().simple().to_string())],
        }
    }

    fn synthetic_identifier(
        branch_name: &str,
        parent_branch: Option<&str>,
        parent_version: u64,
        create_at: u64,
    ) -> Self {
        let identifier_input = format!(
            "branch_name={branch_name}\nparent_branch={}\nparent_version={parent_version}\ncreate_at={create_at}",
            parent_branch.unwrap_or("")
        );
        Self {
            version_mapping: vec![(
                0,
                Uuid::from_bytes(Self::synthetic_identifier_bytes(
                    identifier_input.as_bytes(),
                ))
                .simple()
                .to_string(),
            )],
        }
    }

    fn synthetic_identifier_bytes(input: &[u8]) -> [u8; 16] {
        // Use fixed, local hashing so legacy fallback identifiers stay deterministic without
        // enabling extra UUID generation features.
        const FNV_OFFSET: u64 = 0xcbf29ce484222325;
        const FNV_PRIME: u64 = 0x100000001b3;

        fn hash_with_seed(input: &[u8], seed: u64) -> u64 {
            input.iter().fold(seed, |hash, byte| {
                (hash ^ u64::from(*byte)).wrapping_mul(FNV_PRIME)
            })
        }

        let first = hash_with_seed(input, FNV_OFFSET);
        let second = hash_with_seed(input, FNV_OFFSET ^ 0x9e3779b97f4a7c15);
        let mut bytes = [0; 16];
        bytes[..8].copy_from_slice(&first.to_be_bytes());
        bytes[8..].copy_from_slice(&second.to_be_bytes());
        bytes
    }

    pub fn main() -> Self {
        Self {
            version_mapping: vec![],
        }
    }

    pub fn parse(identifier: &str) -> Result<Self> {
        let parts: Vec<&str> = identifier.split(':').collect();
        if !parts.len().is_multiple_of(2) {
            return Err(Error::InvalidRef {
                message: format!(
                    "Invalid branch identifier: {}, format should be 'ver1:uuid1:ver2:uuid2:...:final_uuid'",
                    parts.len()
                ),
            });
        }

        let version_mapping = parts
            .as_chunks::<2>()
            .0
            .iter()
            .map(|chunk| {
                let version = chunk[0].parse::<u64>().map_err(|e| Error::InvalidRef {
                    message: format!("Invalid version number '{}': {}", chunk[0], e),
                })?;
                let uuid = chunk[1].to_string();
                Ok((version, uuid))
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(Self { version_mapping })
    }

    pub fn find_referenced_version(&self, referenced_branch: &Self) -> Option<u64> {
        let ref_mapping = &referenced_branch.version_mapping;
        let next_idx = ref_mapping.len();

        (self.version_mapping.len() > next_idx && self.version_mapping[..next_idx] == *ref_mapping)
            .then(|| self.version_mapping[next_idx].0)
            .filter(|&version| version > 0)
    }

    /// Collects all branches that reference this branch, returning (branch_name, version) tuples.
    /// Results are in post-order traversal (deepest branches first). Branches written without
    /// an identifier are not ordered by depth, so one may come before its descendants.
    pub fn collect_referenced_versions(
        &self,
        branches: &HashMap<String, BranchContents>,
    ) -> Vec<(String, u64)> {
        let mut branch_ids = branches
            .iter()
            .map(|(name, branch)| (branch.identifier.clone(), name.clone()))
            .collect::<Vec<_>>();
        // Sort by BranchIdentifier desc to implement post-order traversal.
        branch_ids.sort_by(|a, b| b.cmp(a));
        branch_ids
            .into_iter()
            .filter_map(|(branch_id, name)| {
                branch_id
                    .find_referenced_version(self)
                    .or_else(|| {
                        let branch = branches.get(&name)?;
                        self.find_legacy_referenced_version(branch, branches)
                    })
                    .map(|version| (name, version))
            })
            .collect()
    }

    /// Finds the version of this branch that a branch with a legacy root was created from.
    ///
    /// Branch files written without an identifier read back with a version-0 placeholder that
    /// does not record the parent, and branches created from them later keep it as their first
    /// entry. [`Self::find_referenced_version`] cannot match those against the ancestors of the
    /// legacy branch, so follow `parent_branch` up to the branch created from this one.
    fn find_legacy_referenced_version(
        &self,
        branch: &BranchContents,
        branches: &HashMap<String, BranchContents>,
    ) -> Option<u64> {
        if branch.identifier == *self || branch.identifier.version_mapping.first()?.0 != 0 {
            return None;
        }
        let mut child = branch;
        // Deleting a branch and reusing its name can make `parent_branch` links cycle.
        for _ in 0..branches.len() {
            let parent = match child.parent_branch.as_deref() {
                Some(name) => Some(branches.get(name)?),
                None => None,
            };
            let is_created_from_self = match parent {
                Some(parent) => parent.identifier == *self,
                None => self.version_mapping.is_empty(),
            };
            if is_created_from_self {
                return Some(child.parent_version);
            }
            child = parent?;
        }
        None
    }
}

pub fn base_tags_path(base_path: &Path) -> Path {
    base_path.clone().join("_refs").join("tags")
}

pub fn base_branches_contents_path(base_path: &Path) -> Path {
    base_path.clone().join("_refs").join("branches")
}

pub fn tag_path(base_path: &Path, branch: &str) -> Path {
    base_tags_path(base_path).join(format!("{}.json", branch))
}

/// Validate a tag read selector and return its logical name.
///
/// A listed key can carry an escaping layer from [`tag_path`] and another
/// from the storage adapter. A literal percent sign is not a valid tag character.
///
/// ```
/// # use lance_table_runtime::refs::tag_name_from_selector;
/// assert_eq!(tag_name_from_selector("%25C3%25A9")?.as_ref(), "é");
/// # Ok::<(), lance_core::Error>(())
/// ```
pub fn tag_name_from_selector(stem: &str) -> Result<Cow<'_, str>> {
    let mut name = Cow::Borrowed(stem);
    for _ in 0..2 {
        if !name.contains('%') {
            break;
        }
        let decoded = Path::from_url_path(&name).map_err(|e| Error::InvalidRef {
            message: format!("Invalid tag filename '{stem}.json': {e}"),
        })?;
        if PathPart::from(decoded.as_ref()).as_ref() != name {
            return Err(Error::InvalidRef {
                message: format!("Unexpected encoding in tag filename '{stem}.json'"),
            });
        }
        name = Cow::Owned(String::from(decoded));
    }
    check_valid_tag(&name)?;
    Ok(name)
}

/// Return the flat branch metadata key used by native object stores.
///
/// ```
/// # use lance_table_runtime::refs::branch_contents_path;
/// # use lance_io::storage::Path;
/// let path = branch_contents_path(&Path::from("dataset"), "feature/model");
/// assert_eq!(path.as_ref(), "dataset/_refs/branches/feature%2Fmodel.json");
/// ```
pub fn branch_contents_path(base_path: &Path, branch: &str) -> Path {
    base_branches_contents_path(base_path).join(format!("{}.json", branch))
}

#[doc(hidden)]
pub fn normalize_branch(branch: Option<&str>) -> String {
    match branch {
        None => MAIN_BRANCH.to_string(),
        Some(name) => name.to_string(),
    }
}

#[doc(hidden)]
pub fn standardize_branch(branch: &str) -> Option<String> {
    match branch {
        MAIN_BRANCH => None,
        name => Some(name.to_string()),
    }
}

async fn from_path<T>(path: &Path, storage: &Storage) -> Result<T>
where
    T: DeserializeOwned,
{
    parse_ref_json(path, &storage.read_one_all(path).await?)
}

/// Read a ref record found by a LIST. Returns `None` when a concurrent delete
/// removed the record between the LIST and the read.
pub(crate) async fn read_listed_ref<T, F, Fut>(read: F) -> Result<Option<T>>
where
    F: Fn() -> Fut,
    Fut: std::future::Future<Output = Result<T>>,
{
    let result = read().await;
    #[cfg(windows)]
    let result = retry_delete_pending(result, &read).await;
    match result {
        Ok(contents) => Ok(Some(contents)),
        Err(Error::NotFound { .. }) => Ok(None),
        Err(error) => Err(error),
    }
}

/// On Windows, opening a file that another handle is deleting fails with
/// "access denied" instead of "not found" until the delete completes.
#[cfg(windows)]
async fn retry_delete_pending<T, F, Fut>(mut result: Result<T>, read: &F) -> Result<T>
where
    F: Fn() -> Fut,
    Fut: std::future::Future<Output = Result<T>>,
{
    for _ in 0..10 {
        match &result {
            Err(error) if is_access_denied(error) => {}
            _ => break,
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        result = read().await;
    }
    result
}

#[cfg(windows)]
fn is_access_denied(error: &Error) -> bool {
    let mut source: Option<&(dyn std::error::Error + 'static)> = Some(error);
    while let Some(error) = source {
        if let Some(io) = error.downcast_ref::<std::io::Error>()
            && io.kind() == ErrorKind::PermissionDenied
        {
            return true;
        }
        if matches!(
            error.downcast_ref::<StorageError>(),
            Some(StorageError::PermissionDenied { .. })
        ) {
            return true;
        }
        source = error.source();
    }
    false
}

fn parse_ref_json<T: DeserializeOwned>(path: &Path, bytes: &[u8]) -> Result<T> {
    let json_str =
        std::str::from_utf8(bytes).map_err(|e| Error::corrupt_file(path.clone(), e.to_string()))?;
    Ok(serde_json::from_str(json_str)?)
}

impl TagContents {
    pub async fn from_path(path: &Path, storage: &Storage) -> Result<Self> {
        Ok(from_path::<Self>(path, storage)
            .await?
            .with_normalized_branch())
    }

    fn with_normalized_branch(mut self) -> Self {
        // Records written before the `main` alias was normalized on write can
        // name the default branch "main". Cleanup compares this field with the
        // dataset's branch, so a raw "main" would leave the version unprotected.
        self.branch = self.branch.as_deref().and_then(standardize_branch);
        self
    }
}

impl BranchContents {
    pub async fn from_path(path: &Path, storage: &Storage, branch_name: &str) -> Result<Self> {
        let mut contents: Self = from_path(path, storage).await?;
        if contents.identifier == BranchIdentifier::missing_identifier_sentinel() {
            // Legacy branch files do not store an identifier. Derive a deterministic fallback
            // from stable branch metadata so repeated reads expose the same public
            // branch_identifier.
            contents.identifier = BranchIdentifier::synthetic_identifier(
                branch_name,
                contents.parent_branch.as_deref(),
                contents.parent_version,
                contents.create_at,
            );
        }
        Ok(contents)
    }
}

/// Validate a branch name before constructing storage paths.
///
/// A literal `.` path segment is rejected because it resolves to the parent
/// directory and would collide with the branch that owns that directory.
///
/// Name length is not checked here: the portable creation budget in
/// `check_new_branch` applies only when creating a branch, so names written
/// by older versions remain accessible.
///
/// ```
/// # use lance_table_runtime::refs::check_valid_branch;
/// check_valid_branch("feature/new-model")?;
/// assert!(check_valid_branch("feature/.").is_err());
/// # Ok::<(), lance_core::Error>(())
/// ```
pub fn check_valid_branch(branch_name: &str) -> Result<()> {
    if branch_name.is_empty() {
        return Err(Error::InvalidRef {
            message: "Branch name cannot be empty".to_string(),
        });
    }

    // Validate if the branch name starts or ends with a '/'
    if branch_name.starts_with('/') || branch_name.ends_with('/') {
        return Err(Error::InvalidRef {
            message: "Branch name cannot start or end with a '/'".to_string(),
        });
    }

    // Validate if there are any consecutive '/' in the branch name
    if branch_name.contains("//") {
        return Err(Error::InvalidRef {
            message: "Branch name cannot contain consecutive '/'".to_string(),
        });
    }

    // Validate if there are any dangerous characters in the branch name
    if branch_name.contains("..") || branch_name.contains('\\') {
        return Err(Error::InvalidRef {
            message: "Branch name cannot contain '..' or '\\'".to_string(),
        });
    }

    for segment in branch_name.split('/') {
        if segment.is_empty() {
            return Err(Error::InvalidRef {
                message: "Branch name cannot have empty segments between '/'".to_string(),
            });
        }
        if segment == "." {
            return Err(Error::InvalidRef {
                message: format!("Branch name '{}' cannot contain a '.' segment", branch_name),
            });
        }
        if !segment
            .chars()
            .all(|c| c.is_alphanumeric() || c == '.' || c == '-' || c == '_')
        {
            return Err(Error::InvalidRef {
                message: format!(
                    "Branch segment '{}' contains invalid characters. Only alphanumeric, '.', '-', '_' are allowed.",
                    segment
                ),
            });
        }
    }

    if branch_name.ends_with(".lock") {
        return Err(Error::InvalidRef {
            message: "Branch name cannot end with '.lock'".to_string(),
        });
    }

    if branch_name.eq("main") {
        return Err(Error::InvalidRef {
            message: "\"main\" is reserved for the default branch; use a different branch name"
                .to_string(),
        });
    }
    Ok(())
}

#[doc(hidden)]
pub const REFS_DIR: &str = "_refs";

// Nested branches cannot use these names because they overlap
// directories owned by their ancestors.
const DATASET_DIRS: &[&str] = &[
    DATA_DIR,
    VERSIONS_DIR,
    TRANSACTIONS_DIR,
    DELETIONS_DIR,
    INDICES_DIR,
    BLOBS_DIR,
    FRAG_REUSE_DIR,
];

fn is_dataset_dir(segment: &str) -> bool {
    DATASET_DIRS
        .iter()
        .any(|directory| segment.eq_ignore_ascii_case(directory))
        || is_mem_wal_dir_name(segment)
}

// Keep the portable admission limit for branch reference filenames. Local
// staging uses a fixed-length basename independent of the branch name.
const MAX_BRANCH_NAME_BYTES: usize = 211;

/// Restrict storage length and reserved directories only for new branches so
/// older branch names remain accessible.
///
/// The length budget is measured in bytes of the twice path-part encoded name,
/// not in characters. It is a portable admission policy for creation, not a
/// description of what every backend can physically store.
pub(crate) fn check_new_branch(branch_name: &str) -> Result<()> {
    check_valid_branch(branch_name)?;

    // Metadata encodes the whole name as one path part. The local atomic
    // writer encodes it again when constructing its staging path.
    let encoded_name = PathPart::from(branch_name);
    let storage_name_length = PathPart::from(encoded_name.as_ref()).as_ref().len();
    if storage_name_length > MAX_BRANCH_NAME_BYTES {
        return Err(Error::InvalidRef {
            message: format!(
                "Branch name '{}' uses {} bytes after storage path encoding; maximum is {} bytes",
                branch_name, storage_name_length, MAX_BRANCH_NAME_BYTES
            ),
        });
    }

    if let Some(segment) = branch_name
        .split('/')
        .skip(1)
        .find(|segment| is_dataset_dir(segment))
    {
        return Err(Error::InvalidRef {
            message: format!(
                "Branch '{}' cannot use reserved directory '{}' after the first segment",
                branch_name, segment
            ),
        });
    }
    Ok(())
}

pub fn check_valid_tag(s: &str) -> Result<()> {
    if s.is_empty() {
        return Err(Error::InvalidRef {
            message: "Ref cannot be empty".to_string(),
        });
    }

    if !s
        .chars()
        .all(|c| c.is_alphanumeric() || c == '.' || c == '-' || c == '_')
    {
        return Err(Error::InvalidRef {
            message: "Ref characters must be either alphanumeric, '.', '-' or '_'".to_string(),
        });
    }

    if s.starts_with('.') {
        return Err(Error::InvalidRef {
            message: "Ref cannot begin with a dot".to_string(),
        });
    }

    if s.ends_with('.') {
        return Err(Error::InvalidRef {
            message: "Ref cannot end with a dot".to_string(),
        });
    }

    if s.ends_with(".lock") {
        return Err(Error::InvalidRef {
            message: "Ref cannot end with .lock".to_string(),
        });
    }

    if s.contains("..") {
        return Err(Error::InvalidRef {
            message: "Ref cannot have two consecutive dots".to_string(),
        });
    }

    Ok(())
}

/// Refuse to start a clone or branch from a detached version.
///
/// A copy keeps its source's version number. A copy of a detached version
/// would therefore only have a detached manifest, which no reader resolves as
/// the copy's latest version: the copy could only be opened by naming that
/// detached version, and a later write to its URI would create an unrelated
/// dataset in its place.
#[doc(hidden)]
pub fn ensure_clone_source_attached(version: u64) -> Result<()> {
    if is_detached_version(version) {
        return Err(Error::invalid_input(format!(
            "cannot clone or branch from detached version {version}: detached versions are \
             not part of the dataset's history, so the copy would have no latest version. \
             Restore the detached version to make it the latest version, then clone or \
             branch from the restored version"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    mod branch_tags;
    mod tag_filter;

    #[cfg(any(feature = "gcp", feature = "azure"))]
    use lance_io::storage::{StorageOptionsAccessor, StorageParams, StorageRegistry};
    use lance_table::io::commit::ConditionalPutCommitHandler;
    use rstest::rstest;
    #[cfg(any(feature = "gcp", feature = "azure"))]
    use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
    #[cfg(any(feature = "gcp", feature = "azure"))]
    use wiremock::{
        Mock, MockServer, Request, ResponseTemplate,
        matchers::{header, method},
    };

    #[tokio::test]
    async fn test_read_listed_ref_skips_only_missing_records() {
        let found = read_listed_ref(|| async { Ok::<_, Error>(7) })
            .await
            .unwrap();
        assert_eq!(found, Some(7));

        let missing = read_listed_ref(|| async { Err::<u32, _>(Error::not_found("t.json")) })
            .await
            .unwrap();
        assert_eq!(missing, None);

        // Any other failure still fails the listing.
        let failed = read_listed_ref(|| async { Err::<u32, _>(Error::io("corrupt record")) }).await;
        assert!(failed.is_err());
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn test_read_listed_ref_retries_delete_pending_records() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        fn denied() -> Error {
            Error::io_source(Box::new(std::io::Error::from(ErrorKind::PermissionDenied)))
        }

        // Denied while the delete completes, then gone: the record is skipped.
        let attempts = AtomicUsize::new(0);
        let skipped = read_listed_ref(|| {
            let attempt = attempts.fetch_add(1, Ordering::SeqCst);
            async move {
                if attempt < 2 {
                    Err::<u32, _>(denied())
                } else {
                    Err(Error::not_found("t.json"))
                }
            }
        })
        .await
        .unwrap();
        assert_eq!(skipped, None);
        assert_eq!(attempts.load(Ordering::SeqCst), 3);

        // A denial that persists is a real permission error.
        let attempts = AtomicUsize::new(0);
        let failed = read_listed_ref(|| {
            attempts.fetch_add(1, Ordering::SeqCst);
            async { Err::<u32, _>(denied()) }
        })
        .await;
        assert!(failed.is_err());
        assert_eq!(attempts.load(Ordering::SeqCst), 11);
    }

    #[tokio::test]
    async fn duplicate_branch_paths_use_canonical_metadata_on_every_page() {
        let (store, base) = Storage::from_uri("memory:///table").await.unwrap();
        let root = BranchLocation {
            path: base.clone(),
            uri: "memory:///table".into(),
            branch: None,
        };
        let refs = Refs::new(store.clone(), Arc::new(ConditionalPutCommitHandler), root);
        let branches = refs.branches();
        let flat = branch_contents_path(&base, "a/b");
        let nested = base_branches_contents_path(&base).join("a").join("b.json");
        for (path, version) in [(&flat, 1), (&nested, 2)] {
            let contents = BranchContents {
                identifier: BranchIdentifier::new(&BranchIdentifier::main(), version),
                parent_branch: None,
                parent_version: version,
                create_at: 1,
                manifest_size: 12,
                metadata: HashMap::new(),
            };
            store
                .put(path, &serde_json::to_vec(&contents).unwrap())
                .await
                .unwrap();
        }
        assert_eq!(branches.fetch().await.unwrap().len(), 2);
        for (after, limit) in [(None, Some(1)), (None, Some(2)), (Some("a"), None)] {
            let (page, next) = branches.fetch_page(after, limit).await.unwrap();
            assert_eq!(page.len(), 1);
            assert_eq!(page[0].0, "a/b");
            assert_eq!(page[0].1.parent_version, 1);
            assert!(next.is_none());
        }

        let parent = branches.get("a/b").await.unwrap();
        let child = BranchContents {
            identifier: BranchIdentifier::new(&parent.identifier, 7),
            parent_branch: Some("a/b".into()),
            parent_version: 7,
            ..parent.clone()
        };
        store
            .put(
                &branch_contents_path(&base, "child"),
                &serde_json::to_vec(&child).unwrap(),
            )
            .await
            .unwrap();
        for err in [
            branches.deletion_blockers("a/b").await.unwrap_err(),
            branches.delete("a/b", false).await.unwrap_err(),
        ] {
            assert!(matches!(err, Error::RefConflict { .. }));
            assert!(
                err.to_string()
                    .contains("Conflicting branch metadata for a/b"),
                "{err}"
            );
        }
        assert_eq!(
            branches.get("a/b").await.unwrap().identifier,
            parent.identifier
        );

        store
            .put(&nested, &serde_json::to_vec(&parent).unwrap())
            .await
            .unwrap();
        let error = branches
            .delete_if_matches("a/b", &parent.identifier)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::RefConflict { .. }));
        assert!(
            error.to_string().contains("Multiple branch records"),
            "{error}"
        );
        assert_eq!(
            branches.deletion_blockers("a/b").await.unwrap().branches,
            [("child".to_string(), 7)]
        );
    }

    #[rstest]
    #[case::replace_metadata(false)]
    #[case::delete(true)]
    #[tokio::test]
    async fn test_stale_tag_update_on_conditional_store(
        #[case] delete: bool,
        #[values("memory", "shared-memory")] scheme: &str,
    ) {
        let uri = format!("{scheme}://stale-tag-{delete}/table");
        let (store, base) = Storage::from_uri(&uri).await.unwrap();
        // Each from_uri call creates an independent registry. Only shared-memory
        // resolves the same authority to the same backend across registries.
        let peer = if scheme == "shared-memory" {
            Storage::from_uri(&uri).await.unwrap().0
        } else {
            store.clone()
        };
        let root = BranchLocation {
            path: base,
            uri,
            branch: None,
        };
        let path = tag_path(&root.path, "release");
        store
            .put(&path, br#"{"version":1,"manifestSize":12}"#)
            .await
            .unwrap();
        let peer_refs = Refs::new(peer, Arc::new(ConditionalPutCommitHandler), root.clone());
        let refs = Refs::new(store.clone(), Arc::new(ConditionalPutCommitHandler), root);
        let tags = refs.tags();
        let (mut stale, update) = tags
            .read_for_update("release", TagRead::ForMutation)
            .await
            .unwrap();
        stale.version = 2;
        let metadata = HashMap::from([("owner".into(), "review".into())]);
        if delete {
            peer_refs.tags().delete("release").await.unwrap();
        } else {
            peer_refs
                .tags()
                .replace_metadata("release", metadata.clone())
                .await
                .unwrap();
        }
        let error = update.write(&store, "release", &stale).await.unwrap_err();
        assert!(matches!(error, Error::RefConflict { .. }), "{error}");
        assert!(error.to_string().contains("release"), "{error}");
        if delete {
            assert!(!store.exists(&path).await.unwrap());
        } else {
            let current = tags.get("release").await.unwrap();
            assert_eq!(current.version, 1);
            assert_eq!(current.metadata, metadata);
        }
    }

    #[rstest]
    fn test_ok_ref(
        #[values(
            "ref",
            "ref-with-dashes",
            "ref.extension",
            "ref_with_underscores",
            "v1.2.3-rc4"
        )]
        r: &str,
    ) {
        check_valid_tag(r).unwrap();
    }

    #[rstest]
    #[case::unicode("café", "café")]
    #[case::escaped_unicode("caf%C3%A9", "café")]
    #[case::adapter_escaped_unicode("caf%25C3%25A9", "café")]
    fn test_listed_tag_name(#[case] stem: &str, #[case] expected: &str) {
        assert_eq!(tag_name_from_selector(stem).unwrap(), expected);
    }

    /// Clients before the `main` alias was normalized on write stored the
    /// default branch as `"main"`. Cleanup only protects tags whose branch
    /// matches the dataset's (`None` on the default branch), so such a tag must
    /// read back on the default branch.
    #[tokio::test]
    async fn test_tag_stored_on_main_alias_reads_as_default_branch() {
        let (store, base) = Storage::from_uri("memory:///table").await.unwrap();
        let root = BranchLocation {
            path: base.clone(),
            uri: "memory:///table".into(),
            branch: None,
        };
        let refs = Refs::new(store.clone(), Arc::new(ConditionalPutCommitHandler), root);
        store
            .put(
                &tag_path(&base, "release"),
                br#"{"branch":"main","version":1,"manifestSize":12}"#,
            )
            .await
            .unwrap();

        let tags = refs.tags();
        assert_eq!(tags.get("release").await.unwrap().branch, None);
        assert_eq!(
            tags.observe("release").await.unwrap().contents().branch,
            None
        );
        assert_eq!(tags.list().await.unwrap()["release"].branch, None);
        let mut wrapped = store.as_ref().clone();
        wrapped.apply_wrapper(&lance_io::utils::tracking_store::IOTracker::default());
        let wrapped_refs = Refs::new(
            Arc::new(wrapped),
            refs.commit_handler.clone(),
            refs.root().unwrap(),
        );
        assert!(matches!(
            wrapped_refs.tags().observe("release").await,
            Err(Error::NotSupported { .. })
        ));
        assert_eq!(wrapped_refs.tags().get_version("release").await.unwrap(), 1);
    }

    #[tokio::test]
    async fn test_get_tag_written_with_other_spelling() {
        let (store, base) = Storage::from_uri("memory:///table").await.unwrap();
        let root = BranchLocation {
            path: base.clone(),
            uri: "memory:///table".into(),
            branch: None,
        };
        let refs = Refs::new(store.clone(), Arc::new(ConditionalPutCommitHandler), root);
        let tags = refs.tags();
        let dir = base_tags_path(&base);
        let records = [
            ("é.json", "%C3%A9", 1),
            ("%C3%A9.json", "é", 2),
            ("%25C3%25A9.json", "%25C3%25A9", 3),
        ];
        for (filename, _, version) in records {
            let path = dir.clone().join(PathPart::parse(filename).unwrap());
            let json = format!(r#"{{"version":{version},"manifestSize":12}}"#);
            store.put(&path, json.as_bytes()).await.unwrap();
        }
        let listed = tags.list().await.unwrap();
        assert_eq!(listed.len(), records.len());
        let mut cursor = None;
        for selector in ["%25C3%25A9", "%C3%A9", "é"] {
            let (page, next) = tags.fetch_page(cursor.as_deref(), Some(1)).await.unwrap();
            assert_eq!(page.len(), 1);
            assert_eq!(page[0].0, selector);
            assert_eq!(page[0].1.version, listed[selector].version);
            cursor = next;
        }
        assert!(cursor.is_none());
        for (_, selector, expected) in records {
            assert_eq!(listed[selector].version, expected);
            assert_eq!(tags.get_version(selector).await.unwrap(), expected);
        }
        tags.delete("é").await.unwrap();
        assert!(matches!(
            tags.get("é").await,
            Err(Error::RefNotFound { .. })
        ));
        assert!(matches!(
            tags.delete("é").await,
            Err(Error::RefNotFound { .. })
        ));
        for selector in ["%C3%A9", "%25C3%25A9"] {
            for result in [
                tags.observe(selector).await.map(drop),
                tags.create(selector, 1).await,
                tags.update(selector, 1).await,
                tags.replace_metadata(selector, HashMap::new()).await,
                tags.delete(selector).await,
            ] {
                assert!(matches!(result, Err(Error::InvalidRef { .. })));
            }
            assert_eq!(
                tags.get(selector).await.unwrap().version,
                listed[selector].version
            );
        }
    }

    #[rstest]
    #[case::invalid_utf8("%FF")]
    #[case::unnecessary_escape("caf%65")]
    #[case::extra_escape_layer("caf%2525C3%2525A9")]
    fn test_reject_invalid_tag_filename(#[case] stem: &str) {
        assert!(matches!(
            tag_name_from_selector(stem),
            Err(Error::InvalidRef { .. })
        ));
    }

    #[rstest]
    fn test_err_ref(
        #[values(
            "",
            "../ref",
            ".ref",
            "/ref",
            "@",
            "deeply/nested/ref",
            "nested//ref",
            "nested/ref",
            "nested\\ref",
            "ref*",
            "ref.lock",
            "ref/",
            "ref?",
            "ref@{ref",
            "ref[",
            "ref^",
            "~/ref",
            "ref.",
            "ref..ref"
        )]
        r: &str,
    ) {
        assert!(
            check_valid_tag(r)
                .err()
                .unwrap()
                .to_string()
                .contains("Ref is invalid: Ref")
        );
    }

    #[rstest]
    fn test_valid_branch_names(
        #[values(
            "feature/login",
            "bugfix/issue-123",
            "release/v1.2.3",
            "user/someone/my-feature",
            "normal",
            "with-dash",
            "with_underscore",
            "with.dot",
            ".hidden",
            "trailing.",
            "data",
            "_versions/child"
        )]
        branch_name: &str,
    ) {
        assert!(
            check_valid_branch(branch_name).is_ok(),
            "Branch name '{}' should be valid",
            branch_name
        );
        assert!(
            check_new_branch(branch_name).is_ok(),
            "Branch name '{}' should be creatable",
            branch_name
        );
    }

    #[rstest]
    #[case::data("outer/data")]
    #[case::data_case_alias("outer/Data")]
    #[case::versions("outer/_versions")]
    #[case::transactions("outer/_transactions")]
    #[case::deletions("outer/_deletions")]
    #[case::indices("outer/_indices")]
    #[case::blobs("outer/_blobs")]
    #[case::frag_reuse("outer/_fri")]
    #[case::mem_wal("outer/_mem_wal")]
    #[case::dir_id_mem_wal("outer/_a1b2c3d4_mem_wal")]
    #[case::below_a_nested_branch("a/b/_indices")]
    #[case::above_another_segment("a/data/b")]
    fn new_branch_cannot_nest_in_a_dataset_directory(#[case] branch_name: &str) {
        check_valid_branch(branch_name).unwrap();
        let error = check_new_branch(branch_name).unwrap_err();
        assert!(matches!(error, Error::InvalidRef { .. }), "{error}");
        assert!(error.to_string().contains("after the first segment"));
    }

    #[rstest]
    fn test_invalid_branch_names(
        #[values(
            "",
            "/start-with-slash",
            "end-with-slash/",
            "have//consecutive-slash",
            "have..dot-dot",
            "have\\backslash",
            "segment/",
            "/segment",
            "segment//empty",
            "name.lock",
            "bad@character",
            "bad segment"
        )]
        branch_name: &str,
    ) {
        assert!(
            check_valid_branch(branch_name).is_err(),
            "Branch name '{}' should be invalid",
            branch_name
        );
    }

    #[rstest]
    #[case::dot(".")]
    #[case::leading_dot_segment("./feature")]
    #[case::trailing_dot_segment("feature/.")]
    #[case::middle_dot_segment("feature/./child")]
    fn test_branch_dot_segments(#[case] branch_name: &str) {
        let error = check_valid_branch(branch_name).unwrap_err();
        assert!(matches!(error, Error::InvalidRef { .. }), "{error}");
        assert!(error.to_string().contains("'.' segment"));
    }

    #[rstest]
    #[case::ascii_boundary("x".repeat(211), true)]
    #[case::ascii_too_long("x".repeat(212), false)]
    #[case::reported_name("x".repeat(300), false)]
    #[case::nested_boundary(format!("{}/{}", "x".repeat(101), "y".repeat(105)), true)]
    #[case::nested_too_long(format!("{}/{}", "x".repeat(102), "y".repeat(105)), false)]
    #[case::unicode_boundary(format!("{}x", "é".repeat(21)), true)]
    #[case::unicode_too_long("é".repeat(22), false)]
    fn test_branch_name_storage_limits(#[case] branch_name: String, #[case] is_valid: bool) {
        check_valid_branch(&branch_name).unwrap();
        let result = check_new_branch(&branch_name);
        if is_valid {
            result.unwrap();
        } else {
            let error = result.unwrap_err();
            assert!(matches!(error, Error::InvalidRef { .. }), "{error}");
            assert!(error.to_string().contains("maximum is 211 bytes"));
        }
    }

    #[test]
    fn test_path_functions() {
        let base_path = Path::from("dataset");

        // Test base_tags_path
        let tags_path = base_tags_path(&base_path);
        assert_eq!(tags_path, Path::from("dataset/_refs/tags"));

        // Test base_branches_path
        let branches_path = base_branches_contents_path(&base_path);
        assert_eq!(branches_path, Path::from("dataset/_refs/branches"));

        // Test tag_path
        let tag_file_path = tag_path(&base_path, "v1.0.0");
        assert_eq!(tag_file_path, Path::from("dataset/_refs/tags/v1.0.0.json"));

        // Test branch_path
        let branch_file_path = branch_contents_path(&base_path, "feature");
        assert_eq!(
            branch_file_path,
            Path::from("dataset/_refs/branches/feature.json")
        );
    }

    #[tokio::test]
    async fn test_refs_from_traits() {
        // Test From<u64> for Ref
        let version_ref: Ref = 42u64.into();
        match version_ref {
            VersionNumber(version_number) => {
                assert_eq!(version_number, 42);
            }
            _ => panic!("Expected Version variant"),
        }

        // Test From<&str> for Ref
        let tag_ref: Ref = "test_tag".into();
        match tag_ref {
            Tag(name) => assert_eq!(name, "test_tag"),
            _ => panic!("Expected Tag variant"),
        }

        // Test From<(&str, u64)> for Ref
        let branch_ref: Ref = ("test_branch", 10u64).into();
        match branch_ref {
            Version(name, version) => {
                assert_eq!(name.unwrap(), "test_branch");
                assert_eq!(version, Some(10));
            }
            _ => panic!("Expected Branch variant"),
        }
    }

    #[tokio::test]
    async fn test_branch_contents_serialization() {
        let branch_contents = BranchContents {
            parent_branch: Some("main".to_string()),
            identifier: BranchIdentifier::missing_identifier_sentinel(),
            parent_version: 42,
            create_at: 1234567890,
            manifest_size: 1024,
            metadata: HashMap::from([("description".to_string(), "production branch".to_string())]),
        };

        // Test serialization
        let json = serde_json::to_string(&branch_contents).unwrap();
        assert!(json.contains("parentBranch"));
        assert!(json.contains("parentVersion"));
        assert!(json.contains("createAt"));
        assert!(json.contains("manifestSize"));
        assert!(json.contains("metadata"));

        // Test deserialization
        let deserialized: BranchContents = serde_json::from_str(&json).unwrap();
        assert_eq!(deserialized.parent_branch, branch_contents.parent_branch);
        assert_eq!(deserialized.parent_version, branch_contents.parent_version);
        assert_eq!(deserialized.create_at, branch_contents.create_at);
        assert_eq!(deserialized.manifest_size, branch_contents.manifest_size);
        assert_eq!(deserialized.metadata, branch_contents.metadata);

        // Backward compatibility: older serialized content does not include metadata.
        let legacy_json = r#"{"parentBranch":"main","parentVersion":42,"createAt":1234567890,"manifestSize":1024}"#;
        let legacy_deserialized: BranchContents = serde_json::from_str(legacy_json).unwrap();
        assert!(legacy_deserialized.metadata.is_empty());
    }

    #[tokio::test]
    async fn test_branch_synthetic_uuid_is_stable() {
        let legacy_json = r#"{"parentBranch":"main","parentVersion":42,"createAt":1234567890,"manifestSize":1024}"#;
        let (store, _) = Storage::from_uri("memory:///").await.unwrap();
        let base_path = Path::from("dataset");
        let first_path = branch_contents_path(&base_path, "legacy_branch");
        store
            .put(&first_path, legacy_json.as_bytes())
            .await
            .unwrap();
        let second_path = branch_contents_path(&base_path, "legacy_branch_other");
        store
            .put(&second_path, legacy_json.as_bytes())
            .await
            .unwrap();

        store.io_stats_incremental();
        let first = BranchContents::from_path(&first_path, &store, "legacy_branch")
            .await
            .unwrap();
        assert_eq!(store.io_stats_incremental().read_iops, 1);
        let second = BranchContents::from_path(&first_path, &store, "legacy_branch")
            .await
            .unwrap();
        assert_eq!(first.identifier, second.identifier);
        assert_ne!(
            first.identifier,
            BranchIdentifier::missing_identifier_sentinel()
        );
        assert_eq!(first.identifier.version_mapping[0].1.len(), 32);
        assert!(
            first.identifier.version_mapping[0]
                .1
                .chars()
                .all(|ch| ch.is_ascii_hexdigit() && !ch.is_ascii_uppercase())
        );

        let other = BranchContents::from_path(&second_path, &store, "legacy_branch_other")
            .await
            .unwrap();
        assert_ne!(first.identifier, other.identifier);
    }

    #[tokio::test]
    async fn test_tag_contents_serialization() {
        let tag_contents = TagContents {
            branch: Some("feature".to_string()),
            version: 10,
            created_at: Some(chrono::DateTime::from_timestamp(1_234_567_000, 456_000_000).unwrap()),
            updated_at: Some(chrono::DateTime::from_timestamp(1_234_567_890, 123_000_000).unwrap()),
            manifest_size: 2048,
            metadata: HashMap::from([("channel".to_string(), "release".to_string())]),
        };

        // Test serialization
        let json = serde_json::to_string(&tag_contents).unwrap();
        assert!(json.contains("branch"));
        assert!(json.contains("version"));
        assert!(json.contains("createdAt"));
        assert!(json.contains("updatedAt"));
        assert!(json.contains("manifestSize"));
        assert!(json.contains("metadata"));

        // Test deserialization
        let deserialized: TagContents = serde_json::from_str(&json).unwrap();
        assert_eq!(deserialized.branch, tag_contents.branch);
        assert_eq!(deserialized.version, tag_contents.version);
        assert_eq!(deserialized.created_at, tag_contents.created_at);
        assert_eq!(deserialized.updated_at, tag_contents.updated_at);
        assert_eq!(deserialized.manifest_size, tag_contents.manifest_size);
        assert_eq!(deserialized.metadata, tag_contents.metadata);

        let tag_contents_without_created_at = TagContents {
            branch: Some("feature".to_string()),
            version: 10,
            created_at: None,
            updated_at: Some(chrono::DateTime::from_timestamp(1_234_567_890, 123_000_000).unwrap()),
            manifest_size: 2048,
            metadata: HashMap::new(),
        };
        let json_without_created_at =
            serde_json::to_string(&tag_contents_without_created_at).unwrap();
        assert!(!json_without_created_at.contains("createdAt"));
        assert!(json_without_created_at.contains("updatedAt"));

        // Backward compatibility: older serialized content does not include timestamps or metadata.
        let legacy_json = r#"{"branch":"feature","version":10,"manifestSize":2048}"#;
        let legacy_deserialized: TagContents = serde_json::from_str(legacy_json).unwrap();
        assert_eq!(legacy_deserialized.created_at, None);
        assert_eq!(legacy_deserialized.updated_at, None);
        assert!(legacy_deserialized.metadata.is_empty());

        let legacy_updated_only_json = r#"{"branch":"feature","version":10,"updatedAt":"2009-02-13T23:31:30.123Z","manifestSize":2048}"#;
        let legacy_updated_only_deserialized: TagContents =
            serde_json::from_str(legacy_updated_only_json).unwrap();
        assert_eq!(legacy_updated_only_deserialized.created_at, None);
        assert_eq!(
            legacy_updated_only_deserialized.updated_at,
            Some(chrono::DateTime::from_timestamp(1_234_567_890, 123_000_000).unwrap())
        );
        assert!(legacy_updated_only_deserialized.metadata.is_empty());
    }

    #[rstest]
    #[case("feature/auth", &["feature/auth/sub"], ExpectedCleanup::Selective("feature/auth"))]
    #[case("feature", &["feature/sub1", "feature/sub2"], ExpectedCleanup::Selective("feature"))]
    #[case("a/b", &["a/b/c", "b/c/d"], ExpectedCleanup::Selective("a/b"))]
    #[case::literal_main_prefix("main/experiment", &[], ExpectedCleanup::Selective("main/experiment"))]
    #[case::literal_main("main", &[], ExpectedCleanup::Selective(MAIN_BRANCH))]
    #[case("a", &["a"], ExpectedCleanup::Skip)]
    #[case("feature/auth", &["feature/login", "feature/signup"], ExpectedCleanup::Selective("feature/auth"))]
    #[case("feature/sub", &["feature", "other"], ExpectedCleanup::Selective("feature/sub"))]
    #[case("very/long/common/prefix/branch1", &["very/long/common/prefix/branch2"], ExpectedCleanup::Selective("very/long/common/prefix/branch1"))]
    #[case("feature/auth/module", &["feature/other"], ExpectedCleanup::Selective("feature/auth/module"))]
    #[case("feature/dev", &["bugfix", "hotfix"], ExpectedCleanup::Selective("feature/dev"))]
    #[case("branch1", &["dev/branch2", "feature/nathan/branch3", "branch4"], ExpectedCleanup::Selective("branch1"))]
    #[case::data_directory_of_a_remaining_parent("outer/data", &["outer"], ExpectedCleanup::Skip)]
    #[case::dir_id_mem_wal_directory_of_a_remaining_parent("outer/_a1b2c3d4_mem_wal", &["outer"], ExpectedCleanup::Skip)]
    #[case::versions_directory_of_a_nested_parent("a/b/_versions", &["a", "a/b", "c"], ExpectedCleanup::Skip)]
    #[case::inside_the_data_directory_of_a_remaining_ancestor("a/data/x", &["a", "a/data/y"], ExpectedCleanup::Skip)]
    #[case::directory_name_without_a_remaining_parent("outer/data", &["other"], ExpectedCleanup::Selective("outer/data"))]
    #[case::ordinary_name_below_a_directory_name("outer/data/x", &["outer/data"], ExpectedCleanup::Selective("outer/data/x"))]
    fn test_get_cleanup_path(
        #[case] branch_to_delete: &str,
        #[case] remaining_branches: &[&str],
        #[case] expected: ExpectedCleanup,
    ) {
        let dataset_root_dir = "file:///var/balabala/dataset1".to_string();
        let base_location = BranchLocation {
            path: Path::from(format!("{}/tree/random_branch", dataset_root_dir.as_str())),
            uri: format!("{}/tree/random_branch", dataset_root_dir.as_str()),
            branch: Some("random_branch".to_string()),
        };

        let result =
            Branches::get_cleanup_path(branch_to_delete, remaining_branches, &base_location)
                .unwrap();

        match (expected, result) {
            (ExpectedCleanup::Skip, BranchCleanup::Skip) => {}
            (ExpectedCleanup::Selective(relative), BranchCleanup::Selective(actual)) => {
                let expected = if relative == MAIN_BRANCH {
                    base_location
                        .find_main()
                        .unwrap()
                        .path
                        .join(BRANCH_DIR)
                        .join(MAIN_BRANCH)
                } else {
                    base_location.find_branch(Some(relative)).unwrap().path
                };
                assert_eq!(actual, expected);
            }
            (expected, actual) => {
                panic!(
                    "Expected {:?} but got {:?} for branch {}",
                    expected, actual, branch_to_delete
                );
            }
        }
    }

    #[derive(Debug)]
    enum ExpectedCleanup {
        Skip,
        Selective(&'static str),
    }

    /// Build a reusable mocked BranchContents map mirroring cleanup::lineage_tests::build_lineage_datasets.
    ///
    /// Structure:
    ///    main:v1 ──▶ branch1:v1 ──▶ dev/branch2:v2 ──▶ feature/nathan/branch3:v3
    ///        │
    ///    (main:v2) ──▶ branch4:v2
    ///
    /// Notes:
    /// - The "main" root is virtual (no BranchContents entry).
    /// - Version numbers are representative and monotonically increasing along the chain.
    /// - Tests reuse this builder to ensure consistent lineage and deterministic assertions.
    fn build_mock_branch_contents() -> HashMap<String, BranchContents> {
        fn build(
            parent_name: Option<&str>,
            parent_branch: Option<&BranchContents>,
            parent_ver: u64,
        ) -> BranchContents {
            let parent_branch_id = if let Some(parent_branch) = parent_branch {
                parent_branch.identifier.clone()
            } else {
                BranchIdentifier::main()
            };
            BranchContents {
                parent_branch: parent_name.map(String::from),
                identifier: BranchIdentifier::new(&parent_branch_id, parent_ver),
                parent_version: parent_ver,
                create_at: 0,
                manifest_size: 1,
                metadata: HashMap::new(),
            }
        }
        let mut contents = HashMap::new();
        contents.insert("branch1".to_string(), build(None, None, 1));
        contents.insert(
            "dev/branch2".to_string(),
            build(Some("branch1"), contents.get("branch1"), 2),
        );
        contents.insert(
            "feature/nathan/branch3".to_string(),
            build(Some("dev/branch2"), contents.get("dev/branch2"), 3),
        );
        contents.insert("branch4".to_string(), build(None, None, 5));
        contents
    }

    #[test]
    fn test_collect_children_for_branch3() {
        let all_branches = build_mock_branch_contents();
        let root_id = all_branches
            .get("feature/nathan/branch3")
            .unwrap()
            .identifier
            .clone();
        assert!(
            root_id
                .collect_referenced_versions(&all_branches)
                .is_empty()
        );
    }

    #[test]
    fn test_collect_children_for_branch2() {
        let all_branches = build_mock_branch_contents();
        let root_id = all_branches.get("dev/branch2").unwrap().identifier.clone();
        let children = root_id.collect_referenced_versions(&all_branches);

        assert_eq!(children.len(), 1);
        assert_eq!(children[0].0.as_str(), "feature/nathan/branch3");
        assert_eq!(children[0].1, 3);
    }

    #[test]
    fn test_collect_children_for_branch1() {
        let all_branches = build_mock_branch_contents();
        let root_id = all_branches.get("branch1").unwrap().identifier.clone();
        let children = root_id.collect_referenced_versions(&all_branches);

        assert_eq!(children.len(), 2);
        assert_eq!(children[0].0.as_str(), "feature/nathan/branch3");
        assert_eq!(children[1].0.as_str(), "dev/branch2");
        assert_eq!(children[0].1, 2);
        assert_eq!(children[1].1, 2);
    }

    #[test]
    fn test_collect_children_for_main() {
        let all_branches = build_mock_branch_contents();
        let root_id = BranchIdentifier::main();
        let children = root_id.collect_referenced_versions(&all_branches);

        assert_eq!(children.len(), 4);
        assert_eq!(children[0].0.as_str(), "branch4");
        assert_eq!(children[1].0.as_str(), "feature/nathan/branch3");
        assert_eq!(children[2].0.as_str(), "dev/branch2");
        assert_eq!(children[3].0.as_str(), "branch1");
        assert_eq!(children[0].1, 5);
        assert_eq!(children[1].1, 1);
        assert_eq!(children[2].1, 1);
        assert_eq!(children[3].1, 1);
    }

    fn build_legacy_branch(
        name: &str,
        parent_branch: Option<&str>,
        parent_version: u64,
    ) -> BranchContents {
        BranchContents {
            parent_branch: parent_branch.map(String::from),
            identifier: BranchIdentifier::synthetic_identifier(
                name,
                parent_branch,
                parent_version,
                0,
            ),
            parent_version,
            create_at: 0,
            manifest_size: 1,
            metadata: HashMap::new(),
        }
    }

    /// `legacy` and `legacy/child` have no stored identifier; `new_child` was created from
    /// `legacy` after identifiers were introduced.
    ///
    ///    main:v3 ──▶ legacy ─┬─ legacy:v2 ──▶ legacy/child
    ///                        └─ legacy:v4 ──▶ new_child
    fn build_legacy_branch_contents() -> HashMap<String, BranchContents> {
        let mut contents = HashMap::new();
        contents.insert("legacy".to_string(), build_legacy_branch("legacy", None, 3));
        contents.insert(
            "legacy/child".to_string(),
            build_legacy_branch("legacy/child", Some("legacy"), 2),
        );
        let new_child = BranchContents {
            identifier: BranchIdentifier::new(&contents["legacy"].identifier, 4),
            ..build_legacy_branch("new_child", Some("legacy"), 4)
        };
        contents.insert("new_child".to_string(), new_child);
        contents
    }

    #[rstest]
    #[case::main(None, &[("legacy", 3), ("legacy/child", 3), ("new_child", 3)])]
    #[case::legacy(Some("legacy"), &[("legacy/child", 2), ("new_child", 4)])]
    #[case::legacy_child(Some("legacy/child"), &[])]
    #[case::new_child(Some("new_child"), &[])]
    fn test_collect_children_for_legacy_branches(
        #[case] branch: Option<&str>,
        #[case] expected: &[(&str, u64)],
    ) {
        let all_branches = build_legacy_branch_contents();
        let root_id = branch.map_or_else(BranchIdentifier::main, |name| {
            all_branches[name].identifier.clone()
        });
        let mut children = root_id.collect_referenced_versions(&all_branches);
        children.sort();
        let expected = expected
            .iter()
            .map(|(name, version)| (name.to_string(), *version))
            .collect::<Vec<_>>();
        assert_eq!(children, expected);
    }

    #[test]
    fn test_collect_children_for_legacy_branch_cycle() {
        // Deleting a branch and reusing its name can leave `parent_branch` links in a cycle.
        // Neither branch leads back to main, so the walk must stop and report nothing.
        let all_branches = HashMap::from([
            ("a".to_string(), build_legacy_branch("a", Some("b"), 1)),
            ("b".to_string(), build_legacy_branch("b", Some("a"), 2)),
        ]);
        assert!(
            BranchIdentifier::main()
                .collect_referenced_versions(&all_branches)
                .is_empty()
        );
        // A branch never references itself, even when the cycle leads back to it.
        let a_id = all_branches["a"].identifier.clone();
        assert_eq!(
            a_id.collect_referenced_versions(&all_branches),
            vec![("b".to_string(), 2)]
        );
    }

    #[cfg(unix)]
    #[rstest]
    #[case::replace(false)]
    #[case::delete(true)]
    #[tokio::test]
    async fn test_branch_metadata_mutation_respects_local_lock(#[case] delete: bool) {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let (store, base) = Storage::from_uri(uri).await.unwrap();
        let root = BranchLocation {
            path: base,
            uri: uri.to_string(),
            branch: None,
        };
        let refs = Refs::new(
            store.clone(),
            Arc::new(ConditionalPutCommitHandler),
            root.clone(),
        );
        let branches = refs.branches();
        let branch_file = branches.contents_path(&root.path, "dev");
        let contents = BranchContents {
            parent_branch: None,
            identifier: BranchIdentifier::main(),
            parent_version: 1,
            create_at: 0,
            manifest_size: 12,
            metadata: HashMap::new(),
        };
        store
            .put(&branch_file, &serde_json::to_vec_pretty(&contents).unwrap())
            .await
            .unwrap();

        let local = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(lance_io::local::path_to_filesystem(&branch_file).unwrap())
            .unwrap();
        local.try_lock().unwrap();
        let metadata = HashMap::from([("owner".to_string(), "new".to_string())]);
        let result = if delete {
            branches.delete("dev", false).await
        } else {
            branches.replace_metadata("dev", metadata.clone()).await
        };
        assert!(
            matches!(result, Err(Error::RefConflict { .. })),
            "{result:?}"
        );
        assert!(branches.get("dev").await.unwrap().metadata.is_empty());

        drop(local);
        if delete {
            branches.delete("dev", false).await.unwrap();
            assert!(!store.exists(&branch_file).await.unwrap());
        } else {
            branches
                .replace_metadata("dev", metadata.clone())
                .await
                .unwrap();
            assert_eq!(branches.get("dev").await.unwrap().metadata, metadata);
        }
    }

    /// Mirrors the tag stale-update test: the branch contents update handle is
    /// bound to the generation it read, so a write racing a concurrent
    /// mutation fails with a conflict instead of clobbering it — and a stale
    /// write cannot resurrect a branch whose contents file was deleted in
    /// the window.
    #[rstest]
    #[case::replace_metadata(false)]
    #[case::delete(true)]
    #[tokio::test]
    async fn test_stale_branch_update_on_conditional_store(
        #[case] delete: bool,
        #[values("memory", "shared-memory")] scheme: &str,
    ) {
        let uri = format!("{scheme}://stale-branch-{delete}/table");
        let (store, base) = Storage::from_uri(&uri).await.unwrap();
        let peer = if scheme == "shared-memory" {
            Storage::from_uri(&uri).await.unwrap().0
        } else {
            // Each from_uri call for "memory" creates an independent store;
            // reuse the instance to reach the same backend.
            store.clone()
        };
        let root = BranchLocation {
            path: base,
            uri,
            branch: None,
        };
        let branch_file = branch_contents_path(&root.path, "dev");
        let contents = BranchContents {
            parent_branch: None,
            identifier: BranchIdentifier::main(),
            parent_version: 1,
            create_at: 0,
            manifest_size: 12,
            metadata: HashMap::new(),
        };
        store
            .put(&branch_file, &serde_json::to_vec_pretty(&contents).unwrap())
            .await
            .unwrap();

        let peer_refs = Refs::new(peer, Arc::new(ConditionalPutCommitHandler), root.clone());
        let refs = Refs::new(store.clone(), Arc::new(ConditionalPutCommitHandler), root);
        let branches = refs.branches();
        let (mut stale, update) = branches.read_for_update("dev").await.unwrap();
        stale.manifest_size = 13;
        let metadata = HashMap::from([("owner".to_string(), "review".to_string())]);
        if delete {
            peer_refs.branches().delete("dev", false).await.unwrap();
        } else {
            peer_refs
                .branches()
                .replace_metadata("dev", metadata.clone())
                .await
                .unwrap();
        }
        let error = update.write(&store, "dev", &stale).await.unwrap_err();
        assert!(matches!(error, Error::RefConflict { .. }), "{error}");
        assert!(error.to_string().contains("dev"), "{error}");
        if delete {
            assert!(
                !store.exists(&branch_file).await.unwrap(),
                "the stale write must not resurrect a deleted branch"
            );
        } else {
            let current = branches.get("dev").await.unwrap();
            assert_eq!(current.manifest_size, 12);
            assert_eq!(current.metadata, metadata);
        }
    }

    #[cfg(any(feature = "gcp", feature = "azure"))]
    #[rstest]
    #[cfg_attr(
        feature = "gcp",
        case::gcs("gs://bucket/table", "x-goog-if-generation-match", "17")
    )]
    #[cfg_attr(
        feature = "azure",
        case::azure("az://container/table", "if-match", "\"write-17\"")
    )]
    #[tokio::test]
    async fn test_stale_branch_update_after_cloud_delete(
        #[case] uri: &str,
        #[case] condition: &str,
        #[case] validator: &str,
    ) {
        let server = MockServer::start().await;
        let params = StorageParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([
                    ("google_base_url".into(), server.uri()),
                    ("google_storage_token".into(), "token".into()),
                    ("azure_storage_account_name".into(), "account".into()),
                    ("azure_storage_endpoint".into(), server.uri()),
                    ("azure_skip_signature".into(), "true".into()),
                    ("allow_http".into(), "true".into()),
                    ("use_opendal".into(), "false".into()),
                ]),
            ))),
            ..Default::default()
        };
        let (store, base) =
            Storage::from_uri_and_params(Arc::new(StorageRegistry::default()), uri, &params)
                .await
                .unwrap();
        let root = BranchLocation {
            path: base,
            uri: uri.to_string(),
            branch: None,
        };
        let refs = Refs::new(
            store.clone(),
            Arc::new(ConditionalPutCommitHandler),
            root.clone(),
        );
        let branches = refs.branches();
        let branch_file = branches.contents_path(&root.path, "dev");
        let contents = serde_json::to_vec(&BranchContents {
            parent_branch: None,
            identifier: BranchIdentifier::main(),
            parent_version: 1,
            create_at: 0,
            manifest_size: 12,
            metadata: HashMap::new(),
        })
        .unwrap();

        let metadata = ResponseTemplate::new(200)
            .insert_header("last-modified", "Tue, 05 Nov 2024 15:01:15 GMT")
            .insert_header("etag", "\"write-17\"")
            .insert_header("x-goog-generation", "17");
        let exists = Arc::new(AtomicBool::new(true));
        let head_exists = exists.clone();
        let head = metadata
            .clone()
            .insert_header("content-length", contents.len().to_string());
        Mock::given(method("HEAD"))
            .respond_with(move |_: &Request| {
                if head_exists.load(AtomicOrdering::Relaxed) {
                    head.clone()
                } else {
                    ResponseTemplate::new(404)
                }
            })
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .respond_with(metadata.set_body_bytes(contents))
            .mount(&server)
            .await;
        Mock::given(method("PUT"))
            .and(header(condition, validator))
            .respond_with(ResponseTemplate::new(412))
            .with_priority(1)
            .expect(1)
            .mount(&server)
            .await;
        let put_exists = exists.clone();
        Mock::given(method("PUT"))
            .respond_with(move |_: &Request| {
                put_exists.store(true, AtomicOrdering::Relaxed);
                ResponseTemplate::new(200)
                    .insert_header("etag", "\"write-18\"")
                    .insert_header("x-goog-generation", "18")
            })
            .with_priority(2)
            .mount(&server)
            .await;

        let (mut stale, update) = branches.read_for_update("dev").await.unwrap();
        // Model a peer removing the object after we captured its generation.
        exists.store(false, AtomicOrdering::Relaxed);
        assert!(!store.exists(&branch_file).await.unwrap());

        stale.metadata = HashMap::from([("owner".to_string(), "stale".to_string())]);
        let result = update.write(&store, "dev", &stale).await;
        assert!(
            matches!(&result, Err(Error::RefConflict { .. })),
            "{result:?}"
        );
        assert!(result.unwrap_err().to_string().contains("dev"));
        assert!(!store.exists(&branch_file).await.unwrap());
    }
}
