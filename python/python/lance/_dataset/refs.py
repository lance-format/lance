# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""Dataset tag, branch, and version metadata objects."""

from __future__ import annotations

import operator
from datetime import datetime
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple, TypedDict, cast

if TYPE_CHECKING:
    from ..lance import TagSnapshot, _Dataset


class Tag(TypedDict):
    branch: Optional[str]
    version: int
    created_at: Optional[datetime]
    updated_at: Optional[datetime]
    manifest_size: int
    metadata: Dict[str, str]


class Branch(TypedDict):
    parent_branch: Optional[str]
    branch_identifier: List[Tuple[int, str]]
    parent_version: int
    create_at: int
    manifest_size: int
    metadata: Dict[str, str]


class BranchDeletionBlockers(TypedDict):
    """References and the versions they pin on the branch under inspection."""

    branches: list[tuple[str, int]]
    tags: list[tuple[str, int]]


class BranchDeletionInspection(BranchDeletionBlockers):
    """Blockers and the branch generation observed in the same lineage scan."""

    branch_identifier: list[tuple[int, str]]


class Version(TypedDict):
    version: int
    timestamp: int | datetime
    metadata: Dict[str, str]
    #: Size of this version's manifest file, in bytes, or ``None`` when the
    #: commit handler could not report the size. The manifest grows with the
    #: number of columns and fragments, so this is useful for observing
    #: metadata amplification in wide tables.
    manifest_size: int | None


def _timestamp_from_nanos(ts_nanos: int) -> datetime:
    # TODO: python datetime supports only microsecond precision. When a
    # separate Version object is implemented, expose the precise timestamp
    # (ns) to python. delta() treats this floored value as the microsecond
    # boundary, so passing it back still names this version.
    # replace() keeps the fold that marks the second pass through a repeated
    # local hour, which adding a timedelta would reset.
    return datetime.fromtimestamp(ts_nanos // 1_000_000_000).replace(
        microsecond=ts_nanos % 1_000_000_000 // 1_000
    )


def _convert_version_timestamp(version: Version) -> Version:
    version["timestamp"] = _timestamp_from_nanos(cast("int", version["timestamp"]))
    return version


class TransactionSummary(TypedDict):
    """A retained version and selected transaction properties."""

    version: int
    timestamp: int | datetime
    operation: str | None
    transaction_properties: dict[str, str]


class TransactionHistoryPage(TypedDict):
    """Descending retained versions and inclusive gaps in the scanned interval."""

    entries: list[TransactionSummary]
    gaps: list[tuple[int, int]]


class VersionRef(TypedDict):
    version: int


def _page_limit(limit: int) -> int:
    if isinstance(limit, bool):
        raise TypeError("limit must be an integer, got bool")
    limit = operator.index(limit)
    if limit < 0:
        raise ValueError(f"limit must be non-negative, got {limit}")
    return limit


class Tags:
    """
    Dataset tag manager.
    """

    def __init__(self, dataset: _Dataset):
        self._ds = dataset

    def observe(self, tag: str) -> TagSnapshot:
        """Read a tag and retain its generation for a later update or deletion.

        Inspect ``contents``, then call ``update(reference)`` to retain metadata or
        ``publish(target, metadata)`` to replace it together with the reference.
        Pass a checked-out LanceDataset from the same table and keep it unchanged
        during validation and publication. An empty dict clears the metadata.
        On supported local Unix filesystems, ``release.delete()`` removes only
        the observed generation. Other stores raise NotImplementedError on
        deletion and leave the tag intact. Deletion consumes the observation
        even on failure. Check the current tag after an I/O error.
        An intervening write or deletion raises ValueError. Call ``close()``
        to abandon an observation and release its local file descriptor.
        Observations are process-local. Native memory, supported Unix filesystems,
        and native GCS and Azure using the default HTTP transport support them.
        Other stores raise NotImplementedError.
        Local writers must use Lance's inode coordination. Cloud updates must fit
        the configured single PUT threshold (``LANCE_INITIAL_UPLOAD_SIZE``).
        If a cloud response is lost, the update may already be visible. Read the
        tag again before deciding whether to promote it.

        Examples
        --------
        .. code-block:: python

            release = ds.tags.observe("release")
            try:
                if release.contents["version"] == 1:
                    target = ds.checkout_version(2)
                    if validate(target):
                        release.publish(target, {"qa": "passed"})
            finally:
                release.close()
        """
        return self._ds.observe_tag(tag)

    def get(self, tag: str) -> Tag:
        """
        Get metadata for a dataset tag by name without listing all tags.

        Parameters
        ----------
        tag: str
            A tag name or an escaped key from :meth:`list` for a historical
            record written through a different S3 adapter.

        Returns
        -------
        Tag
            Tag metadata with the same fields as the values returned by
            :meth:`list`, including the referenced branch, version, timestamps,
            manifest size, and attached metadata.

        Raises
        ------
        ValueError
            If the tag does not exist or its name is invalid.

        Examples
        --------
        >>> import tempfile
        >>> import lance
        >>> import pyarrow as pa
        >>> with tempfile.TemporaryDirectory() as uri:
        ...     ds = lance.write_dataset(pa.table({"id": [1, 2]}), uri)
        ...     ds.tags.create("v1", 1)
        ...     ds.tags.get("v1")["version"]
        1
        """
        return self._ds.get_tag(tag)

    def list(self) -> dict[str, Tag]:
        """
        List all dataset tags.

        Returns
        -------
        dict[str, Tag]
            A dictionary mapping tag names to tag metadata, including the
            referenced branch, version, timestamps, manifest size, and any
            attached metadata. If two historical S3 records have the same name,
            the other record has an escaped key accepted by :meth:`get`.
        """
        return self._ds.tags()

    def list_page(
        self, limit: int, *, start_after: str | None = None
    ) -> tuple[dict[str, Tag], str | None]:
        """Read up to ``limit`` tags in ascending name order.

        Return a dictionary and an exclusive continuation key. Pass the key
        unchanged as ``start_after`` until it is ``None``. Keys include escaped
        selectors for historical tags, as in :meth:`list`. If a selected tag
        disappears before it can be read, the request fails.

        Each call lists current names and reads metadata only for the selected
        keys. Concurrent changes can affect later pages. A zero limit returns
        an empty page and no continuation without listing names.

        Examples
        --------
        >>> import lance
        >>> import pyarrow as pa
        >>> ds = lance.write_dataset(pa.table({"id": [1]}), "memory://")
        >>> ds.tags.create("beta", 1)
        >>> ds.tags.create("alpha", 1)
        >>> first, cursor = ds.tags.list_page(1)
        >>> last, cursor = ds.tags.list_page(1, start_after=cursor)
        >>> list(first), list(last), cursor
        (['alpha'], ['beta'], None)
        """
        return self._ds.tags_page(_page_limit(limit), start_after)

    def get_version(self, tag: str) -> int:
        """
        Get the version of a specific tag by name.

        Parameters
        ----------
        tag: str
            A tag name or an escaped key accepted by :meth:`get`.

        Returns
        -------
        int
            The version number of the tag.

        Raises
        ------
        ValueError
            If the tag does not exist. Use :meth:`list` to check for presence.
        """
        return self._ds.get_version(tag)

    def list_ordered(self, order: Optional[str] = None) -> List[Tuple[str, Tag]]:
        """
        List all dataset tags.

        Parameters
        ----------
        order: str, optional
            The order in which to return the tags.
            "asc" or "desc" can be used to specify the order explicitly.
            default 'desc'.

        Returns
        -------
        List[Tuple[str, Tag]]
            An ordered list of tuples mapping tag names to its `Tag` metadata.
        """
        return self._ds.tags_ordered(order)

    def create(
        self,
        tag: str,
        reference: Optional[int | str | Tuple[Optional[str], Optional[int]]] = None,
        *,
        metadata: Optional[Dict[str, str]] = None,
    ) -> None:
        """
        Create a tag for a given dataset version.

        Parameters
        ----------
        tag: str,
            The name of the tag to create. This name must be unique among all tag
            names for the dataset.
        reference : int, str or Tuple[Optional[str], Optional[int]]
            Omitting the reference uses the checked-out snapshot and fails if
            that version has been removed or replaced.
            An integer specifies a version number in the current branch; a string
            specifies a tag name; a Tuple[Optional[str], Optional[int]] specifies
            a version number in a specified branch. (None, None) means the latest
            version_number on the default branch. ``("main", version)`` is an
            explicit alias for the default branch in this reference context.
        metadata : dict[str, str], optional
            Metadata stored with the tag when it is created.

        Examples
        --------
        .. code-block:: python

            ds.tags.create("release", metadata={"owner": "analytics"})
        """
        self._ds.create_tag(tag, reference, metadata=metadata)

    def delete(self, tag: str) -> None:
        """
        Delete tag from the dataset.

        Parameters
        ----------
        tag: str,
            The name of the tag to delete.

        """
        self._ds.delete_tag(tag)

    def update(
        self,
        tag: str,
        reference: Optional[int | str | Tuple[Optional[str], Optional[int]]] = None,
    ) -> None:
        """
        Update tag to a new version.

        Parameters
        ----------
        tag: str,
            The name of the tag to update.
        reference : int, str or Tuple[Optional[str], Optional[int]]
            Omitting the reference uses the checked-out snapshot and fails if
            that version has been removed or replaced.
            An integer specifies a version number in the current branch; a string
            specifies a tag name; a Tuple[Optional[str], Optional[int]] specifies
            a version number in a specified branch. (None, None) means the latest
            version_number on the default branch. ``("main", version)`` is an
            explicit alias for the default branch in this reference context.
        """
        self._ds.update_tag(tag, reference)

    def replace_metadata(self, tag: str, metadata: Dict[str, str]) -> None:
        """
        Replace metadata for an existing tag.

        This replaces the entire metadata map instead of merging with existing
        keys. It does not change the tag reference, and it does not update
        `updated_at`. `updated_at` only changes when `update()` moves the tag
        to a different reference.
        """
        self._ds.replace_tag_metadata(tag, metadata)


class Branches:
    """
    Dataset branch manager.
    """

    def __init__(self, dataset: _Dataset):
        self._ds = dataset

    def get(self, branch: str) -> Branch:
        """
        Get metadata for a named branch without listing all branches.

        Parameters
        ----------
        branch : str
            Name of the branch.

        Returns
        -------
        Branch
            Branch metadata with the same fields as the values returned by
            :meth:`list`. The ``parent_version`` field identifies the version
            of the parent branch from which this branch was created.

        Raises
        ------
        ValueError
            If the branch does not exist, its name is invalid, or it is
            ``"main"``, which has no branch metadata file.

        Examples
        --------
        >>> import tempfile
        >>> import lance
        >>> import pyarrow as pa
        >>> with tempfile.TemporaryDirectory() as uri:
        ...     ds = lance.write_dataset(pa.table({"id": [1, 2]}), uri)
        ...     dev = ds.create_branch("dev", metadata={"owner": "analytics"})
        ...     ds.branches.get("dev")["metadata"]["owner"]
        'analytics'
        """
        return self._ds.get_branch(branch)

    def list(self) -> dict[str, Branch]:
        """
        List all dataset branches.

        Returns
        -------
        dict[str, Branch]
            A dictionary mapping branch names to branch metadata.
        """
        return self._ds.branches()

    def list_page(
        self, limit: int, *, start_after: str | None = None
    ) -> tuple[dict[str, Branch], str | None]:
        """Read up to ``limit`` named branches in ascending name order.

        Return a dictionary and an exclusive continuation key. Pass the key
        unchanged as ``start_after`` until it is ``None``, even if the page is
        empty. A branch can disappear between listing and reading its metadata.
        If multiple paths represent one branch, the native listing selects a
        single record, preferring the current storage adapter's write path.

        Each call lists current names and reads metadata only for the selected
        keys. Concurrent changes can affect later pages. A zero limit returns
        an empty page and no continuation without listing names.

        Examples
        --------
        >>> import lance
        >>> import pyarrow as pa
        >>> ds = lance.write_dataset(pa.table({"id": [1]}), "memory://")
        >>> dev = ds.create_branch("feature/dev")
        >>> page, cursor = ds.branches.list_page(10)
        >>> list(page), cursor
        (['feature/dev'], None)
        """
        return self._ds.branches_page(_page_limit(limit), start_after)

    def list_ordered(self, order: Optional[str] = None) -> List[Tuple[str, Branch]]:
        """
        List all dataset branches ordered by parent version.
        """
        return self._ds.branches_ordered(order)

    def deletion_blockers(self, branch: str) -> BranchDeletionBlockers:
        """List descendants and tags that prevent deleting a named branch.

        Both lists contain pairs of a name and a version of ``branch``, including
        indirect descendants. The two metadata listings can observe different
        instants. An empty result does not guarantee that deletion will succeed.

        Raises
        ------
        ValueError
            If the branch is missing, invalid, or the default branch.
        OSError
            If reference metadata cannot be read or records for the same
            branch name disagree on its ancestry.

        Examples
        --------
        >>> import tempfile
        >>> import lance
        >>> import pyarrow as pa
        >>> with tempfile.TemporaryDirectory() as uri:
        ...     ds = lance.write_dataset(pa.table({"id": [1]}), uri)
        ...     dev = ds.create_branch("dev")
        ...     ds.tags.create("release", ("dev", 1))
        ...     ds.branches.deletion_blockers("dev")
        {'branches': [], 'tags': [('release', 1)]}
        """
        return self._ds.branch_deletion_blockers(branch)

    def inspect_deletion(self, branch: str) -> BranchDeletionInspection:
        """Read the branch identifier and :meth:`deletion_blockers` together.

        Inspection holds no lock. Use :meth:`delete_if_matches` to avoid
        deleting a replacement that reuses the name.

        Examples
        --------
        .. code-block:: python

            plan = ds.branches.inspect_deletion("dev")
            if not plan["tags"] and not plan["branches"]:
                ds.branches.delete_if_matches("dev", plan["branch_identifier"])
        """
        return self._ds.inspect_branch_deletion(branch)

    def delete_if_matches(
        self, branch: str, branch_identifier: list[tuple[int, str]]
    ) -> None:
        """Delete the inspected generation, checking live dependencies again.

        Pass the full identifier from :meth:`inspect_deletion` or :meth:`get`.
        Commits and metadata edits keep the same identifier. Coordinate with
        writers separately to prevent deleting their newer commits.

        Raises
        ------
        ValueError
            If the branch is missing, replaced, blocked, or invalid.
        NotImplementedError
            If the branch has only a synthetic legacy identifier.
        OSError
            If cleanup fails. Inspect the current state before retrying as
            the branch ref may already be gone.

        Examples
        --------
        .. code-block:: python

            ds.branches.delete_if_matches("dev", inspected["branch_identifier"])
        """
        self._ds.delete_branch_if_matches(branch, branch_identifier)

    def delete(self, branch: str) -> None:
        """
        Delete a branch.
        """
        self._ds.delete_branch(branch)

    def replace_metadata(self, branch: str, metadata: Dict[str, str]) -> None:
        """
        Replace metadata for a branch.
        """
        self._ds.replace_branch_metadata(branch, metadata)
