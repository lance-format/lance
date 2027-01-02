# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""
Tests for DirectoryNamespace implementation.

This module tests the DirectoryNamespace class which provides a directory-based
namespace implementation for organizing Lance tables and nested namespaces.

These tests mirror the Rust tests in rust/lance-namespace-impls/src/dir/tests/

Additionally, tests are parameterized to run with both the native DirectoryNamespace
and a CustomNamespace wrapper to verify Python-Rust binding works correctly for
custom namespace implementations.
"""

import copy
import pickle
import posixpath
import shutil
import subprocess
import sys
import tempfile
import uuid
from collections import UserDict
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from threading import Lock
from typing import Dict, Optional

import lance
import lance.namespace
import pyarrow as pa
import pytest
from lance.namespace import LanceNamespace
from lance_namespace import (
    AlterTableAlterColumnsRequest,
    AlterTransactionRequest,
    BatchDeleteTableVersionsRequest,
    BatchDeleteTableVersionsResponse,
    CountTableRowsRequest,
    CountTableRowsResponse,
    CreateNamespaceRequest,
    CreateNamespaceResponse,
    CreateTableBranchRequest,
    CreateTableBranchResponse,
    CreateTableIndexRequest,
    CreateTableIndexResponse,
    CreateTableRequest,
    CreateTableResponse,
    CreateTableVersionRequest,
    CreateTableVersionResponse,
    DeclareTableRequest,
    DeclareTableResponse,
    DeleteTableBranchRequest,
    DeleteTableBranchResponse,
    DeregisterTableRequest,
    DeregisterTableResponse,
    DescribeNamespaceRequest,
    DescribeNamespaceResponse,
    DescribeTableIndexStatsRequest,
    DescribeTableRequest,
    DescribeTableResponse,
    DescribeTableVersionRequest,
    DescribeTableVersionResponse,
    DescribeTransactionRequest,
    DropNamespaceRequest,
    DropNamespaceResponse,
    DropTableRequest,
    DropTableResponse,
    InsertIntoTableRequest,
    InsertIntoTableResponse,
    ListNamespacesRequest,
    ListNamespacesResponse,
    ListTableBranchesRequest,
    ListTableBranchesResponse,
    ListTableIndicesRequest,
    ListTableIndicesResponse,
    ListTablesRequest,
    ListTablesResponse,
    ListTableTagsRequest,
    ListTableTagsResponse,
    ListTableVersionsRequest,
    ListTableVersionsResponse,
    NamespaceExistsRequest,
    NamespaceExistsResponse,
    QueryTableRequest,
    QueryTableResponse,
    RegisterTableRequest,
    RegisterTableResponse,
    TableExistsRequest,
    TableExistsResponse,
    connect,
)
from lance_namespace.errors import (
    InvalidInputError,
    NamespaceNotEmptyError,
    NamespaceNotFoundError,
    TableBranchAlreadyExistsError,
    TableBranchNotFoundError,
    TableNotFoundError,
    ThrottlingError,
)
from lance_namespace_urllib3_client import AlterColumnsEntry, VersionRange


class CustomNamespace(LanceNamespace):
    """A custom namespace wrapper that delegates to DirectoryNamespace.

    This class verifies that the Python-Rust binding works correctly for
    custom namespace implementations that wrap the native DirectoryNamespace.
    All methods simply delegate to the underlying DirectoryNamespace instance.
    """

    def __init__(self, inner: lance.namespace.DirectoryNamespace):
        self._inner = inner

    def namespace_id(self) -> str:
        return f"CustomNamespace[{self._inner.namespace_id()}]"

    def create_namespace(
        self, request: CreateNamespaceRequest
    ) -> CreateNamespaceResponse:
        return self._inner.create_namespace(request)

    def describe_namespace(
        self, request: DescribeNamespaceRequest
    ) -> DescribeNamespaceResponse:
        return self._inner.describe_namespace(request)

    def namespace_exists(
        self, request: NamespaceExistsRequest
    ) -> NamespaceExistsResponse:
        return self._inner.namespace_exists(request)

    def drop_namespace(self, request: DropNamespaceRequest) -> DropNamespaceResponse:
        return self._inner.drop_namespace(request)

    def list_namespaces(self, request: ListNamespacesRequest) -> ListNamespacesResponse:
        return self._inner.list_namespaces(request)

    def create_table(
        self, request: CreateTableRequest, data: bytes
    ) -> CreateTableResponse:
        return self._inner.create_table(request, data)

    def declare_table(self, request: DeclareTableRequest) -> DeclareTableResponse:
        return self._inner.declare_table(request)

    def describe_table(self, request: DescribeTableRequest) -> DescribeTableResponse:
        return self._inner.describe_table(request)

    def table_exists(self, request: TableExistsRequest) -> TableExistsResponse:
        return self._inner.table_exists(request)

    def drop_table(self, request: DropTableRequest) -> DropTableResponse:
        return self._inner.drop_table(request)

    def list_tables(self, request: ListTablesRequest) -> ListTablesResponse:
        return self._inner.list_tables(request)

    def register_table(self, request: RegisterTableRequest) -> RegisterTableResponse:
        return self._inner.register_table(request)

    def deregister_table(
        self, request: DeregisterTableRequest
    ) -> DeregisterTableResponse:
        return self._inner.deregister_table(request)

    def list_table_versions(
        self, request: ListTableVersionsRequest
    ) -> ListTableVersionsResponse:
        return self._inner.list_table_versions(request)

    def list_table_tags(self, request: ListTableTagsRequest) -> ListTableTagsResponse:
        return self._inner.list_table_tags(request)

    def describe_table_version(
        self, request: DescribeTableVersionRequest
    ) -> DescribeTableVersionResponse:
        return self._inner.describe_table_version(request)

    def create_table_version(
        self, request: CreateTableVersionRequest
    ) -> CreateTableVersionResponse:
        return self._inner.create_table_version(request)

    def batch_delete_table_versions(
        self, request: BatchDeleteTableVersionsRequest
    ) -> BatchDeleteTableVersionsResponse:
        return self._inner.batch_delete_table_versions(request)

    def create_table_branch(
        self, request: CreateTableBranchRequest
    ) -> CreateTableBranchResponse:
        return self._inner.create_table_branch(request)

    def list_table_branches(
        self, request: ListTableBranchesRequest
    ) -> ListTableBranchesResponse:
        return self._inner.list_table_branches(request)

    def delete_table_branch(
        self, request: DeleteTableBranchRequest
    ) -> DeleteTableBranchResponse:
        return self._inner.delete_table_branch(request)

    def create_table_index(
        self, request: CreateTableIndexRequest
    ) -> CreateTableIndexResponse:
        return self._inner.create_table_index(request)

    def list_table_indices(
        self, request: ListTableIndicesRequest
    ) -> ListTableIndicesResponse:
        return self._inner.list_table_indices(request)

    def count_table_rows(
        self, request: CountTableRowsRequest
    ) -> CountTableRowsResponse:
        return self._inner.count_table_rows(request)

    def insert_into_table(
        self, request: InsertIntoTableRequest, request_data: bytes
    ) -> InsertIntoTableResponse:
        return self._inner.insert_into_table(request, request_data)

    def query_table(self, request) -> QueryTableResponse:
        # Accept both QueryTableRequest and dict, like DirectoryNamespace does
        if hasattr(request, "model_dump"):
            request = request.model_dump()
        return self._inner.query_table(request)

    def retrieve_ops_metrics(self) -> Optional[Dict[str, int]]:
        return self._inner.retrieve_ops_metrics()


def create_test_data():
    """Create test PyArrow table data."""
    return pa.Table.from_pylist(
        [
            {"id": 1, "name": "Alice", "age": 30},
            {"id": 2, "name": "Bob", "age": 25},
            {"id": 3, "name": "Charlie", "age": 35},
        ]
    )


def table_to_ipc_bytes(table):
    """Convert PyArrow table to IPC bytes."""
    import io

    sink = io.BytesIO()
    with pa.ipc.RecordBatchStreamWriter(sink, table.schema) as writer:
        writer.write_table(table)
    return sink.getvalue()


def _wrap_if_custom(ns_client, use_custom: bool):
    """Wrap namespace client in CustomNamespace if use_custom is True."""
    if use_custom:
        return CustomNamespace(ns_client)
    return ns_client


@pytest.fixture(params=[False, True], ids=["DirectoryNamespace", "CustomNamespace"])
def temp_ns_client(request):
    """Create a temporary namespace client for testing.

    Parameterized to test both DirectoryNamespace and CustomNamespace wrapper.
    """
    use_custom = request.param
    with tempfile.TemporaryDirectory() as tmpdir:
        # Use lance.namespace.connect() for consistency
        # Use high commit_retries for concurrent operation tests
        ns_client = connect(
            "dir", {"root": f"file://{tmpdir}", "commit_retries": "2147483647"}
        )
        yield _wrap_if_custom(ns_client, use_custom)


@pytest.fixture(params=[False, True], ids=["DirectoryNamespace", "CustomNamespace"])
def memory_ns_client(request):
    """Create a memory-based namespace client for testing.

    Parameterized to test both DirectoryNamespace and CustomNamespace wrapper.
    """
    use_custom = request.param
    unique_id = uuid.uuid4().hex[:8]
    # Use lance.namespace.connect() for consistency
    ns_client = connect("dir", {"root": f"memory://test_{unique_id}"})
    yield _wrap_if_custom(ns_client, use_custom)


class TestCreateTable:
    """Tests for create_table operation - mirrors Rust test_create_table."""

    def test_create_table(self, memory_ns_client):
        """Test creating a table with data."""
        # Create parent namespace first
        create_ns_req = CreateNamespaceRequest(id=["workspace"])
        memory_ns_client.create_namespace(create_ns_req)

        # Create table with data
        table_data = create_test_data()
        ipc_data = table_to_ipc_bytes(table_data)

        create_req = CreateTableRequest(id=["workspace", "test_table"])
        response = memory_ns_client.create_table(create_req, ipc_data)

        assert response is not None
        assert response.location is not None
        # Location format varies based on manifest implementation
        # Just check that it contains the table name
        assert "test_table" in response.location
        assert response.version == 1

    def test_create_table_without_data(self, memory_ns_client):
        """Test creating a table without data should fail."""
        # Create parent namespace first
        create_ns_req = CreateNamespaceRequest(id=["workspace"])
        memory_ns_client.create_namespace(create_ns_req)

        create_req = CreateTableRequest(id=["workspace", "test_table"])

        with pytest.raises(InvalidInputError) as exc_info:
            memory_ns_client.create_table(create_req, b"")

        assert "Arrow IPC" in str(exc_info.value) or "required" in str(exc_info.value)

    def test_create_table_with_invalid_id(self, memory_ns_client):
        """Test creating a table with invalid ID should fail."""
        table_data = create_test_data()
        ipc_data = table_to_ipc_bytes(table_data)

        # Test with empty ID
        create_req = CreateTableRequest(id=[])
        with pytest.raises(InvalidInputError):
            memory_ns_client.create_table(create_req, ipc_data)

    def test_create_table_in_child_namespace(self, memory_ns_client):
        """Test creating table in child namespace works with manifest enabled."""
        # Create parent namespace
        create_ns_req = CreateNamespaceRequest(id=["test_namespace"])
        memory_ns_client.create_namespace(create_ns_req)

        # Create table in the namespace
        table_data = create_test_data()
        ipc_data = table_to_ipc_bytes(table_data)
        create_req = CreateTableRequest(id=["test_namespace", "table"])
        response = memory_ns_client.create_table(create_req, ipc_data)

        # Should succeed with manifest enabled
        assert response is not None
        assert response.location is not None


class TestListTables:
    """Tests for list_tables operation - mirrors Rust test_list_tables."""

    def test_list_tables_empty(self, memory_ns_client):
        """Test listing tables in empty namespace."""
        # Create parent namespace
        create_ns_req = CreateNamespaceRequest(id=["workspace"])
        memory_ns_client.create_namespace(create_ns_req)

        # Initially, no tables
        list_req = ListTablesRequest(id=["workspace"])
        response = memory_ns_client.list_tables(list_req)
        assert len(response.tables) == 0

    def test_list_tables_with_tables(self, memory_ns_client):
        """Test listing tables after creating them."""
        # Create parent namespace
        create_ns_req = CreateNamespaceRequest(id=["workspace"])
        memory_ns_client.create_namespace(create_ns_req)

        table_data = create_test_data()
        ipc_data = table_to_ipc_bytes(table_data)

        # Create table1
        create_req = CreateTableRequest(id=["workspace", "table1"])
        memory_ns_client.create_table(create_req, ipc_data)

        # Create table2
        create_req = CreateTableRequest(id=["workspace", "table2"])
        memory_ns_client.create_table(create_req, ipc_data)

        # List tables should return both
        list_req = ListTablesRequest(id=["workspace"])
        response = memory_ns_client.list_tables(list_req)
        assert len(response.tables) == 2

        # List tables returns table names as strings
        assert "table1" in response.tables
        assert "table2" in response.tables

    def test_list_tables_with_namespace_id(self, memory_ns_client):
        """Test listing tables in a child namespace."""
        # Create child namespace
        create_ns_req = CreateNamespaceRequest(id=["test_namespace"])
        memory_ns_client.create_namespace(create_ns_req)

        # List tables in the child namespace
        list_req = ListTablesRequest(id=["test_namespace"])
        response = memory_ns_client.list_tables(list_req)

        # Should succeed and return empty list (no tables yet)
        assert len(response.tables) == 0


class TestDescribeTable:
    """Tests for describe_table operation - mirrors Rust test_describe_table."""

    def test_describe_table(self, memory_ns_client):
        """Test describing a table."""
        # Create parent namespace
        create_ns_req = CreateNamespaceRequest(id=["workspace"])
        memory_ns_client.create_namespace(create_ns_req)

        # Create a table
        table_data = create_test_data()
        ipc_data = table_to_ipc_bytes(table_data)
        create_req = CreateTableRequest(id=["workspace", "test_table"])
        memory_ns_client.create_table(create_req, ipc_data)

        # Describe the table
        describe_req = DescribeTableRequest(id=["workspace", "test_table"])
        response = memory_ns_client.describe_table(describe_req)

        assert response is not None
        assert response.location is not None
        assert "test_table" in response.location

    def test_describe_nonexistent_table(self, memory_ns_client):
        """Test describing a table that doesn't exist."""
        # Create parent namespace
        create_ns_req = CreateNamespaceRequest(id=["workspace"])
        memory_ns_client.create_namespace(create_ns_req)

        describe_req = DescribeTableRequest(id=["workspace", "nonexistent"])

        with pytest.raises(TableNotFoundError):
            memory_ns_client.describe_table(describe_req)


class TestTableOperations:
    """Tests for various table operations."""

    def test_table_exists(self, memory_ns_client):
        """Test checking if a table exists."""
        # Create parent namespace
        create_ns_req = CreateNamespaceRequest(id=["workspace"])
        memory_ns_client.create_namespace(create_ns_req)

        # Create a table
        table_data = create_test_data()
        ipc_data = table_to_ipc_bytes(table_data)
        create_req = CreateTableRequest(id=["workspace", "test_table"])
        memory_ns_client.create_table(create_req, ipc_data)

        # Check it exists (should not raise)
        exists_req = TableExistsRequest(id=["workspace", "test_table"])
        memory_ns_client.table_exists(exists_req)

    def test_table_not_exists(self, memory_ns_client):
        """Test checking if a non-existent table exists raises TableNotFoundError."""
        # Create parent namespace
        create_ns_req = CreateNamespaceRequest(id=["workspace"])
        memory_ns_client.create_namespace(create_ns_req)

        exists_req = TableExistsRequest(id=["workspace", "nonexistent"])

        with pytest.raises(TableNotFoundError):
            memory_ns_client.table_exists(exists_req)

    def test_drop_table(self, memory_ns_client):
        """Test dropping a table."""
        # Create parent namespace
        create_ns_req = CreateNamespaceRequest(id=["workspace"])
        memory_ns_client.create_namespace(create_ns_req)

        # Create table
        table_data = create_test_data()
        ipc_data = table_to_ipc_bytes(table_data)
        create_req = CreateTableRequest(id=["workspace", "test_table"])
        memory_ns_client.create_table(create_req, ipc_data)

        # Drop the table
        drop_req = DropTableRequest(id=["workspace", "test_table"])
        response = memory_ns_client.drop_table(drop_req)
        assert response is not None

        # Verify table no longer exists
        exists_req = TableExistsRequest(id=["workspace", "test_table"])
        with pytest.raises(TableNotFoundError):
            memory_ns_client.table_exists(exists_req)

    def test_deregister_table(self, temp_ns_client):
        """Test deregistering a table."""
        # Create parent namespace
        create_ns_req = CreateNamespaceRequest(id=["workspace"])
        temp_ns_client.create_namespace(create_ns_req)

        # Create table using lance directly
        table_data = create_test_data()
        # Get root path from namespace
        ns_id = temp_ns_client.namespace_id()
        import re

        match = re.search(r'root: "([^"]+)"', ns_id)
        assert match is not None
        root_path = match.group(1)

        # Create physical table
        table_uri = f"{root_path}/workspace/physical_table.lance"
        lance.write_dataset(table_data, table_uri)

        # Register the table with a relative location
        register_req = RegisterTableRequest(
            id=["workspace", "test_table"], location="workspace/physical_table.lance"
        )
        temp_ns_client.register_table(register_req)

        # Deregister it
        deregister_req = DeregisterTableRequest(id=["workspace", "test_table"])
        response = temp_ns_client.deregister_table(deregister_req)
        assert response is not None
        # Should return full URI to deregistered table
        # (use endswith to handle path canonicalization)
        assert response.location.endswith("/workspace/physical_table.lance"), (
            f"Expected location to end with '/workspace/physical_table.lance', "
            f"got {response.location}"
        )
        assert response.id == ["workspace", "test_table"]

    def test_register_table(self, temp_ns_client):
        """Test registering an existing table."""
        # Create parent namespace
        create_ns_req = CreateNamespaceRequest(id=["workspace"])
        temp_ns_client.create_namespace(create_ns_req)

        # Create physical table using lance
        table_data = create_test_data()
        ns_id = temp_ns_client.namespace_id()
        import re

        match = re.search(r'root: "([^"]+)"', ns_id)
        assert match is not None
        root_path = match.group(1)

        # Create physical table
        table_uri = f"{root_path}/workspace/physical_table.lance"
        lance.write_dataset(table_data, table_uri)

        # Register with a different name using relative path
        register_req = RegisterTableRequest(
            id=["workspace", "registered_table"],
            location="workspace/physical_table.lance",
        )
        response = temp_ns_client.register_table(register_req)
        assert response is not None
        assert response.location == "workspace/physical_table.lance"

        # Verify table exists
        exists_req = TableExistsRequest(id=["workspace", "registered_table"])
        temp_ns_client.table_exists(exists_req)

        # Verify we can read from it
        describe_req = DescribeTableRequest(id=["workspace", "registered_table"])
        desc_response = temp_ns_client.describe_table(describe_req)
        assert desc_response is not None
        # Should point to the same physical location
        # (use endswith to handle path canonicalization)
        assert desc_response.location.endswith("/workspace/physical_table.lance"), (
            f"Expected location to end with '/workspace/physical_table.lance', "
            f"got {desc_response.location}"
        )

    def test_register_table_rejects_absolute_uri(self, temp_ns_client):
        """Test that register_table rejects absolute URIs."""
        # Create parent namespace
        create_ns_req = CreateNamespaceRequest(id=["workspace"])
        temp_ns_client.create_namespace(create_ns_req)

        # Try to register with absolute URI - should fail
        register_req = RegisterTableRequest(
            id=["workspace", "test_table"], location="s3://bucket/table.lance"
        )
        with pytest.raises(InvalidInputError) as exc_info:
            temp_ns_client.register_table(register_req)
        assert "Absolute URIs are not allowed" in str(exc_info.value)

    def test_register_table_rejects_absolute_path(self, temp_ns_client):
        """Test that register_table rejects absolute paths."""
        # Create parent namespace
        create_ns_req = CreateNamespaceRequest(id=["workspace"])
        temp_ns_client.create_namespace(create_ns_req)

        # Try to register with absolute path - should fail
        register_req = RegisterTableRequest(
            id=["workspace", "test_table"], location="/tmp/table.lance"
        )
        with pytest.raises(InvalidInputError) as exc_info:
            temp_ns_client.register_table(register_req)
        assert "Absolute paths are not allowed" in str(exc_info.value)

    def test_register_table_rejects_path_traversal(self, temp_ns_client):
        """Test that register_table rejects path traversal attempts."""
        # Create parent namespace
        create_ns_req = CreateNamespaceRequest(id=["workspace"])
        temp_ns_client.create_namespace(create_ns_req)

        # Try to register with path traversal - should fail
        register_req = RegisterTableRequest(
            id=["workspace", "test_table"], location="../outside/table.lance"
        )
        with pytest.raises(InvalidInputError) as exc_info:
            temp_ns_client.register_table(register_req)
        assert "Path traversal is not allowed" in str(exc_info.value)


class TestTableBranchOperations:
    """Branch CRUD through the python bindings - mirrors the Rust branch
    CRUD tests."""

    def test_branch_crud_round_trip(self, temp_ns_client):
        create_ns_req = CreateNamespaceRequest(id=["workspace"])
        temp_ns_client.create_namespace(create_ns_req)
        ipc_data = table_to_ipc_bytes(create_test_data())
        table_id = ["workspace", "branched_table"]
        temp_ns_client.create_table(CreateTableRequest(id=table_id), ipc_data)

        temp_ns_client.create_table_branch(
            CreateTableBranchRequest(id=table_id, name="dev")
        )
        listed = temp_ns_client.list_table_branches(
            ListTableBranchesRequest(id=table_id)
        )
        assert "dev" in listed.branches
        assert listed.branches["dev"].parent_version == 1

        # Duplicate creation and deleting a missing branch surface the typed
        # branch errors (codes 23 and 22), not InternalError.
        temp_ns_client.create_table_branch(
            CreateTableBranchRequest(id=table_id, name="dev2")
        )
        with pytest.raises(TableBranchAlreadyExistsError):
            temp_ns_client.create_table_branch(
                CreateTableBranchRequest(id=table_id, name="dev2")
            )

        temp_ns_client.delete_table_branch(
            DeleteTableBranchRequest(id=table_id, name="dev")
        )
        listed = temp_ns_client.list_table_branches(
            ListTableBranchesRequest(id=table_id)
        )
        assert "dev" not in listed.branches
        with pytest.raises(TableBranchNotFoundError):
            temp_ns_client.delete_table_branch(
                DeleteTableBranchRequest(id=table_id, name="dev")
            )

    def test_create_branch_from_other_branch(self, temp_ns_client):
        """Forking from a non-main source branch records the right parent."""
        create_ns_req = CreateNamespaceRequest(id=["workspace"])
        temp_ns_client.create_namespace(create_ns_req)
        ipc_data = table_to_ipc_bytes(create_test_data())
        table_id = ["workspace", "fork_table"]
        temp_ns_client.create_table(CreateTableRequest(id=table_id), ipc_data)

        temp_ns_client.create_table_branch(
            CreateTableBranchRequest(id=table_id, name="dev")
        )
        temp_ns_client.create_table_branch(
            CreateTableBranchRequest(id=table_id, name="child", from_branch="dev")
        )
        listed = temp_ns_client.list_table_branches(
            ListTableBranchesRequest(id=table_id)
        )
        assert listed.branches["child"].parent_branch == "dev"


def test_alter_transaction_applies_actions(tmp_path):
    ns = lance.namespace.DirectoryNamespace(root=str(tmp_path))
    location = ns.create_table(
        CreateTableRequest(id=["table"]), table_to_ipc_bytes(create_test_data())
    ).location
    txn_id = ["table", lance.dataset(location).read_transaction(1).uuid]

    def alter(*actions):
        request = AlterTransactionRequest.from_dict({"id": txn_id, "actions": actions})
        response = ns.alter_transaction(request)
        described = ns.describe_transaction(DescribeTransactionRequest(id=txn_id))
        assert response.status == described.status
        assert response.properties == described.properties
        return described

    altered = alter(
        {"setStatusAction": {"status": "Canceled"}},
        {"setPropertyAction": {"key": "owner", "value": "etl"}},
        {"setPropertyAction": {"key": "reason", "value": "duplicate"}},
    )
    assert altered.status.upper() == "CANCELED"
    assert altered.properties["owner"] == "etl"
    assert altered.properties["reason"] == "duplicate"

    altered = alter({"unsetPropertyAction": {"key": "owner"}})
    assert "owner" not in altered.properties
    assert altered.properties["reason"] == "duplicate"


class _ForeignCodeError(Exception):
    """Not a LanceNamespaceError, but carries the same integer code as
    TABLE_NOT_FOUND."""

    code = 4


class _RaisingNamespace(LanceNamespace):
    """A namespace whose describe_table raises the configured exception."""

    def __init__(self, exc: Exception):
        self._exc = exc

    def namespace_id(self) -> str:
        return "raising"

    def describe_table(self, request: DescribeTableRequest) -> DescribeTableResponse:
        raise self._exc


def test_alter_columns_data_type(tmp_path):
    """The type of a column is a JSON Arrow type object, as in a table schema."""
    client = connect("dir", {"root": str(tmp_path)})
    data = pa.table(
        {
            "id": pa.array([1, 2], pa.int32()),
            "vector": pa.array([[1.0, 2.0], [3.0, 4.0]], pa.list_(pa.float32())),
        }
    )
    client.create_table(CreateTableRequest(id=["t"]), table_to_ipc_bytes(data))

    item = {"name": "item", "nullable": True, "type": {"type": "float32"}}
    vector_type = {"type": "fixed_size_list", "length": 2, "fields": [item]}
    client.alter_table_alter_columns(
        AlterTableAlterColumnsRequest(
            id=["t"],
            alterations=[
                AlterColumnsEntry(path="id", data_type={"type": "int64"}),
                AlterColumnsEntry(path="vector", data_type=vector_type),
            ],
        )
    )

    actual = lance.dataset(namespace_client=client, table_id=["t"]).to_table()
    assert actual.schema.field("id").type == pa.int64()
    assert actual.schema.field("vector").type == pa.list_(pa.float32(), 2)
    assert actual.to_pylist() == data.to_pylist()


class TestPythonNamespaceErrorMapping:
    """The Rust adapter must trust the `code` attribute only on the
    lance_namespace exception hierarchy."""

    def test_namespace_error_identity_preserved(self):
        ns = _RaisingNamespace(TableNotFoundError("no such table"))
        with pytest.raises(TableNotFoundError, match="no such table"):
            lance.dataset(namespace_client=ns, table_id=["t"])

        # Branch error codes (22/23) survive the round trip too.
        ns = _RaisingNamespace(TableBranchNotFoundError("no such branch"))
        with pytest.raises(TableBranchNotFoundError, match="no such branch"):
            lance.dataset(namespace_client=ns, table_id=["t"])

    def test_throttling_retry_after_survives_callback_round_trip(self):
        exc = ThrottlingError("slow down")
        exc.retry_after = timedelta(seconds=7)
        ns = _RaisingNamespace(exc)

        with pytest.raises(ThrottlingError) as exc_info:
            lance.dataset(namespace_client=ns, table_id=["t"])

        assert exc_info.value.retry_after == timedelta(seconds=7)

    def test_foreign_code_attribute_not_trusted(self):
        # The foreign exception must surface as itself, not be reinterpreted
        # as a namespace error via its `code` attribute.
        ns = _RaisingNamespace(_ForeignCodeError("boom"))
        with pytest.raises(_ForeignCodeError, match="boom"):
            lance.dataset(namespace_client=ns, table_id=["t"])


class TestChildNamespaceOperations:
    """Tests for operations in child namespaces - mirrors Rust tests."""

    def test_create_table_in_child_namespace(self, memory_ns_client):
        """Test creating multiple tables in a child namespace."""
        # Create child namespace
        create_ns_req = CreateNamespaceRequest(id=["test_ns"])
        memory_ns_client.create_namespace(create_ns_req)

        table_data = create_test_data()
        ipc_data = table_to_ipc_bytes(table_data)

        # Create three tables
        for i in range(1, 4):
            create_req = CreateTableRequest(id=["test_ns", f"table{i}"])
            memory_ns_client.create_table(create_req, ipc_data)

        # List tables
        list_req = ListTablesRequest(id=["test_ns"])
        response = memory_ns_client.list_tables(list_req)

        assert len(response.tables) == 3
        # List tables returns table names as strings
        assert "table1" in response.tables
        assert "table2" in response.tables
        assert "table3" in response.tables

    def test_drop_table_in_child_namespace(self, memory_ns_client):
        """Test dropping a table in a child namespace."""
        # Create child namespace
        create_ns_req = CreateNamespaceRequest(id=["test_ns"])
        memory_ns_client.create_namespace(create_ns_req)

        # Create table
        table_data = create_test_data()
        ipc_data = table_to_ipc_bytes(table_data)
        create_req = CreateTableRequest(id=["test_ns", "table1"])
        memory_ns_client.create_table(create_req, ipc_data)

        # Drop table
        drop_req = DropTableRequest(id=["test_ns", "table1"])
        memory_ns_client.drop_table(drop_req)

        # Verify table no longer exists
        exists_req = TableExistsRequest(id=["test_ns", "table1"])
        with pytest.raises(TableNotFoundError):
            memory_ns_client.table_exists(exists_req)

    def test_declared_table_in_child_namespace(self, memory_ns_client):
        """Test declaring a table in a child namespace."""
        # Create child namespace
        create_ns_req = CreateNamespaceRequest(id=["test_ns"])
        memory_ns_client.create_namespace(create_ns_req)

        # Declare table
        declare_req = DeclareTableRequest(id=["test_ns", "declared_table"])
        memory_ns_client.declare_table(declare_req)

        # Verify table exists
        exists_req = TableExistsRequest(id=["test_ns", "declared_table"])
        memory_ns_client.table_exists(exists_req)

        describe_req = DescribeTableRequest(id=["test_ns", "declared_table"])
        describe_resp = memory_ns_client.describe_table(describe_req)
        assert describe_resp.is_only_declared is None

        describe_req = DescribeTableRequest(
            id=["test_ns", "declared_table"], check_declared=True
        )
        describe_resp = memory_ns_client.describe_table(describe_req)
        assert describe_resp.is_only_declared is True


class TestDeeplyNestedNamespaces:
    """Tests for deeply nested namespace hierarchies.

    Mirrors Rust test_deeply_nested_namespace.
    """

    def test_deeply_nested_namespace(self, memory_ns_client):
        """Test creating deeply nested namespace hierarchy."""
        # Create deeply nested namespace hierarchy
        memory_ns_client.create_namespace(CreateNamespaceRequest(id=["level1"]))
        memory_ns_client.create_namespace(
            CreateNamespaceRequest(id=["level1", "level2"])
        )
        memory_ns_client.create_namespace(
            CreateNamespaceRequest(id=["level1", "level2", "level3"])
        )

        # Create table in deeply nested namespace
        table_data = create_test_data()
        ipc_data = table_to_ipc_bytes(table_data)
        create_req = CreateTableRequest(id=["level1", "level2", "level3", "table1"])
        memory_ns_client.create_table(create_req, ipc_data)

        # Verify table exists
        exists_req = TableExistsRequest(id=["level1", "level2", "level3", "table1"])
        memory_ns_client.table_exists(exists_req)


class TestNamespaceProperties:
    """Tests for namespace properties - mirrors Rust test_namespace_with_properties."""

    def test_namespace_with_properties(self, memory_ns_client):
        """Test creating a namespace with properties."""
        # Create namespace with properties
        properties = {
            "owner": "test_user",
            "description": "Test namespace",
        }

        create_req = CreateNamespaceRequest(id=["test_ns"], properties=properties)
        memory_ns_client.create_namespace(create_req)

        # Describe namespace and verify properties
        describe_req = DescribeNamespaceRequest(id=["test_ns"])
        response = memory_ns_client.describe_namespace(describe_req)

        assert response.properties is not None
        assert response.properties.get("owner") == "test_user"
        assert response.properties.get("description") == "Test namespace"


class TestNamespaceConstraints:
    """Tests for namespace constraints and isolation."""

    def test_cannot_drop_namespace_with_tables(self, memory_ns_client):
        """Test that dropping a namespace with tables should fail."""
        # Create namespace
        create_ns_req = CreateNamespaceRequest(id=["test_ns"])
        memory_ns_client.create_namespace(create_ns_req)

        # Create table in namespace
        table_data = create_test_data()
        ipc_data = table_to_ipc_bytes(table_data)
        create_req = CreateTableRequest(id=["test_ns", "table1"])
        memory_ns_client.create_table(create_req, ipc_data)

        # Try to drop namespace - should fail
        drop_req = DropNamespaceRequest(id=["test_ns"])
        with pytest.raises(NamespaceNotEmptyError):
            memory_ns_client.drop_namespace(drop_req)

    def test_isolation_between_namespaces(self, memory_ns_client):
        """Test that namespaces are isolated from each other."""
        # Create two namespaces
        memory_ns_client.create_namespace(CreateNamespaceRequest(id=["ns1"]))
        memory_ns_client.create_namespace(CreateNamespaceRequest(id=["ns2"]))

        # Create table with same name in both namespaces
        table_data = create_test_data()
        ipc_data = table_to_ipc_bytes(table_data)

        create_req1 = CreateTableRequest(id=["ns1", "table1"])
        memory_ns_client.create_table(create_req1, ipc_data)

        create_req2 = CreateTableRequest(id=["ns2", "table1"])
        memory_ns_client.create_table(create_req2, ipc_data)

        # List tables in each namespace
        list_req = ListTablesRequest(id=["ns1"])
        response = memory_ns_client.list_tables(list_req)
        assert len(response.tables) == 1
        assert "table1" in response.tables

        list_req = ListTablesRequest(id=["ns2"])
        response = memory_ns_client.list_tables(list_req)
        assert len(response.tables) == 1
        assert "table1" in response.tables

        # Drop table in ns1 shouldn't affect ns2
        drop_req = DropTableRequest(id=["ns1", "table1"])
        memory_ns_client.drop_table(drop_req)

        # ns1 should have no tables
        list_req = ListTablesRequest(id=["ns1"])
        response = memory_ns_client.list_tables(list_req)
        assert len(response.tables) == 0

        # ns2 should still have the table
        list_req = ListTablesRequest(id=["ns2"])
        response = memory_ns_client.list_tables(list_req)
        assert len(response.tables) == 1


class TestBasicNamespaceOperations:
    """Tests for basic namespace CRUD operations."""

    def test_create_and_describe_namespace(self, memory_ns_client):
        """Test creating and describing a namespace."""
        # Create namespace
        create_req = CreateNamespaceRequest(id=["workspace"])
        memory_ns_client.create_namespace(create_req)

        # Describe it
        describe_req = DescribeNamespaceRequest(id=["workspace"])
        response = memory_ns_client.describe_namespace(describe_req)
        assert response is not None

    def test_namespace_exists(self, memory_ns_client):
        """Test checking if a namespace exists."""
        # Create namespace
        create_req = CreateNamespaceRequest(id=["workspace"])
        memory_ns_client.create_namespace(create_req)

        # Check it exists (should not raise)
        exists_req = NamespaceExistsRequest(id=["workspace"])
        memory_ns_client.namespace_exists(exists_req)

    def test_namespace_not_exists(self, memory_ns_client):
        """Test that a non-existent namespace raises NamespaceNotFoundError."""
        exists_req = NamespaceExistsRequest(id=["nonexistent"])

        with pytest.raises(NamespaceNotFoundError):
            memory_ns_client.namespace_exists(exists_req)

    def test_drop_empty_namespace(self, memory_ns_client):
        """Test dropping an empty namespace."""
        # Create namespace
        create_req = CreateNamespaceRequest(id=["workspace"])
        memory_ns_client.create_namespace(create_req)

        # Drop it
        drop_req = DropNamespaceRequest(id=["workspace"])
        response = memory_ns_client.drop_namespace(drop_req)
        assert response is not None

    def test_list_namespaces(self, memory_ns_client):
        """Test listing namespaces."""
        # Create some child namespaces under a parent
        memory_ns_client.create_namespace(CreateNamespaceRequest(id=["parent"]))
        memory_ns_client.create_namespace(
            CreateNamespaceRequest(id=["parent", "child1"])
        )
        memory_ns_client.create_namespace(
            CreateNamespaceRequest(id=["parent", "child2"])
        )

        # List namespaces under parent
        list_req = ListNamespacesRequest(id=["parent"])
        response = memory_ns_client.list_namespaces(list_req)

        assert response is not None
        # Should find the child namespaces
        assert len(response.namespaces) >= 2


class TestLanceNamespaceConnect:
    """Tests for lance.namespace.connect integration."""

    @pytest.mark.parametrize(
        "use_custom", [False, True], ids=["DirectoryNS", "CustomNS"]
    )
    def test_connect_with_properties(self, use_custom):
        """Test creating DirectoryNamespace via lance.namespace.connect()."""
        unique_id = uuid.uuid4().hex[:8]
        properties = {
            "root": f"memory://test_connect_{unique_id}",
            "manifest_enabled": "true",
            "dir_listing_enabled": "true",
            "dir_listing_to_manifest_migration_enabled": "true",
        }

        # Connect via lance.namespace.connect
        # should use lance.namespace.DirectoryNamespace
        inner_ns_client = connect("dir", properties)

        # Verify it's a DirectoryNamespace instance
        assert isinstance(inner_ns_client, lance.namespace.DirectoryNamespace)

        # Wrap if testing CustomNamespace
        ns_client = _wrap_if_custom(inner_ns_client, use_custom)

        # Verify it works
        create_req = CreateTableRequest(id=["test_table"])
        table_data = create_test_data()
        ipc_data = table_to_ipc_bytes(table_data)
        response = ns_client.create_table(create_req, ipc_data)
        assert response is not None

        # Verify we can list the table
        list_req = ListTablesRequest(id=[])
        list_response = ns_client.list_tables(list_req)
        assert len(list_response.tables) == 1
        # tables is a list of strings
        assert list_response.tables[0] == "test_table"

    @pytest.mark.parametrize(
        "use_custom", [False, True], ids=["DirectoryNS", "CustomNS"]
    )
    def test_connect_with_storage_options(self, use_custom):
        """Test creating DirectoryNamespace with storage options via connect()."""
        unique_id = uuid.uuid4().hex[:8]
        properties = {
            "root": f"memory://test_storage_{unique_id}",
            "storage.some_option": "value",  # Test storage.* prefix
        }

        # This should work without errors
        inner_ns_client = connect("dir", properties)
        assert isinstance(inner_ns_client, lance.namespace.DirectoryNamespace)

        # Wrap if testing CustomNamespace
        ns_client = _wrap_if_custom(inner_ns_client, use_custom)

        # Verify it can be used for basic operations
        create_ns_req = CreateNamespaceRequest(id=["test_ns"])
        ns_client.create_namespace(create_ns_req)


def _get_ops_metric(ns_client, metric_name: str) -> int:
    """Helper to get a specific metric count from namespace client ops metrics."""
    metrics = ns_client.retrieve_ops_metrics()
    return metrics.get(metric_name, 0)


@pytest.mark.parametrize(
    "initial,current,relocated",
    [
        pytest.param(None, None, False, id="caller-only"),
        pytest.param(None, "other", True, id="changed"),
        pytest.param("catalog", None, True, id="withdrawn"),
        pytest.param("caller", None, True, id="same-value-withdrawn"),
        pytest.param("catalog", "catalog", False, id="namespace-override"),
    ],
)
def test_managed_asof_endpoint_origin(tmp_path, initial, current, relocated):
    # A local table exercises the same option comparison without an S3 service.
    inner = lance.namespace.DirectoryNamespace(
        root=str(tmp_path),
        table_version_tracking_enabled="true",
        manifest_enabled="true",
    )
    table_id = ["items"]
    data = pa.table({"id": [1, 2]})
    ds = lance.write_dataset(
        data, namespace_client=inner, table_id=table_id, max_rows_per_file=1
    )
    cutoff = ds.versions()[0]["timestamp"] + timedelta(seconds=1)

    class Catalog(CustomNamespace):
        endpoint = initial

        def describe_table(self, request):
            response = super().describe_table(request)
            options = {"user_agent": "catalog"}
            if self.endpoint is not None:
                options["endpoint"] = self.endpoint
            self.endpoint = current
            return response.model_copy(update={"storage_options": options})

    context = (
        pytest.raises(ValueError, match="opened location")
        if relocated
        else nullcontext()
    )
    with context:
        snapshot = lance.dataset(
            namespace_client=Catalog(inner),
            table_id=table_id,
            storage_options={"endpoint": "caller"},
            asof=cutoff,
        )
        assert snapshot.to_table() == data


@pytest.mark.parametrize("use_custom", [False, True], ids=["DirectoryNS", "CustomNS"])
def test_external_manifest_store_invokes_namespace_apis(use_custom):
    """Test that namespace APIs are invoked correctly for managed versioning.

    This test mirrors:
    - Rust: test_external_manifest_store_invokes_namespace_apis
    - Java: testExternalManifestStoreInvokesNamespaceApis

    It verifies:
    1. list_table_versions is called when opening dataset (latest version)
    2. create_table_version is called exactly once during append
    3. describe_table_version is called when opening specific version

    Uses native ops_metrics_enabled to track API calls instead of custom wrapper.
    The test is parameterized to verify both DirectoryNamespace and CustomNamespace.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        # Use native namespace with ops metrics enabled
        inner_ns_client = lance.namespace.DirectoryNamespace(
            root=tmpdir,
            table_version_tracking_enabled="true",
            manifest_enabled="true",
            ops_metrics_enabled="true",
        )
        ns_client = _wrap_if_custom(inner_ns_client, use_custom)

        # Create parent namespace first (like Rust/Java tests)
        ns_client.create_namespace(CreateNamespaceRequest(id=["workspace"]))

        table_id = ["workspace", "test_table"]

        # Create initial table
        table1 = pa.Table.from_pylist([{"a": 1, "b": 2}, {"a": 10, "b": 20}])
        ds = lance.write_dataset(
            table1, namespace_client=ns_client, table_id=table_id, mode="create"
        )
        assert ds.count_rows() == 2
        assert len(ds.versions()) == 1

        # Verify describe_table returns managed_versioning=True
        describe_resp = ns_client.describe_table(DescribeTableRequest(id=table_id))
        assert describe_resp.managed_versioning is True, (
            f"Expected managed_versioning=True, got {describe_resp.managed_versioning}"
        )

        # Open dataset through namespace - should call list_table_versions for latest
        # Use inner_ns_client for metrics since CustomNamespace delegates to it
        initial_list_count = _get_ops_metric(inner_ns_client, "list_table_versions")
        ds_from_ns_client = lance.dataset(namespace_client=ns_client, table_id=table_id)
        assert ds_from_ns_client.count_rows() == 2
        assert ds_from_ns_client.version == 1
        assert (
            _get_ops_metric(inner_ns_client, "list_table_versions")
            == initial_list_count + 1
        ), "list_table_versions should be called once when opening latest version"

        # Verify create_table_version was called once during CREATE
        assert _get_ops_metric(inner_ns_client, "create_table_version") == 1, (
            "create_table_version should have been called once during CREATE"
        )

        # Append data - should call create_table_version again
        table2 = pa.Table.from_pylist([{"a": 100, "b": 200}, {"a": 1000, "b": 2000}])
        ds = lance.write_dataset(
            table2, namespace_client=ns_client, table_id=table_id, mode="append"
        )
        assert ds.count_rows() == 4
        assert len(ds.versions()) == 2

        assert _get_ops_metric(inner_ns_client, "create_table_version") == 2, (
            "create_table_version should be called twice (CREATE + APPEND)"
        )

        # Open latest version - should call list_table_versions
        list_count_before_latest = _get_ops_metric(
            inner_ns_client, "list_table_versions"
        )
        latest_ds = lance.dataset(namespace_client=ns_client, table_id=table_id)
        assert latest_ds.count_rows() == 4
        assert latest_ds.version == 2
        assert (
            _get_ops_metric(inner_ns_client, "list_table_versions")
            == list_count_before_latest + 1
        ), "list_table_versions should be called once when opening latest version"

        # Open specific version (v1) - should call describe_table_version
        describe_count_before_v1 = _get_ops_metric(
            inner_ns_client, "describe_table_version"
        )
        v1_ds = lance.dataset(namespace_client=ns_client, table_id=table_id, version=1)
        assert v1_ds.count_rows() == 2
        assert v1_ds.version == 1
        assert (
            _get_ops_metric(inner_ns_client, "describe_table_version")
            == describe_count_before_v1 + 1
        ), "describe_table_version should be called once when opening version 1"


@pytest.mark.parametrize("access", ["fields", "mapping"])
def test_managed_namespace_reads_version_requests(tmp_path, access):
    """A catalog can read version requests by field, as typed, or by key."""

    class Catalog(CustomNamespace):
        detached = []

        def list_table_versions(self, request):
            assert request["id"] == request.get("id") == ["t"]
            for copied in (
                copy.copy(request),
                copy.deepcopy(request),
                pickle.loads(pickle.dumps(request)),
            ):
                assert copied == request
                assert copied.id == ["t"]
            if access == "fields":
                assert request.id == ["t"]
                request = ListTableVersionsRequest(
                    id=request.id,
                    branch=request.branch,
                    page_token=request.page_token,
                    limit=request.limit,
                    descending=request.descending,
                )
            response = super().list_table_versions(request)
            # A catalog may list detached versions too.
            response.versions = [*self.detached, *response.versions]
            return response

        def create_table_version(self, request):
            if access == "fields":
                request = CreateTableVersionRequest(
                    id=request.id,
                    version=request.version,
                    branch=request.branch,
                    manifest_path=request.manifest_path,
                    manifest_size=request.manifest_size,
                    e_tag=request.e_tag,
                    naming_scheme=request.naming_scheme,
                )
            else:
                request = dict(request)
            response = super().create_table_version(request)
            if response.version.version >= 2**63:
                self.detached.append(response.version)
            return response

    client = Catalog(
        lance.namespace.DirectoryNamespace(
            root=str(tmp_path), table_version_tracking_enabled="true"
        )
    )
    table = {"namespace_client": client, "table_id": ["t"]}
    lance.write_dataset(pa.table({"a": [1]}), **table)
    dataset = lance.write_dataset(pa.table({"a": [2]}), mode="append", **table)

    fragments = lance.fragment.write_fragments(pa.table({"a": [3]}), dataset)
    detached = lance.LanceDataset.commit(
        dataset,
        lance.LanceOperation.Append(fragments),
        read_version=dataset.version,
        detached=True,
    )
    assert [record.version for record in client.detached] == [detached.version]
    described = client.describe_table_version(
        DescribeTableVersionRequest(id=["t"], version=detached.version)
    )
    assert described.version.version == detached.version

    latest = lance.dataset(**table)
    assert latest.version == 2
    assert latest.to_table()["a"].to_pylist() == [1, 2]


@pytest.fixture
def managed_tag_history(tmp_path):
    namespace = CustomNamespace(
        lance.namespace.DirectoryNamespace(
            root=str(tmp_path), table_version_tracking_enabled="true"
        )
    )
    table = {"namespace_client": namespace, "table_id": ["history"]}
    for value in range(1, 5):
        lance.write_dataset(
            pa.table({"id": [value]}),
            **table,
            mode="create" if value == 1 else "overwrite",
        )
    return namespace, table, lance.dataset(**table)


@pytest.mark.parametrize("mode", ["append", "overwrite", "commit"])
def test_managed_write_rejects_storage_lock(managed_tag_history, mode, tmp_path):
    _, table, dataset = managed_tag_history
    before = set(tmp_path.rglob("*"))
    with pytest.raises(ValueError, match="commit_lock"):
        if mode == "commit":
            dataset.commit(
                dataset.uri,
                lance.LanceOperation.Append([]),
                read_version=dataset.version,
                commit_lock=nullcontext,
                namespace_client_managed_versioning=True,
                **table,
            )
        else:
            lance.write_dataset(
                pa.table({"id": [5]}), mode=mode, commit_lock=nullcontext, **table
            )
    assert set(tmp_path.rglob("*")) == before
    assert lance.dataset(**table).version == lance.dataset(dataset.uri).version == 4


@pytest.mark.parametrize("managed", [True, False])
def test_namespace_create_lock(tmp_path, managed):
    ns = lance.namespace.DirectoryNamespace(
        root=str(tmp_path), table_version_tracking_enabled=str(managed).lower()
    )
    table = {"namespace_client": ns, "table_id": ["history"]}
    calls = []

    def lock(version):
        calls.append(version)
        return nullcontext()

    lance.write_dataset(pa.table({"id": [1]}), commit_lock=lock, **table)
    assert calls == ([] if managed else [1])
    assert lance.dataset(**table).to_table()["id"].to_pylist() == [1]


@pytest.mark.parametrize("operation", ["cleanup_old_versions", "expire_versions"])
def test_managed_tag_retention(managed_tag_history, monkeypatch, operation):
    namespace, table, dataset = managed_tag_history
    dataset.tags.create("pin", 2)
    tokens = []

    def describe(request):
        assert request.id == table["table_id"]
        assert request.version is None
        if isinstance(request, dict):
            assert request["id"] == request.get("id") == request.model_dump()["id"]
        return namespace._inner.describe_table(request)

    class EmptyPage:
        def model_dump(self):
            return {"tags": {}, "page_token": "more"}

        def to_dict(self):
            raise AssertionError("custom callbacks serialize with model_dump()")

    def catalog_tags(request):
        assert isinstance(request, ListTableTagsRequest)
        assert request.id == table["table_id"]
        token = request.page_token
        tokens.append(token)
        if token is None:
            return EmptyPage()
        assert token == "more"
        return ListTableTagsResponse.from_dict(
            {
                "tags": {
                    "pin": {"branch": "main", "version": 1, "manifestSize": 0},
                },
                "page_token": "",
            }
        )

    monkeypatch.setattr(namespace, "describe_table", describe)
    monkeypatch.setattr(namespace, "list_table_tags", catalog_tags)
    options = (
        {"versions": [1, 2, 3]}
        if operation == "cleanup_old_versions"
        else {"before_version": 4}
    )
    preview = getattr(dataset, "explain_" + operation)
    execute = getattr(dataset, operation)
    for run in (preview, execute):
        with pytest.raises(OSError, match="tagged version"):
            run(**options)
    assert lance.dataset(**table, version=3).to_table()["id"].to_pylist() == [3]

    options["error_if_tagged_old_versions"] = False
    plan = preview(**options)
    with pytest.raises(OSError, match="independent version records"):
        execute(**options)
    assert tokens == [None, "more"] * 4
    assert [v["version"] for v in lance.dataset(**table).versions()] == [1, 2, 3, 4]
    assert lance.dataset(**table, version=3).to_table()["id"].to_pylist() == [3]

    # Mirror both pins in storage before using the native directory provider.
    native = lance.dataset(
        namespace_client=namespace._inner, table_id=table["table_id"]
    )
    native.tags.create("catalog_pin", 1)
    stats = getattr(native, operation)(**options)
    if operation == "cleanup_old_versions":
        assert plan.stats.old_versions == stats.old_versions == 1
    else:
        assert plan.versions == [3]
        assert plan.tagged_but_kept == [1, 2]
        assert stats.versions_removed == 1
    assert [v["version"] for v in lance.dataset(**table).versions()] == [1, 2, 4]
    for version in (1, 2, 4):
        assert lance.dataset(**table, version=version).to_table()["id"].to_pylist() == [
            version
        ]


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("unavailable", "tag service unavailable"),
        ("cycle", "repeated a page token"),
        ("invalid", "negative version"),
        ("unverified_detached", "unverified negative version"),
        ("unsupported", "unsupported"),
    ],
)
def test_incomplete_managed_tag_inventory(
    managed_tag_history, monkeypatch, failure, message
):
    namespace, table, dataset = managed_tag_history

    def catalog_tags(request):
        if failure == "unsupported":
            raise NotImplementedError("unsupported")
        if request.page_token is None or failure == "cycle":
            return {"tags": {}, "page_token": "more"}
        if failure == "unavailable":
            raise OSError("tag service unavailable")
        version = -2 if failure == "unverified_detached" else -1
        return {"tags": {"pin": {"version": version, "manifestSize": 0}}}

    monkeypatch.setattr(namespace, "list_table_tags", catalog_tags)
    with pytest.raises(OSError, match=message) as exc:
        dataset.cleanup_old_versions(versions=[1], error_if_tagged_old_versions=False)
    if failure in ("unsupported", "unavailable"):
        assert "list_table_tags" in str(exc.value)
        assert "history" in str(exc.value)
    assert lance.dataset(**table, version=1).to_table()["id"].to_pylist() == [1]

    monkeypatch.setattr(namespace, "list_table_tags", lambda _: {"tags": {}})
    with pytest.raises(OSError, match="independent version records"):
        dataset.cleanup_old_versions(versions=[1])


def test_rest_cleanup_preserves_version_files(managed_tag_history, tmp_path):
    _, table, _ = managed_tag_history
    config = {"root": str(tmp_path), "table_version_tracking_enabled": "true"}
    with lance.namespace.RestAdapter("dir", config, port=0) as adapter:
        rest = lance.namespace.RestNamespace(uri=f"http://127.0.0.1:{adapter.port}")
        table = {**table, "namespace_client": rest}
        dataset = lance.dataset(**table)
        before = {p for p in tmp_path.rglob("*") if p.is_file()}
        assert dataset.explain_expire_versions(before_version=2).versions == [1]
        with pytest.raises(OSError, match="independent version records"):
            dataset.expire_versions(before_version=2)
        with pytest.raises(OSError, match="independent version records"):
            dataset.cleanup_old_versions(versions=[1])
        assert {p for p in tmp_path.rglob("*") if p.is_file()} == before
        assert lance.dataset(**table, version=1).to_table()["id"].to_pylist() == [1]


def test_managed_tag_retention_rebound_table(
    managed_tag_history, tmp_path, monkeypatch
):
    namespace, table, stale = managed_tag_history

    # Changing only a routing option must stop maintenance before listing tags.
    def moved(request):
        response = namespace._inner.describe_table(request)
        response.storage_options = {"aws_endpoint": "https://other.example"}
        return response

    with monkeypatch.context() as patch:
        patch.setattr(namespace, "describe_table", moved)
        patch.setattr(
            namespace, "list_table_tags", lambda _: pytest.fail("listed tags")
        )
        with pytest.raises(OSError, match="no longer refers to the opened location"):
            stale.expire_versions(before_version=2)

    replacement = lance.namespace.DirectoryNamespace(
        root=str(tmp_path / "replacement"), table_version_tracking_enabled="true"
    )
    lance.write_dataset(
        pa.table({"id": [99]}), namespace_client=replacement, table_id=table["table_id"]
    )
    original = stale.uri
    monkeypatch.setattr(namespace, "_inner", replacement)
    with pytest.raises(OSError, match="no longer refers to the opened location"):
        stale.cleanup_old_versions(versions=[1])
    assert lance.dataset(original, version=1).to_table()["id"].to_pylist() == [1]
    fresh = lance.dataset(**table)
    assert fresh.cleanup_old_versions(versions=[1]).old_versions == 0
    assert fresh.to_table()["id"].to_pylist() == [99]


def test_managed_asof_current_branch(managed_tag_history, monkeypatch):
    namespace, _, main = managed_tag_history
    dev = main.create_branch("dev")
    dev = lance.write_dataset(pa.table({"id": [5]}), dev, mode="append")
    requests = []

    def list_versions(request):
        requests.append(("list", request.model_dump().get("branch")))
        return namespace._inner.list_table_versions(request)

    def describe_version(request):
        requests.append(("describe", request.model_dump().get("branch")))
        return namespace._inner.describe_table_version(request)

    monkeypatch.setattr(namespace, "list_table_versions", list_versions)
    monkeypatch.setattr(namespace, "describe_table_version", describe_version)
    snapshot = dev.checkout_asof(dev.get_version()["timestamp"])
    assert snapshot.version == 4
    assert snapshot.uri == dev.uri
    assert snapshot.to_table()["id"].to_pylist() == [4]
    assert ("list", "dev") in requests
    assert ("describe", "dev") in requests


def test_versions_before_managed_history(managed_tag_history, monkeypatch):
    namespace, table, dataset = managed_tag_history
    request = DescribeTableVersionRequest(id=table["table_id"], version=4)
    head = namespace._inner.describe_table_version(request)
    canonical = Path("/") / head.version.manifest_path
    nested = canonical.parent / "0" / canonical.name
    nested.parent.mkdir()
    canonical.rename(nested)
    head.version.manifest_path = nested.as_posix().lstrip("/")

    # Only the head is registered. Older versions predate registration.
    monkeypatch.setattr(
        namespace,
        "list_table_versions",
        lambda _: ListTableVersionsResponse(versions=[head.version]),
    )
    monkeypatch.setattr(namespace, "describe_table_version", lambda _: head)
    backup = canonical.with_name("3.backup.manifest")
    shutil.copyfile(nested, backup)
    assert dataset.count_versions() == 5
    page = dataset.versions_before(5, limit=2)
    assert [v["version"] for v in page] == [4, 3]
    assert [v["version"] for v in dataset.versions_before(3)] == [2, 1]
    backup.unlink()

    # A maintenance pass must retain the registered head and its data.
    assert dataset.cleanup_old_versions(older_than=timedelta(days=1)).old_versions == 0
    assert lance.dataset(**table, version=4).to_table()["id"].to_pylist() == [4]
    nested.unlink()
    assert [v["version"] for v in dataset.versions_before(4, limit=1)] == [3]
    with pytest.raises(ValueError, match="Not found"):
        dataset.versions_before(5, limit=1)


def _register_manifest(namespace, table, monkeypatch, version):
    # Detached versions have no directory catalog record. Locate their
    # manifest next to the latest attached one.
    detached = version >= 2**63
    request = DescribeTableVersionRequest(
        id=table["table_id"], version=4 if detached else version
    )
    record = namespace._inner.describe_table_version(request)
    canonical = Path("/") / record.version.manifest_path
    if detached:
        canonical = canonical.with_name(f"d{version}.manifest")
    registered = canonical.parent.parent / "registry" / canonical.name
    registered.parent.mkdir()
    canonical.rename(registered)
    record = DescribeTableVersionResponse.from_dict(
        {
            "version": {
                "version": version,
                "manifest_path": registered.as_posix().lstrip("/"),
                "manifest_size": registered.stat().st_size,
            }
        }
    )

    def describe_version(request):
        if request.version == version:
            return record
        return namespace._inner.describe_table_version(request)

    monkeypatch.setattr(namespace, "describe_table_version", describe_version)
    return canonical


@pytest.mark.parametrize("shadow", [False, True])
@pytest.mark.parametrize("catalog_tag", [True, False], ids=["catalog", "storage"])
def test_managed_tag_off_directory_manifest(
    managed_tag_history, tmp_path, monkeypatch, shadow, catalog_tag
):
    namespace, table, dataset = managed_tag_history
    if not catalog_tag:
        dataset.tags.create("pin", 1)
    canonical = _register_manifest(namespace, table, monkeypatch, 1)
    if shadow:
        decoy = tmp_path / "decoy"
        lance.write_dataset(pa.table({"id": [99]}), decoy)
        shutil.copyfile(next((decoy / "_versions").glob("*.manifest")), canonical)
        shutil.copytree(
            decoy / "data", canonical.parent.parent / "data", dirs_exist_ok=True
        )

    monkeypatch.setattr(
        namespace,
        "list_table_tags",
        lambda _: {
            "tags": {"pin": {"version": 1, "manifestSize": 0}} if catalog_tag else {}
        },
    )

    def pinned_rows():
        return (
            lance.dataset(**table, version=1 if catalog_tag else "pin")
            .to_table()["id"]
            .to_pylist()
        )

    assert pinned_rows() == [1]
    with pytest.raises(OSError, match="tagged version"):
        dataset.expire_versions(before_version=2)
    options = {"before_version": 2, "error_if_tagged_old_versions": False}
    plan = dataset.explain_expire_versions(**options)
    assert plan.tagged_but_kept == [1]
    assert plan.stats.versions_retained == 4
    assert dataset.expire_versions(**options).versions_removed == 0
    for run in (dataset.explain_cleanup_old_versions, dataset.cleanup_old_versions):
        with pytest.raises(OSError, match="tagged version"):
            run(versions=[1], delete_unverified=True)
    cleanup = {
        "versions": [1, 2],
        "delete_unverified": True,
        "error_if_tagged_old_versions": False,
    }
    assert dataset.explain_cleanup_old_versions(**cleanup).stats.old_versions == 1
    with pytest.raises(OSError, match="independent version records"):
        dataset.cleanup_old_versions(**cleanup)
    assert pinned_rows() == [1]
    assert lance.dataset(**table).to_table()["id"].to_pylist() == [4]


@pytest.mark.parametrize("registered", [False, True], ids=["canonical", "registered"])
def test_managed_tag_retention_detached(
    managed_tag_history, tmp_path, monkeypatch, registered
):
    namespace, table, dataset = managed_tag_history
    raw = lance.dataset(dataset.uri)
    fragment = lance.LanceFragment.create(raw.uri, pa.table({"id": [7]}))
    detached = raw.commit(
        raw.uri,
        lance.LanceOperation.Append([fragment]),
        read_version=raw.version,
        detached=True,
    )
    raw.tags.create("staged", detached.version)
    if registered:
        _register_manifest(namespace, table, monkeypatch, detached.version)

    def staged_rows():
        return lance.dataset(**table, version="staged").to_table()["id"].to_pylist()

    assert staged_rows() == [4, 7]
    plan = dataset.explain_cleanup_old_versions(versions=[1], delete_unverified=True)
    assert plan.stats.old_versions == 1
    with pytest.raises(OSError, match="independent version records"):
        dataset.cleanup_old_versions(versions=[1], delete_unverified=True)
    assert staged_rows() == [4, 7]
    config = {"root": str(tmp_path), "table_version_tracking_enabled": "true"}
    with lance.namespace.RestAdapter("dir", config, port=0) as adapter:
        rest = lance.namespace.RestNamespace(uri=f"http://127.0.0.1:{adapter.port}")
        monkeypatch.setattr(namespace, "_inner", rest)
        plan = dataset.explain_expire_versions(before_version=3)
        assert plan.versions == [1, 2]
        assert plan.stats.versions_retained == 2
        page = rest.list_table_tags(
            ListTableTagsRequest(id=table["table_id"])
        ).to_dict()
        monkeypatch.setattr(namespace, "list_table_tags", lambda _: page)
        with pytest.raises(OSError, match="independent version records"):
            dataset.expire_versions(before_version=3)
        assert page["tags"]["staged"]["version"] == detached.version
        assert staged_rows() == [4, 7]


def test_dataset_namespace_open_does_not_pass_version_to_describe_table():
    """Dataset versions are applied to dataset open, not namespace describe_table."""

    class VersionRejectingNamespace(CustomNamespace):
        def __init__(self, inner: lance.namespace.DirectoryNamespace):
            super().__init__(inner)
            self.describe_versions = []

        def describe_table(
            self, request: DescribeTableRequest
        ) -> DescribeTableResponse:
            self.describe_versions.append(request.version)
            assert request.version is None
            return super().describe_table(request)

    with tempfile.TemporaryDirectory() as tmpdir:
        inner_ns_client = lance.namespace.DirectoryNamespace(root=tmpdir)
        ns_client = VersionRejectingNamespace(inner_ns_client)
        table_id = ["test_table"]

        table1 = pa.Table.from_pylist([{"a": 1}, {"a": 2}])
        ds = lance.write_dataset(
            table1, namespace_client=ns_client, table_id=table_id, mode="create"
        )
        assert ds.count_rows() == 2
        assert ds.version == 1

        table2 = pa.Table.from_pylist([{"a": 3}])
        ds = lance.write_dataset(
            table2, namespace_client=ns_client, table_id=table_id, mode="append"
        )
        assert ds.count_rows() == 3
        assert ds.version == 2

        version_one = lance.dataset(
            namespace_client=ns_client, table_id=table_id, version=1
        )
        assert version_one.count_rows() == 2
        assert version_one.version == 1
        assert ns_client.describe_versions
        assert all(version is None for version in ns_client.describe_versions)


def test_dataset_namespace_requests_vended_credentials(tmp_path):
    """Opening and writing a namespace table ask the namespace for credentials.

    The spec lets a namespace skip vended credentials when ``vend_credentials``
    is unset, so a server that vends only when asked must still hand them to
    ``lance.dataset`` and ``lance.write_dataset``.
    """

    class VendOnRequestNamespace(CustomNamespace):
        def __init__(self, inner: lance.namespace.DirectoryNamespace):
            super().__init__(inner)
            self.requests = []

        def _vend(self, operation, request, response):
            self.requests.append((operation, request.vend_credentials))
            response.storage_options = (
                {"test_credential": "vended"} if request.vend_credentials else None
            )
            return response

        def declare_table(self, request: DeclareTableRequest) -> DeclareTableResponse:
            return self._vend("declare_table", request, super().declare_table(request))

        def describe_table(
            self, request: DescribeTableRequest
        ) -> DescribeTableResponse:
            return self._vend(
                "describe_table", request, super().describe_table(request)
            )

    ns_client = VendOnRequestNamespace(
        lance.namespace.DirectoryNamespace(root=str(tmp_path))
    )
    table_id = ["test_table"]

    def assert_vended(ds):
        accessor = ds.storage_options_accessor
        assert accessor is not None and accessor.has_provider()
        assert accessor.get_storage_options()["test_credential"] == "vended"

    for mode in ["create", "append", "overwrite"]:
        ds = lance.write_dataset(
            pa.table({"a": [1, 2]}),
            namespace_client=ns_client,
            table_id=table_id,
            mode=mode,
        )
        assert_vended(ds)

    ds = lance.dataset(namespace_client=ns_client, table_id=table_id)
    assert_vended(ds)
    assert ds.to_table() == pa.table({"a": [1, 2]})

    assert ns_client.requests[0] == ("declare_table", True)
    assert all(vend is True for _, vend in ns_client.requests), ns_client.requests


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="Windows file locking prevents reliable concurrent filesystem operations",
)
class TestConcurrentOperations:
    """Tests for concurrent table operations.

    These tests mirror the Rust and Java concurrent tests to ensure
    the DirectoryNamespace handles concurrent create/drop operations correctly.
    Tests are parameterized via temp_ns_client fixture to test both
    DirectoryNamespace and CustomNamespace.
    """

    def test_concurrent_create_and_drop_single_instance(self, temp_ns_client):
        """Test concurrent create/drop with single namespace instance."""
        import concurrent.futures

        # Initialize namespace first - create parent namespace to ensure __manifest
        # table is created before concurrent operations
        create_ns_req = CreateNamespaceRequest(id=["test_ns"])
        temp_ns_client.create_namespace(create_ns_req)

        num_tables = 10
        success_count = 0
        fail_count = 0
        lock = Lock()

        def create_and_drop_table(table_index):
            nonlocal success_count, fail_count
            try:
                table_name = f"concurrent_table_{table_index}"
                table_id = ["test_ns", table_name]
                table_data = create_test_data()
                ipc_data = table_to_ipc_bytes(table_data)

                # Create table
                create_req = CreateTableRequest(id=table_id)
                temp_ns_client.create_table(create_req, ipc_data)

                # Drop table
                drop_req = DropTableRequest(id=table_id)
                temp_ns_client.drop_table(drop_req)

                with lock:
                    success_count += 1
            except Exception as e:
                with lock:
                    fail_count += 1
                raise e

        with concurrent.futures.ThreadPoolExecutor(max_workers=num_tables) as executor:
            futures = [
                executor.submit(create_and_drop_table, i) for i in range(num_tables)
            ]
            concurrent.futures.wait(futures)

        assert success_count == num_tables, (
            f"Expected {num_tables} successes, got {success_count}"
        )
        assert fail_count == 0, f"Expected 0 failures, got {fail_count}"

        # Verify all tables are dropped
        list_req = ListTablesRequest(id=["test_ns"])
        response = temp_ns_client.list_tables(list_req)
        assert len(response.tables) == 0, "All tables should be dropped"

    @pytest.mark.parametrize(
        "use_custom", [False, True], ids=["DirectoryNS", "CustomNS"]
    )
    def test_concurrent_create_and_drop_multiple_instances(self, use_custom):
        """Test concurrent create/drop with multiple namespace instances."""
        import concurrent.futures

        with tempfile.TemporaryDirectory() as tmpdir:
            # Initialize namespace first with a single instance to ensure __manifest
            # table is created and parent namespace exists before concurrent operations
            init_ns_client = connect(
                "dir",
                {"root": f"file://{tmpdir}", "commit_retries": "2147483647"},
            )
            init_ns_client = _wrap_if_custom(init_ns_client, use_custom)
            create_ns_req = CreateNamespaceRequest(id=["test_ns"])
            init_ns_client.create_namespace(create_ns_req)

            num_tables = 10
            success_count = 0
            fail_count = 0
            lock = Lock()

            def create_and_drop_table(table_index):
                nonlocal success_count, fail_count
                try:
                    # Each thread creates its own namespace client instance
                    # Use high commit_retries to handle version collisions
                    local_ns_client = connect(
                        "dir",
                        {"root": f"file://{tmpdir}", "commit_retries": "2147483647"},
                    )
                    local_ns_client = _wrap_if_custom(local_ns_client, use_custom)

                    table_name = f"multi_ns_table_{table_index}"
                    table_id = ["test_ns", table_name]
                    table_data = create_test_data()
                    ipc_data = table_to_ipc_bytes(table_data)

                    # Create table
                    create_req = CreateTableRequest(id=table_id)
                    local_ns_client.create_table(create_req, ipc_data)

                    # Drop table
                    drop_req = DropTableRequest(id=table_id)
                    local_ns_client.drop_table(drop_req)

                    with lock:
                        success_count += 1
                except Exception as e:
                    with lock:
                        fail_count += 1
                    raise e

            with concurrent.futures.ThreadPoolExecutor(
                max_workers=num_tables
            ) as executor:
                futures = [
                    executor.submit(create_and_drop_table, i) for i in range(num_tables)
                ]
                concurrent.futures.wait(futures)

            assert success_count == num_tables, (
                f"Expected {num_tables} successes, got {success_count}"
            )
            assert fail_count == 0, f"Expected 0 failures, got {fail_count}"

            # Verify with a fresh namespace client instance
            verify_ns_client = connect(
                "dir", {"root": f"file://{tmpdir}", "commit_retries": "2147483647"}
            )
            verify_ns_client = _wrap_if_custom(verify_ns_client, use_custom)
            list_req = ListTablesRequest(id=["test_ns"])
            response = verify_ns_client.list_tables(list_req)
            assert len(response.tables) == 0, "All tables should be dropped"

    @pytest.mark.parametrize(
        "use_custom", [False, True], ids=["DirectoryNS", "CustomNS"]
    )
    def test_concurrent_create_then_drop_from_different_instance(self, use_custom):
        """Test creating from one set of instances, dropping from different ones."""
        import concurrent.futures

        with tempfile.TemporaryDirectory() as tmpdir:
            # Initialize namespace first with a single instance to ensure __manifest
            # table is created and parent namespace exists before concurrent operations
            init_ns_client = connect(
                "dir",
                {"root": f"file://{tmpdir}", "commit_retries": "2147483647"},
            )
            init_ns_client = _wrap_if_custom(init_ns_client, use_custom)
            create_ns_req = CreateNamespaceRequest(id=["test_ns"])
            init_ns_client.create_namespace(create_ns_req)

            num_tables = 10

            # Phase 1: Create all tables concurrently using separate namespace instances
            create_success_count = 0
            create_fail_count = 0
            create_lock = Lock()

            def create_table(table_index):
                nonlocal create_success_count, create_fail_count
                try:
                    # Use high commit_retries to handle version collisions
                    local_ns_client = connect(
                        "dir",
                        {"root": f"file://{tmpdir}", "commit_retries": "2147483647"},
                    )
                    local_ns_client = _wrap_if_custom(local_ns_client, use_custom)

                    table_name = f"cross_instance_table_{table_index}"
                    table_id = ["test_ns", table_name]
                    table_data = create_test_data()
                    ipc_data = table_to_ipc_bytes(table_data)

                    create_req = CreateTableRequest(id=table_id)
                    local_ns_client.create_table(create_req, ipc_data)

                    with create_lock:
                        create_success_count += 1
                except Exception as e:
                    with create_lock:
                        create_fail_count += 1
                    raise e

            with concurrent.futures.ThreadPoolExecutor(
                max_workers=num_tables
            ) as executor:
                futures = [executor.submit(create_table, i) for i in range(num_tables)]
                concurrent.futures.wait(futures)

            assert create_success_count == num_tables, (
                f"All creates should succeed, got {create_success_count}"
            )

            # Phase 2: Drop all tables concurrently using NEW namespace instances
            drop_success_count = 0
            drop_fail_count = 0
            drop_lock = Lock()

            def drop_table(table_index):
                nonlocal drop_success_count, drop_fail_count
                try:
                    # Use high commit_retries to handle version collisions
                    local_ns_client = connect(
                        "dir",
                        {"root": f"file://{tmpdir}", "commit_retries": "2147483647"},
                    )
                    local_ns_client = _wrap_if_custom(local_ns_client, use_custom)

                    table_name = f"cross_instance_table_{table_index}"
                    table_id = ["test_ns", table_name]

                    drop_req = DropTableRequest(id=table_id)
                    local_ns_client.drop_table(drop_req)

                    with drop_lock:
                        drop_success_count += 1
                except Exception as e:
                    with drop_lock:
                        drop_fail_count += 1
                    raise e

            with concurrent.futures.ThreadPoolExecutor(
                max_workers=num_tables
            ) as executor:
                futures = [executor.submit(drop_table, i) for i in range(num_tables)]
                concurrent.futures.wait(futures)

            assert drop_success_count == num_tables, (
                f"All drops should succeed, got {drop_success_count}"
            )
            assert drop_fail_count == 0, f"No drops should fail, got {drop_fail_count}"

            # Verify all tables are dropped
            verify_ns_client = connect(
                "dir", {"root": f"file://{tmpdir}", "commit_retries": "2147483647"}
            )
            verify_ns_client = _wrap_if_custom(verify_ns_client, use_custom)
            list_req = ListTablesRequest(id=["test_ns"])
            response = verify_ns_client.list_tables(list_req)
            assert len(response.tables) == 0, "All tables should be dropped"


class TestDataManipulation:
    """Tests for data manipulation operations."""

    def test_count_table_rows(self, temp_ns_client):
        """Test counting rows in a table."""
        # Create namespace and table
        create_ns_req = CreateNamespaceRequest(id=["workspace"])
        temp_ns_client.create_namespace(create_ns_req)

        table_data = create_test_data()  # 3 rows
        ipc_data = table_to_ipc_bytes(table_data)
        create_req = CreateTableRequest(id=["workspace", "test_table"])
        temp_ns_client.create_table(create_req, ipc_data)

        # Count rows
        count_req = CountTableRowsRequest(id=["workspace", "test_table"])
        count = temp_ns_client.count_table_rows(count_req).count
        assert count == 3

    def test_count_table_rows_with_filter(self, temp_ns_client):
        """Test counting rows with a filter predicate."""
        # Create namespace and table
        create_ns_req = CreateNamespaceRequest(id=["workspace"])
        temp_ns_client.create_namespace(create_ns_req)

        table_data = create_test_data()  # 3 rows with ages 30, 25, 35
        ipc_data = table_to_ipc_bytes(table_data)
        create_req = CreateTableRequest(id=["workspace", "test_table"])
        temp_ns_client.create_table(create_req, ipc_data)

        # Count rows with predicate
        count_req = CountTableRowsRequest(
            id=["workspace", "test_table"], predicate="age > 28"
        )
        count = temp_ns_client.count_table_rows(count_req).count
        assert count == 2  # Alice (30) and Charlie (35)

    def test_insert_into_table(self, temp_ns_client):
        """Test inserting data into a table."""
        # Create namespace and table
        create_ns_req = CreateNamespaceRequest(id=["workspace"])
        temp_ns_client.create_namespace(create_ns_req)

        table_data = create_test_data()  # 3 rows
        ipc_data = table_to_ipc_bytes(table_data)
        create_req = CreateTableRequest(id=["workspace", "test_table"])
        temp_ns_client.create_table(create_req, ipc_data)

        # Insert more data
        new_data = pa.Table.from_pylist(
            [
                {"id": 4, "name": "David", "age": 40},
                {"id": 5, "name": "Eve", "age": 22},
            ]
        )
        new_ipc_data = table_to_ipc_bytes(new_data)
        insert_req = InsertIntoTableRequest(
            id=["workspace", "test_table"], mode="append"
        )
        response = temp_ns_client.insert_into_table(insert_req, new_ipc_data)
        assert response is not None
        assert response.num_inserted_rows == 2
        assert response.version == 2

        # Verify row count increased
        count_req = CountTableRowsRequest(id=["workspace", "test_table"])
        count = temp_ns_client.count_table_rows(count_req).count
        assert count == 5

    def test_query_table(self, temp_ns_client):
        """Test querying a table."""
        # Create namespace and table
        create_ns_req = CreateNamespaceRequest(id=["workspace"])
        temp_ns_client.create_namespace(create_ns_req)

        table_data = create_test_data()  # 3 rows
        ipc_data = table_to_ipc_bytes(table_data)
        create_req = CreateTableRequest(id=["workspace", "test_table"])
        temp_ns_client.create_table(create_req, ipc_data)

        # Query table with empty vector (for non-vector queries)
        query_req = QueryTableRequest(id=["workspace", "test_table"], k=10, vector={})
        result_bytes = temp_ns_client.query_table(query_req).data
        assert result_bytes is not None
        assert len(result_bytes) > 0

        # Parse the result
        reader = pa.ipc.open_file(pa.BufferReader(result_bytes))
        result_table = reader.read_all()
        assert result_table.num_rows == 3
        assert "id" in result_table.column_names
        assert "name" in result_table.column_names

    def test_query_table_with_filter(self, temp_ns_client):
        """Test querying a table with a filter."""
        # Create namespace and table
        create_ns_req = CreateNamespaceRequest(id=["workspace"])
        temp_ns_client.create_namespace(create_ns_req)

        table_data = create_test_data()  # 3 rows
        ipc_data = table_to_ipc_bytes(table_data)
        create_req = CreateTableRequest(id=["workspace", "test_table"])
        temp_ns_client.create_table(create_req, ipc_data)

        # Query with filter and empty vector
        query_req = QueryTableRequest(
            id=["workspace", "test_table"], filter="age >= 30", k=10, vector={}
        )
        result_bytes = temp_ns_client.query_table(query_req).data
        reader = pa.ipc.open_file(pa.BufferReader(result_bytes))
        result_table = reader.read_all()
        assert result_table.num_rows == 2  # Alice and Charlie


class TestTableVersions:
    """Tests for table version operations."""

    def test_list_table_versions(self, temp_ns_client):
        """Test listing table versions."""
        # Create namespace and table
        create_ns_req = CreateNamespaceRequest(id=["workspace"])
        temp_ns_client.create_namespace(create_ns_req)

        table_data = create_test_data()
        ipc_data = table_to_ipc_bytes(table_data)
        create_req = CreateTableRequest(id=["workspace", "test_table"])
        temp_ns_client.create_table(create_req, ipc_data)

        # List versions
        list_req = ListTableVersionsRequest(id=["workspace", "test_table"])
        response = temp_ns_client.list_table_versions(list_req)
        assert response is not None
        assert len(response.versions) >= 1

    def test_describe_table_version(self, temp_ns_client):
        """Test describing a specific table version."""
        # Create namespace and table
        create_ns_req = CreateNamespaceRequest(id=["workspace"])
        temp_ns_client.create_namespace(create_ns_req)

        table_data = create_test_data()
        ipc_data = table_to_ipc_bytes(table_data)
        create_req = CreateTableRequest(id=["workspace", "test_table"])
        temp_ns_client.create_table(create_req, ipc_data)

        # Describe version 1
        describe_req = DescribeTableVersionRequest(
            id=["workspace", "test_table"], version=1
        )
        response = temp_ns_client.describe_table_version(describe_req)
        assert isinstance(response, DescribeTableVersionResponse)
        assert response.version.version == 1

    @pytest.mark.parametrize("namespace_impl", ["dir", "custom", "rest"])
    @pytest.mark.parametrize("request_kind", ["dict", "mapping", "model"])
    def test_create_and_batch_delete_table_versions(
        self, tmp_path, request, namespace_impl, request_kind
    ):
        """Every supported request form returns the response model."""
        use_request_model = request_kind == "model"
        mapping_type = UserDict if request_kind == "mapping" else dict
        if namespace_impl == "rest":
            adapter = lance.namespace.RestAdapter(
                "dir", {"root": str(tmp_path)}, port=0
            )
            adapter.start()
            request.addfinalizer(adapter.stop)
            ns_client = connect("rest", {"uri": f"http://127.0.0.1:{adapter.port}"})
        else:
            ns_client = _wrap_if_custom(
                connect("dir", {"root": str(tmp_path)}), namespace_impl == "custom"
            )
        ns_client.create_namespace(CreateNamespaceRequest(id=["workspace"]))
        table_id = ["workspace", "test_table"]
        ipc_data = table_to_ipc_bytes(create_test_data())
        ns_client.create_table(CreateTableRequest(id=table_id), ipc_data)

        describe_req = DescribeTableVersionRequest(id=table_id, version=1)
        described = ns_client.describe_table_version(
            describe_req
            if use_request_model
            else mapping_type(describe_req.model_dump())
        )
        assert isinstance(described, DescribeTableVersionResponse)
        assert described.version.version == 1
        manifest_path = described.version.manifest_path
        assert described.model_dump()["version"]["manifest_path"] == manifest_path

        # Stage a copy of the v1 manifest, as a writer would, and publish it as v2.
        manifest_name = posixpath.basename(manifest_path)
        (local_v1,) = [
            path
            for path in tmp_path.glob(f"*/_versions/{manifest_name}")
            if path.parent.parent.name != "__manifest"
        ]
        shutil.copy(local_v1, local_v1.with_name("staging.manifest"))
        staging_path = posixpath.join(
            posixpath.dirname(manifest_path), "staging.manifest"
        )
        create_req = CreateTableVersionRequest(
            id=table_id, version=2, manifest_path=staging_path
        )
        created = ns_client.create_table_version(
            create_req if use_request_model else mapping_type(create_req.model_dump())
        )
        assert isinstance(created, CreateTableVersionResponse)
        assert created.version.version == 2
        assert created.model_dump()["version"]["version"] == 2

        delete_req = BatchDeleteTableVersionsRequest(
            id=table_id, ranges=[VersionRange(start_version=1, end_version=2)]
        )
        deleted = ns_client.batch_delete_table_versions(
            delete_req if use_request_model else mapping_type(delete_req.model_dump())
        )
        assert isinstance(deleted, BatchDeleteTableVersionsResponse)
        assert deleted.deleted_count == 1
        assert deleted.model_dump()["deleted_count"] == 1

        listed = ns_client.list_table_versions(ListTableVersionsRequest(id=table_id))
        assert [v.version for v in listed.versions] == [2]

    def test_multiple_versions_via_insert(self, temp_ns_client):
        """Test that inserts create new versions."""
        # Create namespace and table
        create_ns_req = CreateNamespaceRequest(id=["workspace"])
        temp_ns_client.create_namespace(create_ns_req)

        table_data = create_test_data()
        ipc_data = table_to_ipc_bytes(table_data)
        create_req = CreateTableRequest(id=["workspace", "test_table"])
        temp_ns_client.create_table(create_req, ipc_data)

        # Insert more data to create version 2
        new_data = pa.Table.from_pylist([{"id": 4, "name": "David", "age": 40}])
        new_ipc_data = table_to_ipc_bytes(new_data)
        insert_req = InsertIntoTableRequest(
            id=["workspace", "test_table"], mode="append"
        )
        temp_ns_client.insert_into_table(insert_req, new_ipc_data)

        # List versions - should have at least 2
        list_req = ListTableVersionsRequest(id=["workspace", "test_table"])
        response = temp_ns_client.list_table_versions(list_req)
        assert len(response.versions) >= 2


class TestIndexOperations:
    """Tests for index operations."""

    def test_list_indices_empty(self, temp_ns_client):
        """Test listing indices on a table with no indices."""
        # Create table with a vector column
        import numpy as np

        vector_data = pa.Table.from_pydict(
            {
                "id": [1, 2, 3],
                "vector": pa.FixedSizeListArray.from_arrays(
                    pa.array(np.random.rand(12).astype(np.float32)), 4
                ),
            }
        )
        ipc_data = table_to_ipc_bytes(vector_data)
        create_req = CreateTableRequest(id=["vector_table"])
        temp_ns_client.create_table(create_req, ipc_data)

        # List indices (should be empty initially)
        list_req = ListTableIndicesRequest(id=["vector_table"])
        response = temp_ns_client.list_table_indices(list_req)
        assert response is not None
        # Initially no indices
        assert len(response.indexes) == 0

    def test_describe_table_index_stats(self, memory_ns_client):
        """Test describing index stats (even when no index exists)."""
        # Create namespace and table
        create_ns_req = CreateNamespaceRequest(id=["workspace"])
        memory_ns_client.create_namespace(create_ns_req)

        table_data = create_test_data()
        ipc_data = table_to_ipc_bytes(table_data)
        create_req = CreateTableRequest(id=["workspace", "test_table"])
        memory_ns_client.create_table(create_req, ipc_data)

        # Describe index stats for non-existent index should return empty/null stats
        describe_req = DescribeTableIndexStatsRequest(
            id=["workspace", "test_table"], index_name="nonexistent"
        )
        # This may raise an error or return empty stats depending on implementation
        try:
            response = memory_ns_client.describe_table_index_stats(describe_req)
            # If it succeeds, verify response structure
            assert response is not None
        except Exception:
            # Expected if index doesn't exist
            pass

    def test_create_scalar_index(self, temp_ns_client):
        """Test creating a scalar index."""
        # Create table at root level (without namespace)
        table_data = create_test_data()
        ipc_data = table_to_ipc_bytes(table_data)
        create_req = CreateTableRequest(id=["test_table"])
        temp_ns_client.create_table(create_req, ipc_data)

        # Create scalar index on 'id' column
        create_index_req = CreateTableIndexRequest(
            id=["test_table"],
            column="id",
            index_type="BTREE",
            name="id_idx",
        )
        response = temp_ns_client.create_table_index(create_index_req)
        assert response is not None

        # List indices to verify
        list_req = ListTableIndicesRequest(id=["test_table"])
        list_response = temp_ns_client.list_table_indices(list_req)
        assert len(list_response.indexes) == 1
        assert list_response.indexes[0].index_name == "id_idx"
        assert list_response.indexes[0].columns == ["id"]

    def test_create_vector_index(self, temp_ns_client):
        """Test creating a vector index."""
        import numpy as np

        # Create table with 256 rows of 8-dimensional vectors (enough for IVF)
        num_rows = 256
        dim = 8
        vector_data = pa.Table.from_pydict(
            {
                "id": list(range(num_rows)),
                "vector": pa.FixedSizeListArray.from_arrays(
                    pa.array(np.random.rand(num_rows * dim).astype(np.float32)), dim
                ),
            }
        )
        ipc_data = table_to_ipc_bytes(vector_data)
        create_req = CreateTableRequest(id=["vector_table"])
        temp_ns_client.create_table(create_req, ipc_data)

        # Create vector index using IVF_FLAT
        create_index_req = CreateTableIndexRequest(
            id=["vector_table"],
            column="vector",
            index_type="IVF_FLAT",
            name="vector_idx",
            distance_type="l2",
        )
        response = temp_ns_client.create_table_index(create_index_req)
        assert response is not None

        # List indices to verify
        list_req = ListTableIndicesRequest(id=["vector_table"])
        list_response = temp_ns_client.list_table_indices(list_req)
        assert len(list_response.indexes) == 1
        assert list_response.indexes[0].index_name == "vector_idx"
        assert list_response.indexes[0].columns == ["vector"]


def test_import_lance_does_not_load_namespace_client():
    # The generated REST client is expensive to import and only needed when a
    # namespace is actually used, so `import lance` must not pull it in.
    code = (
        "import sys, lance; "
        "assert 'lance_namespace' not in sys.modules, sorted(sys.modules); "
        "assert 'lance.namespace' not in sys.modules; "
        "lance.LanceNamespace; lance.DescribeTableRequest; "
        "assert 'lance_namespace' in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


class _PicklableProvider(lance.namespace.DynamicContextProvider):
    def provide_context(self, info):
        return {}


def _open_managed_dataset(tmp_path):
    ns_client = lance.namespace.DirectoryNamespace(
        root=str(tmp_path),
        table_version_tracking_enabled="true",
        manifest_enabled="true",
        ops_metrics_enabled="true",
    )
    ns_client.create_namespace(CreateNamespaceRequest(id=["workspace"]))
    table_id = ["workspace", "test_table"]
    lance.write_dataset(
        pa.table({"a": [1, 2]}),
        namespace_client=ns_client,
        table_id=table_id,
        mode="create",
    )
    ds = lance.dataset(namespace_client=ns_client, table_id=table_id)
    return ns_client, table_id, ds


def test_pickled_dataset_keeps_namespace_managed_versioning(tmp_path):
    ns_client, table_id, ds = _open_managed_dataset(tmp_path)

    restored = pickle.loads(pickle.dumps(ds))

    assert restored._table_id == table_id
    assert restored._namespace_client_managed_versioning is True
    # The restored dataset must commit through the namespace, not straight to
    # storage.
    restored.insert(pa.table({"a": [3]}))
    assert _get_ops_metric(restored._namespace_client, "create_table_version") == 1
    latest = lance.dataset(namespace_client=ns_client, table_id=table_id)
    assert latest.version == 2
    assert latest.count_rows() == 3

    via_setstate = lance.LanceDataset.__new__(lance.LanceDataset)
    via_setstate.__setstate__(latest.__getstate__())
    assert via_setstate._table_id == table_id
    assert via_setstate._namespace_client_managed_versioning is True
    via_setstate.insert(pa.table({"a": [4]}))
    assert _get_ops_metric(via_setstate._namespace_client, "create_table_version") >= 1
    reopened = lance.dataset(namespace_client=ns_client, table_id=table_id)
    assert reopened.version == 3
    assert reopened.count_rows() == 4


def test_commit_keeps_namespace_connection(tmp_path):
    ns_client, table_id, ds = _open_managed_dataset(tmp_path)

    fragments = lance.fragment.write_fragments(pa.table({"a": [3]}), ds)
    committed = lance.LanceDataset.commit(
        ds, lance.LanceOperation.Append(fragments), read_version=ds.version
    )
    assert _get_ops_metric(ns_client, "create_table_version") == 2

    # The dataset returned by commit() must keep the source dataset's
    # namespace connection, so later writes, including from a pickled copy,
    # still go through the namespace.
    assert committed._table_id == table_id
    assert committed._namespace_client_managed_versioning is True
    restored = pickle.loads(pickle.dumps(committed))
    restored.insert(pa.table({"a": [4]}))
    assert _get_ops_metric(restored._namespace_client, "create_table_version") == 1
    latest = lance.dataset(namespace_client=ns_client, table_id=table_id)
    assert latest.version == 3
    assert latest.count_rows() == 4


def test_write_dataset_keeps_namespace_connection(tmp_path):
    ns_client, table_id, ds = _open_managed_dataset(tmp_path)

    written = lance.write_dataset(pa.table({"a": [3]}), ds, mode="append")
    assert _get_ops_metric(ns_client, "create_table_version") == 2

    # Like commit(), a write onto a dataset must keep its namespace connection,
    # so later writes, including from a pickled copy, go through the namespace.
    assert written._table_id == table_id
    assert written._namespace_client_managed_versioning is True
    restored = pickle.loads(pickle.dumps(written))
    restored.insert(pa.table({"a": [4]}))
    assert _get_ops_metric(restored._namespace_client, "create_table_version") == 1
    latest = lance.dataset(namespace_client=ns_client, table_id=table_id)
    assert latest.version == 3
    assert latest.count_rows() == 4


def test_pickled_namespace_branch_keeps_main_unchanged(tmp_path):
    ns_client, table_id, main = _open_managed_dataset(tmp_path)
    ns_client.create_table_branch(CreateTableBranchRequest(id=table_id, name="dev"))
    branch = main.checkout_version(("dev", None))

    restored = pickle.loads(pickle.dumps(branch))
    # The commit handler must stay rooted at the table, not at the branch uri.
    restored.insert(pa.table({"a": [3]}))

    main_versions = ns_client.list_table_versions(ListTableVersionsRequest(id=table_id))
    assert max(v.version for v in main_versions.versions) == 1
    latest_main = lance.dataset(namespace_client=ns_client, table_id=table_id)
    assert latest_main.to_table().column("a").to_pylist() == [1, 2]
    latest_branch = main.checkout_version(("dev", None))
    assert latest_branch.to_table().column("a").to_pylist() == [1, 2, 3]


def test_pickled_fragment_keeps_namespace(tmp_path):
    _, table_id, ds = _open_managed_dataset(tmp_path)

    fragment = pickle.loads(pickle.dumps(ds.get_fragments()[0]))

    assert fragment._ds._table_id == table_id
    assert fragment._ds._namespace_client_managed_versioning is True


def test_pickle_state_without_namespace_is_unchanged(tmp_path):
    ds = lance.write_dataset(pa.table({"a": [1, 2]}), str(tmp_path / "plain"))

    # Older readers unpack exactly seven fields.
    assert len(ds.__getstate__()) == 7

    restored = pickle.loads(pickle.dumps(ds))
    assert restored._namespace_client is None
    assert restored.count_rows() == 2


@pytest.mark.parametrize("with_provider", [False, True], ids=["plain", "provider"])
def test_directory_namespace_pickle_roundtrip(tmp_path, with_provider):
    kwargs = {"context_provider": _PicklableProvider()} if with_provider else {}
    ns_client = lance.namespace.DirectoryNamespace(root=str(tmp_path), **kwargs)
    ns_client.create_namespace(CreateNamespaceRequest(id=["workspace"]))

    restored = pickle.loads(pickle.dumps(ns_client))

    assert restored.namespace_id() == ns_client.namespace_id()
    response = restored.list_namespaces(ListNamespacesRequest(id=[]))
    assert "workspace" in response.namespaces


class _UnpicklableNamespace(CustomNamespace):
    def __init__(self, inner):
        super().__init__(inner)
        self.lock = Lock()


def test_pickling_dataset_with_unpicklable_namespace_fails(tmp_path):
    inner = lance.namespace.DirectoryNamespace(root=str(tmp_path))
    ns_client = _UnpicklableNamespace(inner)
    table_id = ["test_table"]
    lance.write_dataset(
        pa.table({"a": [1]}),
        namespace_client=ns_client,
        table_id=table_id,
        mode="create",
    )
    ds = lance.dataset(namespace_client=ns_client, table_id=table_id)

    with pytest.raises(TypeError, match="pickle"):
        pickle.dumps(ds)
