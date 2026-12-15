# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""The table maintenance skill in skills/, driven the way an agent drives it:
through its scripts, on a table that needs every operation."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import lance
import pyarrow as pa
import pytest

SCRIPTS = Path(__file__).resolve().parents[3] / "skills/lance-table-maintenance/scripts"

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the default backend runs on Linux and macOS"
)


def run(env, script, *args):
    """Runs a script of the skill. Returns (exit code, the JSON object it printed)."""
    command = [sys.executable, str(SCRIPTS / script), *args]
    done = subprocess.run(command, capture_output=True, text=True, env=env)
    return done.returncode, json.loads(done.stdout)


def job(tmp_path, table, operation, options):
    path = tmp_path / f"{operation}.json"
    path.write_text(
        json.dumps({"table": table, "operation": operation, "options": options})
    )
    return str(path)


def wait(env, job_id):
    for _ in range(300):
        _, status = run(env, "maintain.py", "status", job_id)
        if status["state"] in ("succeeded", "failed", "canceled"):
            return status
        time.sleep(0.2)
    raise TimeoutError(job_id)


@pytest.fixture
def env(tmp_path):
    # Settings of this machine, such as a fragment budget, change what a job does.
    env = {
        k: v for k, v in os.environ.items() if not k.startswith("LANCE_MAINTENANCE_")
    }
    return {**env, "LANCE_MAINTENANCE_HOME": str(tmp_path / "state")}


@pytest.fixture
def table(tmp_path):
    """40 small fragments, 8 of them not covered by the index, deleted rows, a tag."""
    uri = str(tmp_path / "t.lance")

    def rows(start, n):
        return pa.table({"id": pa.array(range(start, start + n), pa.int64())})

    ds = lance.write_dataset(rows(0, 3200), uri, max_rows_per_file=100)
    ds.tags.create("keep", ds.version)
    ds.create_scalar_index("id", "BTREE")
    lance.write_dataset(rows(3200, 800), uri, mode="append", max_rows_per_file=100)
    lance.dataset(uri).delete("id % 7 = 0")
    return uri


def test_doctor_report_matches_the_table(env, table, tmp_path):
    ds = lance.dataset(table)
    files = sorted(Path(table).rglob("*"))
    code, report = run(env, "doctor.py", table)
    assert code == 0 and report["errors"] == {}
    assert report["num_rows"] == ds.count_rows()
    assert report["num_fragments"] == len(ds.get_fragments()) == 40
    assert report["num_deleted_rows"] == ds.stats.dataset_stats()["num_deleted_rows"]
    assert report["compaction_tasks"] > 0
    assert report["tags"] == {"keep": 1}
    (index,) = report["indices"]
    assert index["num_unindexed_rows"] == ds.count_rows("id >= 3200")
    assert sorted(Path(table).rglob("*")) == files, "the health check is read-only"

    uri = Path(table).as_uri()
    code, uri_report = run(env, "doctor.py", uri)
    assert code == 0 and uri_report["table"] == uri
    assert uri_report["num_rows"] == report["num_rows"]

    code, out = run(env, "doctor.py", str(tmp_path / "nope.lance"))
    assert code != 0 and out["error"]["code"] == "table_not_found"


def test_doctor_rejects_a_table_uri_with_credentials(env):
    uri = "s3://ACCESSKEY:DO-NOT-ECHO-THIS@bucket/t.lance"
    done = subprocess.run(
        [sys.executable, str(SCRIPTS / "doctor.py"), uri],
        capture_output=True,
        text=True,
        env=env,
    )
    assert done.returncode != 0
    out = json.loads(done.stdout)
    assert out["error"]["code"] == "invalid_input"
    assert "table must not contain credentials" in out["error"]["message"]
    assert "DO-NOT-ECHO-THIS" not in done.stdout + done.stderr


def test_jobs_in_the_recommended_order_leave_the_table_healthy(env, table, tmp_path):
    ids = sorted(lance.dataset(table).to_table()["id"].to_pylist())

    _, preview = run(env, "maintain.py", "preview", job(tmp_path, table, "compact", {}))
    assert preview["tasks"] > 0 and preview["fragments_rewritten"] == 40
    assert preview["deleted_rows_dropped"] == 4000 - len(ids)
    blocked = job(tmp_path, table, "cleanup", {"retain_versions": 1})
    code, out = run(env, "maintain.py", "preview", blocked)
    assert code != 0 and out["error"]["code"] == "invalid_input", "a tag is in the way"

    jobs = [
        ("optimize_indices", {}),
        ("compact", {}),
        ("cleanup", {"retain_versions": 1, "error_if_tagged_old_versions": False}),
    ]
    for operation, options in jobs:
        _, submitted = run(
            env, "maintain.py", "submit", job(tmp_path, table, operation, options)
        )
        assert wait(env, submitted["job_id"])["state"] == "succeeded", operation

    _, report = run(env, "doctor.py", table)
    assert report["num_fragments"] == 1 and report["num_deleted_rows"] == 0
    assert (
        report["compaction_tasks"] == 0
        and report["indices"][0]["num_unindexed_rows"] == 0
    )
    ds = lance.dataset(table)
    assert [v["version"] for v in ds.versions()] == [1, ds.version]
    assert sorted(ds.to_table()["id"].to_pylist()) == ids


@pytest.mark.parametrize("has_report", [True, False], ids=["current", "older-pylance"])
def test_budget_preview_planning_calls(tmp_path, monkeypatch, has_report):
    from unittest.mock import Mock

    import lance.optimize

    monkeypatch.syspath_prepend(str(SCRIPTS))
    from backends.local import plan

    ds = lance.write_dataset(
        pa.table({"id": range(8)}), tmp_path / "ds", max_rows_per_file=2
    )
    ds.update_config({"lance.compaction.max_source_fragments": "3"})
    native = lance.optimize.Compaction
    methods = ["plan", "plan_with_budget"] if has_report else ["plan"]
    planner = Mock(spec_set=methods, wraps=native)
    monkeypatch.setattr(lance.optimize, "Compaction", planner)
    result = plan(ds, {"target_rows_per_fragment": 4}, max_source_fragments=1)
    assert (result["tasks"], result["tasks_without_budget"]) == (0, 2)
    if has_report:
        planner.plan_with_budget.assert_called_once_with(
            ds, {"target_rows_per_fragment": 4, "max_source_fragments": 1}
        )
        planner.plan.assert_not_called()
    else:
        assert planner.plan.call_count == 2


def test_compaction_preview_counts_overlay_data_files(
    env, table, tmp_path, monkeypatch
):
    monkeypatch.setenv("LANCE_ENABLE_UNSTABLE_DATA_OVERLAY_FILES", "1")
    env["LANCE_ENABLE_UNSTABLE_DATA_OVERLAY_FILES"] = "1"

    ds = lance.dataset(table)
    fragment = ds.get_fragment(0)
    addresses = fragment.to_table(with_row_address=True)["_rowaddr"].to_pylist()
    with fragment.write_overlay(["id"]) as writer:
        writer.write_batch(
            pa.table(
                {
                    "_rowaddr": pa.array([addresses[0]], pa.uint64()),
                    "id": pa.array([9999], pa.int64()),
                }
            )
        )
        group = writer.finish()
    ds = lance.LanceDataset.commit(
        ds, lance.LanceOperation.DataOverlay([group]), read_version=ds.version
    )

    (overlay,) = ds.get_fragment(0).metadata.overlays
    base_bytes = sum(
        data_file.file_size_bytes
        for fragment in ds.get_fragments()
        for data_file in fragment.metadata.files
    )
    _, preview = run(env, "maintain.py", "preview", job(tmp_path, table, "compact", {}))
    assert preview["fragments_rewritten"] == len(ds.get_fragments())
    assert preview["bytes_rewritten"] == base_bytes + overlay.data_file.file_size_bytes


def test_rewrite_reports_unknown_size_when_a_file_size_is_unknown():
    sys.path.insert(0, str(SCRIPTS))
    try:
        from backends.local import rewrite
    finally:
        sys.path.pop(0)

    class _File:
        def __init__(self, size):
            self.file_size_bytes = size

    class _Overlay:
        def __init__(self, size):
            self.data_file = _File(size)

    class _Fragment:
        physical_rows = 1
        deletion_file = None

        def __init__(self, files, overlays):
            self.files = files
            self.overlays = overlays

    class _Task:
        def __init__(self, fragment):
            self.fragments = [fragment]

    class _Plan:
        def __init__(self, fragment):
            self.tasks = [_Task(fragment)]

    known = rewrite(_Plan(_Fragment([_File(10)], [_Overlay(5)])))
    assert known["bytes_rewritten"] == 15
    unknown = rewrite(_Plan(_Fragment([_File(10)], [_Overlay(None)])))
    assert unknown["bytes_rewritten"] is None


@pytest.mark.parametrize(
    "bad",
    [
        {"operation": "compact", "options": {"retain_version": 1}},
        {"operation": "cleanup", "options": {}},
        {
            "table": "s3://key:secret@bucket/t.lance",
            "operation": "compact",
            "options": {},
        },
        {"operation": "compact", "options": {"materialize_deletions_threshold": -1}},
        {"operation": "cleanup", "options": {"older_than_seconds": 9e12}},
    ],
    ids=[
        "misspelled option",
        "cleanup without retention",
        "credentials in the table URI",
        "number out of range",
        "retention that overflows in Lance",
    ],
)
def test_maintain_rejects_a_job_it_cannot_run_safely(env, table, tmp_path, bad):
    path = tmp_path / "job.json"
    path.write_text(json.dumps({"table": table, **bad}))
    code, out = run(env, "maintain.py", "submit", str(path))
    assert code != 0 and out["error"]["code"] == "invalid_input"
    assert not (tmp_path / "state").exists(), "no job was started"


def test_local_backend_passes_the_conformance_check(env):
    done = subprocess.run(
        [sys.executable, str(SCRIPTS / "conformance.py")],
        capture_output=True,
        text=True,
        env=env,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "FAIL" not in done.stdout
