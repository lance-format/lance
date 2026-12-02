import os
import subprocess
from pathlib import Path
from zipfile import ZipFile

import pytest
import yaml


@pytest.fixture(scope="module")
def java_publish_workflow():
    workflow = (
        Path(__file__).resolve().parents[1] / ".github/workflows/java-publish.yml"
    )
    return yaml.safe_load(workflow.read_text())


@pytest.mark.parametrize(
    ("failures", "attempts", "exit_code"), [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 3, 1)]
)
def test_maven_setup_retries_before_publishing(
    tmp_path, java_publish_workflow, failures, attempts, exit_code
):
    steps = java_publish_workflow["jobs"]["publish"]["steps"]
    setup = next(step for step in steps if step.get("name") == "Set up Maven")

    wrapper = tmp_path / "mvnw"
    wrapper.write_text(
        f"""#!/bin/sh
echo "$*" >> calls
test "$(wc -l < calls)" -gt {failures}
"""
    )
    wrapper.chmod(0o755)

    # Skip the delay between attempts in this test.
    result = subprocess.run(
        ["bash", "-e", "-c", "sleep() { :; }\n" + setup["run"]], cwd=tmp_path
    )
    assert result.returncode == exit_code
    assert (tmp_path / "calls").read_text().splitlines() == ["--version"] * attempts


@pytest.fixture
def route_release(tmp_path, java_publish_workflow):
    route = next(
        step
        for step in java_publish_workflow["jobs"]["publish"]["steps"]
        if step.get("id") == "route"
    )

    def run(ref, version=None, *, event="release", mode="", prerelease=False):
        if version is not None:
            java = tmp_path / "java"
            java.mkdir()
            (java / "pom.xml").write_text(
                '<project xmlns="http://maven.apache.org/POM/4.0.0">'
                f"<version>{version}</version></project>"
            )
        output = tmp_path / "output"
        result = subprocess.run(
            ["bash", "-eo", "pipefail", "-c", route["run"]],
            cwd=tmp_path,
            env={
                **os.environ,
                "CHECKOUT_REF": ref,
                "GITHUB_OUTPUT": str(output),
                "EVENT_NAME": event,
                "RELEASE_MODE": mode,
                "RELEASE_PRERELEASE": str(prerelease).lower(),
            },
            capture_output=True,
            text=True,
        )
        return result, output

    return run


@pytest.mark.parametrize(
    ("version", "prerelease", "destination"),
    [
        pytest.param("16.0.0-beta.5", False, "r2", id="beta"),
        pytest.param("15.0.0-rc.1", False, "r2", id="rc"),
        pytest.param("15.0.0", False, "central", id="stable"),
        pytest.param("15.0.0", True, "r2", id="prerelease-flag"),
    ],
)
def test_published_java_release_destination(
    route_release, version, prerelease, destination
):
    result, output = route_release(
        f"refs/tags/v{version}", version, prerelease=prerelease
    )
    assert result.returncode == 0, result.stderr
    assert output.read_text() == f"destination={destination}\n"


@pytest.mark.parametrize(
    ("ref", "version", "destination"),
    [
        pytest.param("v16.0.0-beta.5", "16.0.0-beta.5", "r2", id="beta-tag"),
        pytest.param("refs/heads/main", "16.0.0-beta.5", "r2", id="beta-branch"),
        pytest.param("0134628aa9d3", "15.0.0", "central", id="stable-sha"),
    ],
)
def test_manual_java_release_destination(route_release, ref, version, destination):
    result, output = route_release(
        ref, version, event="workflow_dispatch", mode="release"
    )
    assert result.returncode == 0, result.stderr
    assert output.read_text() == f"destination={destination}\n"


@pytest.mark.parametrize(
    ("event", "mode"),
    [
        pytest.param("pull_request", "", id="pr"),
        pytest.param("workflow_dispatch", "dry_run", id="manual"),
    ],
)
def test_java_dry_run_destination(route_release, event, mode):
    result, output = route_release("refs/heads/main", event=event, mode=mode)
    assert result.returncode == 0, result.stderr
    assert output.read_text() == "destination=dry-run\n"


@pytest.mark.parametrize(
    ("ref", "version", "error"),
    [
        pytest.param(
            "v16.0.0-beta.5", "16.0.0", "does not match Java version", id="beta-tag"
        ),
        pytest.param(
            "refs/tags/v15.0.0",
            "15.0.0-rc.1",
            "does not match Java version",
            id="stable-tag",
        ),
        pytest.param(
            "refs/heads/main",
            "16.0.0-SNAPSHOT",
            "Unsupported Java release version",
            id="snapshot",
        ),
    ],
)
def test_java_release_rejects_invalid_tag_or_version(
    route_release, ref, version, error
):
    result, output = route_release(
        ref, version, event="workflow_dispatch", mode="release"
    )
    assert result.returncode != 0
    assert error in result.stderr
    assert not output.exists()


def test_java_release_destinations_gate_publish_steps(java_publish_workflow):
    jobs = java_publish_workflow["jobs"]
    publish = jobs["publish"]
    mirror = jobs["mirror-r2"]
    assert (
        java_publish_workflow["env"]["CHECKOUT_REF"]
        == "${{ inputs.ref || github.ref }}"
    )
    for job in (jobs["build-linux"], jobs["build-macos"], publish):
        checkout = next(
            step for step in job["steps"] if step.get("name") == "Checkout repository"
        )
        assert checkout["with"]["ref"] == "${{ env.CHECKOUT_REF }}"

    steps = {step.get("name"): step for step in publish["steps"]}
    central = "steps.route.outputs.destination == 'central'"
    r2 = "steps.route.outputs.destination == 'r2'"
    assert steps["Set up Java 11 for Maven Central"]["if"] == central
    assert "server-id" not in steps["Set up Java 11"]["with"]
    assert steps["Publish to Maven Central"]["if"] == central
    assert steps["Record signed bundle checksums for the R2 mirror"]["if"] == central
    assert steps["Stage signed Java prerelease"]["if"] == r2
    assert steps["Save signed prerelease for R2 upload"]["if"] == r2
    assert steps["Dry run"]["if"] == "steps.route.outputs.destination == 'dry-run'"
    assert steps["Select Java release destination"]["env"]["RELEASE_PRERELEASE"] == (
        "${{ github.event.release.prerelease }}"
    )

    assert publish["outputs"]["destination"] == "${{ steps.route.outputs.destination }}"
    central = "needs.publish.outputs.destination == 'central'"
    r2 = "needs.publish.outputs.destination == 'r2'"
    assert mirror["if"] == f"{central} || {r2}"
    prerelease, download, _ = mirror["steps"]
    assert prerelease["if"] == r2
    assert prerelease["with"] == {
        key: steps["Save signed prerelease for R2 upload"]["with"][key]
        for key in ("name", "path")
    }
    assert download["if"] == central


def test_r2_mirror_can_retry_from_maven_central(tmp_path, java_publish_workflow):
    jobs = java_publish_workflow["jobs"]
    publish = jobs["publish"]
    mirror = jobs["mirror-r2"]
    manifest = next(step for step in publish["steps"] if step.get("id") == "bundle")
    deploy = next(
        step
        for step in publish["steps"]
        if step.get("name") == "Publish to Maven Central"
    )
    _, download, upload = mirror["steps"]
    assert publish["steps"].index(deploy) < publish["steps"].index(manifest)
    assert mirror["needs"] == "publish"
    assert (
        publish["outputs"]["bundle-checksums"]
        == "${{ steps.bundle.outputs.checksums }}"
    )
    assert (
        download["env"]["BUNDLE_CHECKSUMS"]
        == "${{ needs.publish.outputs.bundle-checksums }}"
    )
    assert "mirror-r2" in jobs["report-failure"]["needs"]

    # Model Central's repository and the signed bundle Maven accepted.
    central = tmp_path / "central"
    package = Path("org/lance/lance-core/15.0.0")
    (central / package).mkdir(parents=True)
    bundle = tmp_path / "java/target/central-publishing/central-bundle.zip"
    bundle.parent.mkdir(parents=True)
    with ZipFile(bundle, "w") as archive:
        archive.writestr(f"{package}/", "")
        for suffix in (".jar", ".jar.asc", ".jar.sha256", "-sources.jar", ".pom"):
            name = package / f"lance-core-15.0.0{suffix}"
            (central / name).write_bytes(suffix.encode())
            archive.write(central / name, name)

    output = tmp_path / "output"
    env = {**os.environ, "GITHUB_OUTPUT": str(output), "RUNNER_TEMP": str(tmp_path)}
    subprocess.run(
        ["bash", "-eo", "pipefail", "-c", manifest["run"]],
        cwd=tmp_path,
        env=env,
        check=True,
    )
    header, *checksums, end = output.read_text().splitlines()
    assert header == f"checksums<<{end}"

    # A mirror retry starts on a fresh runner with only the previous job's output.
    runner = tmp_path / "retry"
    runner.mkdir()
    env.update(
        RUNNER_TEMP=str(runner),
        MAVEN_CENTRAL=central.as_uri(),
        BUNDLE_CHECKSUMS="\n".join(checksums),
    )
    subprocess.run(
        ["bash", "-e", "-c", download["run"]], cwd=runner, env=env, check=True
    )
    for source in (central / package).iterdir():
        assert (
            runner / "maven" / package / source.name
        ).read_bytes() == source.read_bytes()
    assert 'aws s3 cp "$RUNNER_TEMP/maven/"' in upload["run"]

    # A successful HTTP response can still contain bytes other than the signed file.
    (central / package / "lance-core-15.0.0.jar").write_bytes(b"wrong content")
    result = subprocess.run(["bash", "-e", "-c", download["run"]], cwd=runner, env=env)
    assert result.returncode != 0


def test_maven_cache_contract_across_java_workflows(java_publish_workflow):
    repo_root = Path(__file__).resolve().parents[1]
    java_workflow = yaml.safe_load(
        (repo_root / ".github/workflows/java.yml").read_text()
    )

    for job_name, steps in [
        ("build-jni", java_workflow["jobs"]["build-jni"]["steps"]),
        ("build-and-test-java", java_workflow["jobs"]["build-and-test-java"]["steps"]),
        ("publish", java_publish_workflow["jobs"]["publish"]["steps"]),
    ]:
        setup_java = [
            step
            for step in steps
            if step.get("uses", "").startswith("actions/setup-java@")
        ]
        assert setup_java
        for step in setup_java:
            assert "cache" not in step.get("with", {}), (
                f"{job_name} should not use setup-java's built-in cache"
            )

    jni_cache = next(
        step
        for step in java_workflow["jobs"]["build-jni"]["steps"]
        if step.get("name") == "Cache JNI Maven dependencies"
    )
    test_cache = next(
        step
        for step in java_workflow["jobs"]["build-and-test-java"]["steps"]
        if step.get("name") == "Cache Java test dependencies"
    )
    publish_cache = next(
        step
        for step in java_publish_workflow["jobs"]["publish"]["steps"]
        if step.get("name") == "Restore Maven dependencies"
    )

    jni_prefix = jni_cache["env"]["MAVEN_CACHE_PREFIX"]
    publish_prefix = publish_cache["env"]["MAVEN_CACHE_PREFIX"]
    assert jni_cache["with"]["restore-keys"] == "${{ env.MAVEN_CACHE_PREFIX }}"
    assert jni_prefix != publish_prefix
    assert publish_cache["uses"].startswith("actions/cache/restore@")
    assert publish_cache["with"]["key"] == test_cache["with"]["key"]
    assert publish_cache["with"]["restore-keys"] == "${{ env.MAVEN_CACHE_PREFIX }}"
    assert (
        test_cache["env"]["MAVEN_CACHE_PREFIX"]
        == "maven-java-tests-${{ runner.os }}-${{ runner.arch }}-${{ matrix.java-version == '25' && 'without-spotless' || 'with-spotless' }}-"
    )
    assert (
        publish_prefix
        == "maven-java-tests-${{ runner.os }}-${{ runner.arch }}-with-spotless-"
    )

    for step_name in (
        "Dry run",
        "Publish to Maven Central",
        "Stage signed Java prerelease",
    ):
        step = next(
            s
            for s in java_publish_workflow["jobs"]["publish"]["steps"]
            if s.get("name") == step_name
        )
        run_script = step["run"]
        assert "--legacy-local-repository" not in run_script
        assert " -llr" not in run_script
        assert "-Daether.priority.SimpleLocalRepositoryManagerFactory=100" in run_script
        assert "-Daether.connector.http.retryHandler.count=6" in run_script
