import os
import subprocess
from pathlib import Path
from zipfile import ZipFile

import pytest
import yaml


@pytest.mark.parametrize(
    ("failures", "attempts", "exit_code"), [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 3, 1)]
)
def test_maven_setup_retries_before_publishing(tmp_path, failures, attempts, exit_code):
    workflow = (
        Path(__file__).resolve().parents[1] / ".github/workflows/java-publish.yml"
    )
    steps = yaml.safe_load(workflow.read_text())["jobs"]["publish"]["steps"]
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


def test_r2_mirror_can_retry_from_maven_central(tmp_path):
    workflow = (
        Path(__file__).resolve().parents[1] / ".github/workflows/java-publish.yml"
    )
    jobs = yaml.safe_load(workflow.read_text())["jobs"]
    publish = jobs["publish"]
    mirror = jobs["mirror-r2"]
    manifest = next(step for step in publish["steps"] if step.get("id") == "bundle")
    deploy = next(
        step for step in publish["steps"] if " deploy " in step.get("run", "")
    )
    download, upload = mirror["steps"]
    assert publish["steps"].index(deploy) < publish["steps"].index(manifest)
    assert mirror["needs"] == "publish"
    assert mirror["if"] == manifest["if"] == " ".join(deploy["if"].split())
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


def test_maven_cache_contract_across_java_workflows():
    repo_root = Path(__file__).resolve().parents[1]
    java_workflow = yaml.safe_load(
        (repo_root / ".github/workflows/java.yml").read_text()
    )
    publish_workflow = yaml.safe_load(
        (repo_root / ".github/workflows/java-publish.yml").read_text()
    )

    for job_name, steps in [
        ("build-jni", java_workflow["jobs"]["build-jni"]["steps"]),
        ("build-and-test-java", java_workflow["jobs"]["build-and-test-java"]["steps"]),
        ("publish", publish_workflow["jobs"]["publish"]["steps"]),
    ]:
        setup_java = next(
            step
            for step in steps
            if step.get("uses", "").startswith("actions/setup-java@")
        )
        assert "cache" not in setup_java.get("with", {}), (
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
        for step in publish_workflow["jobs"]["publish"]["steps"]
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

    for step_name in ("Dry run", "Publish with Java 11"):
        step = next(
            s
            for s in publish_workflow["jobs"]["publish"]["steps"]
            if s.get("name") == step_name
        )
        run_script = step["run"]
        assert "--legacy-local-repository" not in run_script
        assert " -llr" not in run_script
        assert "-Daether.priority.SimpleLocalRepositoryManagerFactory=100" in run_script
        assert "-Daether.connector.http.retryHandler.count=6" in run_script
