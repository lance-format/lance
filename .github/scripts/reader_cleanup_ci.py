import json
import os
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET

project = os.environ["CLEANUP_PROJECT"]
baseline = os.environ["CLEANUP_BASELINE"]
is_paimon = project == "paimon"
module = Path("paimon-lance" if is_paimon else "java")
source = module / ("src/main/java/org/apache/paimon/format/lance/jni/LanceReader.java" if is_paimon else "src/main/java/org/lance/file/LanceFileReader.java")
test_class = "LanceReaderWriterTest" if is_paimon else "FileReaderWriterTest"
method = "testSchemaFailureClosesFileAndAllocator" if is_paimon else "testSchemaLoadFailureReleasesNativeReader"
full_class = ("org.apache.paimon.format.lance." if is_paimon else "org.lance.") + test_class
out = Path("cleanup-evidence")
out.mkdir(exist_ok=True)
base_cmd = ["mvn", "-B", "-pl", "paimon-lance"] if is_paimon else ["./mvnw", "-B", "-Dskip.build.jni=true"]
cwd = "." if is_paimon else "java"

def run(cmd, name):
    with (out / (name + ".log")).open("w") as log:
        proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
        return proc.wait()

def save_reports(name):
    reports = module / "target/surefire-reports"
    target = out / name
    if reports.exists():
        shutil.copytree(reports, target, dirs_exist_ok=True)
        # Keep the next run's reports independent.
        for xml in reports.glob("TEST-*.xml"):
            xml.unlink()

candidate = source.read_bytes()
try:
    source.write_bytes(subprocess.check_output(["git", "show", baseline + ":" + source.as_posix()]))
    rc = run(base_cmd + ["-Dtest=" + test_class + "#" + method, "test"], "red")
    save_reports("red-reports")
    report = out / "red-reports" / ("TEST-" + full_class + ".xml")
    suite = ET.parse(report).getroot()
    cases = [c for c in suite.findall("testcase") if c.get("name", "").split("(", 1)[0] == method]
    if rc == 0 or len(cases) != 1 or cases[0].find("failure") is None or suite.get("errors") != "0":
        raise RuntimeError("Baseline must fail the regression assertion, without infrastructure/test errors")
    print("RED CONFIRMED: " + method, flush=True)
finally:
    source.write_bytes(candidate)

rc = run(base_cmd + (["package"] if is_paimon else ["-Dtest=" + test_class, "package"]), "green")
save_reports("green-reports")
if rc:
    raise SystemExit(rc)
report = out / "green-reports" / ("TEST-" + full_class + ".xml")
suite = ET.parse(report).getroot()
assert suite.get("failures") == "0" and suite.get("errors") == "0"
assert any(c.get("name", "").split("(", 1)[0] == method and c.find("skipped") is None for c in suite.findall("testcase"))
result = {"project": project, "baseline": baseline, "candidate": subprocess.check_output(["git", "rev-parse", "HEAD"],text=True).strip(), "red": "assertion-failed-as-expected", "green_class_tests": int(suite.get("tests"))}
(out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result), flush=True)
