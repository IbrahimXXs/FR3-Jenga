#!/usr/bin/env python3
"""Run the numerical suites and publish compact, versioned review evidence.

Full traces stay in an ignored results directory. Reports, command transcripts,
exit codes, and source/environment provenance are copied to docs/evidence.
Nothing is staged, committed, or pushed by this script.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time
import uuid


ROOT = Path(__file__).resolve().parents[1]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path.resolve())


def git_text(directory: Path, *arguments: str) -> str | None:
    try:
        command = subprocess.run(["git", "-C", str(directory), *arguments],
                                 capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return command.stdout.rstrip("\n") if command.returncode == 0 else None


def git_provenance(directory: Path) -> dict:
    status = git_text(directory, "status", "--porcelain=v1", "--untracked-files=all")
    return {
        "head_base_commit": git_text(directory, "rev-parse", "HEAD"),
        "working_tree_dirty": None if status is None else bool(status),
        "status_porcelain_v1": [] if not status else status.splitlines(),
        "note": "HEAD identifies the base commit. Source hashes identify the tested working tree; uncommitted changes are not attributed to a clean commit.",
    }


def source_manifest() -> dict[str, str]:
    paths = set()
    for directory, pattern in (("src", "*.py"), ("tests", "*.py"),
                               ("scripts", "*.py"), ("scripts", "*.sh"),
                               ("configs", "*.json")):
        paths.update((ROOT / directory).rglob(pattern))
    paths.update(ROOT / name for name in ("pyproject.toml", "environment.yml",
                                         "requirements-lock.txt", "vendor-revisions.json"))
    return {relative(path): sha256(path) for path in sorted(paths) if path.is_file()}


def environment() -> dict:
    versions = {}
    for package in ("mujoco", "numpy", "pytest", "matplotlib"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    import fr_jenga
    package_source = Path(fr_jenga.__file__).resolve()
    return {"python": platform.python_version(), "python_executable": sys.executable,
            "python_implementation": platform.python_implementation(),
            "platform": platform.platform(), "machine": platform.machine(),
            "packages": versions, "fr_jenga_import_path": str(package_source),
            "uses_this_checkout": package_source == ROOT / "src/fr_jenga/__init__.py"}


def menagerie_provenance() -> dict:
    path = ROOT / "vendor/mujoco_menagerie"
    expected = json.loads((ROOT / "vendor-revisions.json").read_text())["mujoco_menagerie"]
    actual = git_provenance(path)
    actual["expected"] = expected
    actual["matches_pinned_commit"] = actual["head_base_commit"] == expected["commit"]
    # Hash the actual FR3 model/assets too: a dirty vendor tree must never
    # quietly inherit the identity of its last commit.
    actual["fr3_file_sha256"] = {relative(file): sha256(file)
                                 for file in sorted((path / "franka_fr3").rglob("*"))
                                 if file.is_file()}
    return actual


def run_command(name: str, arguments: list[str], transcript: Path) -> dict:
    print(f"\nRunning {name}: {' '.join(arguments)}", flush=True)
    record = {"name": name, "command": arguments, "cwd": str(ROOT), "started_at_utc": utc_now(),
              "source_sha256_before": source_manifest(), "git_before": git_provenance(ROOT)}
    started = time.monotonic()
    with transcript.open("w") as output:
        try:
            process = subprocess.Popen(arguments, cwd=ROOT, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, bufsize=1)
            assert process.stdout is not None
            for line in process.stdout:
                output.write(line)
                output.flush()
                print(line, end="", flush=True)
            record["exit_code"] = process.wait()
        except OSError as error:
            record["exit_code"] = None
            record["execution_error"] = str(error)
            output.write(str(error) + "\n")
    record.update(finished_at_utc=utc_now(), wall_time_s=time.monotonic() - started,
                  transcript=transcript.name, transcript_sha256=sha256(transcript))
    after = source_manifest()
    record["source_sha256_after"] = after
    record["source_unchanged_during_command"] = after == record["source_sha256_before"]
    record["passed"] = record["exit_code"] == 0 and record["source_unchanged_during_command"]
    if name == "pytest":
        passed = re.search(r"\b(\d+) passed\b", transcript.read_text())
        record["tests_passed"] = int(passed.group(1)) if passed else None
    return record


def write_json(path: Path, record: dict) -> None:
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def publish(raw: Path, output: Path) -> int:
    if raw.exists() and any(raw.iterdir()):
        raise ValueError(f"Raw output must be empty to preserve previous runs: {raw}")
    raw.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    initial_sources = source_manifest()
    manifest = {"schema_version": 1, "started_at_utc": utc_now(),
                "scope": "Numerical simulator regressions, not calibration or validation against real blocks.",
                "git_before": git_provenance(ROOT), "environment": environment(),
                "menagerie": menagerie_provenance(), "source_sha256_before": initial_sources,
                "raw_output_directory": relative(raw),
                "raw_artifacts_note": "Per-action traces, images and scene/source snapshots are local generated output. Compact reports and transcripts are published here for review.",
                "commands": []}
    write_json(output / "manifest.json", {**manifest, "complete": False, "passed": False})
    (output / "summary.md").write_text(
        "# Published validation evidence\n\nResult: **INCOMPLETE**.\n\n"
        f"Run started: `{manifest['started_at_utc']}`.\n\n"
        "[manifest.json](manifest.json) records completed commands. Reports from an earlier run are not current evidence until this run finishes.\n")
    commands = [
        ("pytest", [sys.executable, "-m", "pytest", "-q"], None),
        ("contact", [sys.executable, "scripts/validate.py", "--include-fr3", "--output", relative(raw / "contact")], raw / "contact"),
        ("world", [sys.executable, "scripts/validate_world.py", "--output", relative(raw / "world")], raw / "world"),
    ]
    for name, arguments, report_directory in commands:
        record = run_command(name, arguments, output / f"{name}-stdout.txt")
        if report_directory is not None:
            record["reports"] = {}
            for extension in ("json", "md"):
                source = report_directory / f"report.{extension}"
                destination = output / f"{name}-report.{extension}"
                if source.is_file():
                    shutil.copyfile(source, destination)
                    record["reports"][extension] = {"path": destination.name, "sha256": sha256(destination)}
                elif destination.exists():
                    destination.unlink()  # Do not leave a previous run's report beside a failed command.
            json_report = report_directory / "report.json"
            if json_report.is_file():
                try:
                    report = json.loads(json_report.read_text())
                    checks = report["checks"]
                    record.update(report_passed=bool(report["passed"]), checks_passed=sum(bool(value) for value in checks.values()),
                                  checks_total=len(checks), failed_checks=[key for key, value in checks.items() if not value])
                    record["passed"] = record["passed"] and bool(report["passed"])
                except (ValueError, KeyError, TypeError, AttributeError) as error:
                    record.update(passed=False, report_error=str(error))
            else:
                record.update(passed=False, report_error="Command did not produce report.json")
        manifest["commands"].append(record)
        # A partial manifest remains reviewable if a later long command is interrupted.
        write_json(output / "manifest.json", {**manifest, "complete": False, "passed": False})
    final_sources = source_manifest()
    manifest.update(finished_at_utc=utc_now(), complete=True, git_after=git_provenance(ROOT),
                    source_sha256_after=final_sources, source_unchanged_during_validation=initial_sources == final_sources)
    manifest["passed"] = (all(command["passed"] for command in manifest["commands"])
                          and manifest["source_unchanged_during_validation"]
                          and manifest["environment"]["uses_this_checkout"]
                          and manifest["menagerie"]["matches_pinned_commit"])
    write_json(output / "manifest.json", manifest)
    lines = ["# Published validation evidence", "",
             f"Overall result: **{'PASS' if manifest['passed'] else 'FAIL'}**.", "",
             f"Run completed: `{manifest['finished_at_utc']}`.",
             f"Git HEAD/base commit: `{manifest['git_before']['head_base_commit']}`.",
             f"Working tree dirty at start: `{manifest['git_before']['working_tree_dirty']}`.", "",
             "The source hashes in [manifest.json](manifest.json) identify the tested working tree. These results are not attributed to a clean commit when changes were uncommitted.", "",
             "| Command | Exit code | Result | Evidence |", "| --- | ---: | --- | --- |"]
    for command in manifest["commands"]:
        if command["name"] == "pytest":
            detail = f"{command.get('tests_passed')} tests passed" if command.get("tests_passed") is not None else "See transcript"
        else:
            detail = f"{command.get('checks_passed', 0)}/{command.get('checks_total', 0)} checks"
        detail += " (PASS)" if command["passed"] else " (FAIL)"
        evidence = f"[transcript]({command['transcript']})"
        if "md" in command.get("reports", {}):
            evidence += f", [report]({command['reports']['md']['path']})"
        lines.append(f"| {command['name']} | {command['exit_code']} | {detail} | {evidence} |")
    lines.extend(["", f"Relevant source files unchanged during the complete run: `{manifest['source_unchanged_during_validation']}`.",
                  "", "Package versions, platform, dependency-file hashes, Menagerie revision and asset hashes, exact commands, all exit codes, and each command's before/after source hashes are recorded in the manifest.",
                  "", "The contact and world JSON reports preserve individual checks and measured values. Full trajectories are generated locally at `" + relative(raw) + "`; regenerate them with `python scripts/publish_validation.py`.",
                  "", manifest["scope"], ""])
    (output / "summary.md").write_text("\n".join(lines))
    print(f"\nPublished evidence: {output / 'summary.md'}", flush=True)
    return 0 if manifest["passed"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/evidence/validation",
                        help="Compact evidence directory; its named reports are refreshed on each run.")
    parser.add_argument("--raw-output", type=Path,
                        help="Empty directory for raw action artifacts; defaults to a fresh results directory.")
    args = parser.parse_args()
    run_name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    raw = args.raw_output or ROOT / "results/validation-evidence" / run_name
    return publish(raw.resolve(), args.output.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
