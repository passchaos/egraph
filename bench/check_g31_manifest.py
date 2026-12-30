#!/usr/bin/env python3
"""Exercise the optional G31 provenance guard without invoking a real compiler."""
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix="egraph-g31-manifest-"))
OUT.mkdir(parents=True, exist_ok=True)
KEYS = (
    "src/schedule_milp.zig", "src/tests_g31.zig", "src/root.zig",
    "bench/g31_oracle.zig", "bench/g31_extremum.zig", "bench/run_g31.sh",
    "docs/g31-scheduling-milp.md",
)
BASE = json.loads((ROOT / "bench/g31_manifest.json").read_text())
assert set(BASE["source_sha256"]) == set(KEYS)
CASES = []


def add(name, mutate, expected, remove=None):
    manifest = copy.deepcopy(BASE)
    mutate(manifest)
    CASES.append((name, manifest, expected, remove))


def replace_key(manifest, name):
    value = manifest["source_sha256"].pop("bench/g31_extremum.zig")
    manifest["source_sha256"][name] = value


add("missing-field", lambda m: m.pop("source_sha256"), "required and must be an object")
add("empty-map", lambda m: m.update(source_sha256={}), "exactly seven defined")
add("null-map", lambda m: m.update(source_sha256=None), "required and must be an object")
add("list-map", lambda m: m.update(source_sha256=[]), "required and must be an object")
for index, key in enumerate(KEYS):
    add("missing-key-" + str(index), lambda m, k=key: m["source_sha256"].pop(k), "exactly seven defined")
add("extra-key", lambda m: m["source_sha256"].update({"src/extra.zig": "a" * 64}), "exactly seven defined")
add("path-traversal", lambda m: replace_key(m, "../bench/g31_extremum.zig"), "invalid frozen source path")
add("absolute-path", lambda m: replace_key(m, "/tmp/g31_extremum.zig"), "invalid frozen source path")
add("alias-key", lambda m: replace_key(m, "./bench/g31_extremum.zig"), "exactly seven defined")
for name, value in (
    ("hash-short", "a" * 63), ("hash-nonhex", "g" * 64),
    ("hash-uppercase", BASE["source_sha256"]["bench/g31_extremum.zig"].upper()),
    ("hash-type", 0),
):
    add(name, lambda m, v=value: m["source_sha256"].update({"bench/g31_extremum.zig": v}), "invalid frozen source SHA-256")
add("hash-mismatch", lambda m: m["source_sha256"].update({"bench/g31_extremum.zig": "0" * 64}), "frozen consumer source mismatch")
add("missing-file", lambda m: None, "source unavailable", "bench/g31_extremum.zig")
add("rejected-pin", lambda m: m.update(solver_commit="6fa047f7bb2f32d6e5ee071d77255ca11f1a1b48", solver_version="0.1.0"), "invalid/rejected solver pin/version")


def run(name, manifest, remove=None):
    directory = OUT / name
    directory.mkdir(parents=True, exist_ok=True)
    for key in KEYS:
        destination = directory / key
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / key, destination)
    (directory / "bench/g31_manifest.json").write_text(json.dumps(manifest))
    if remove:
        (directory / remove).unlink()
    sentinel = directory / "compiler-called"
    sentinel.unlink(missing_ok=True)
    fake = directory / "compiler-sentinel.sh"
    fake.write_text('#!/bin/sh\nprintf called >> "$G31_SENTINEL"\nexit 99\n')
    fake.chmod(0o755)
    environment = dict(os.environ, ZIG=str(fake), G31_SENTINEL=str(sentinel))
    result = subprocess.run(["sh", str(directory / "bench/run_g31.sh")], env=environment, text=True, capture_output=True, timeout=30)
    (directory / "gate.log").write_text(result.stdout + result.stderr)
    return result, sentinel.exists()


results = []
for name, manifest, expected, remove in CASES:
    result, compiler_called = run(name, manifest, remove)
    assert result.returncode != 0 and expected in result.stderr and not compiler_called, (name, result.returncode, result.stdout, result.stderr)
    results.append({"case": name, "exit": result.returncode, "compiler_called": False, "error": result.stderr.strip()})
    print(name, "PASS: rejected before compiler/solver")
result, compiler_called = run("valid-control", BASE)
assert result.returncode != 0 and compiler_called, ("valid control did not reach sentinel", result.returncode, result.stderr)
results.append({"case": "valid-control", "exit": result.returncode, "compiler_called": True})
(OUT / "results.json").write_text(json.dumps(results, indent=2) + "\n")
print("ALL", len(CASES), "NEGATIVE GATES AND ONE POSITIVE SENTINEL CONTROL PASS")
print("Evidence:", OUT)
