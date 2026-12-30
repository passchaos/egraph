#!/bin/sh
# OPTIONAL consumer only. Read immutable Git objects, never the live solver src.
set -eu
cd "$(dirname "$0")/.."
ZIG=${ZIG:-/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig}
REPO=${EXTREMUM_REPO:-$PWD/../extremum}
metadata=$(python3 - <<'PY'
import hashlib,json,pathlib,re,sys
m=json.load(open('bench/g31_manifest.json'))
if m['qualified'] is not True:
    sys.exit('G31 BLOCKED: no parent-approved solver pin; no qualification or benchmark ran.')
c=m['solver_commit']; v=m['solver_version']
if c != '1e1b9931399d812130e1a7466856f3133f9fed8c' or c in m['rejected_commits'] or v != '0.1.1':
    sys.exit('G31 invalid/rejected solver pin/version')
keys=('archive_sha256','root_sha256','model_sha256','milp_sha256')
for k in keys:
    if not isinstance(m[k],str) or not re.fullmatch('[0-9a-f]{64}',m[k]): sys.exit('G31 missing provenance hash')
source_keys=(
    'src/schedule_milp.zig','src/tests_g31.zig','src/root.zig',
    'bench/g31_oracle.zig','bench/g31_extremum.zig','bench/run_g31.sh',
    'docs/g31-scheduling-milp.md',
)
if 'source_sha256' not in m or not isinstance(m['source_sha256'],dict):
    sys.exit('G31 source_sha256 is required and must be an object')
source_hashes=m['source_sha256']
for name in source_hashes:
    p=pathlib.PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts:
        sys.exit('G31 invalid frozen source path: '+name)
if set(source_hashes)!=set(source_keys):
    sys.exit('G31 exactly seven defined frozen source keys are required')
for name in source_keys:
    expected=source_hashes[name]
    if not isinstance(expected,str) or not re.fullmatch('[0-9a-f]{64}',expected):
        sys.exit('G31 invalid frozen source SHA-256: '+name)
    try:
        actual=hashlib.sha256(pathlib.Path(name).read_bytes()).hexdigest()
    except OSError:
        sys.exit('G31 frozen consumer source unavailable: '+name)
    if actual!=expected:
        sys.exit('G31 frozen consumer source mismatch: '+name)
print(c,v,*(m[k] for k in keys))
PY
)
set -- $metadata
COMMIT=$1; VERSION=$2; ARCHIVE_HASH=$3; ROOT_HASH=$4; MODEL_HASH=$5; MILP_HASH=$6
[ "$("$ZIG" version)" = 0.16.0 ]
[ "$(git -C "$REPO" rev-parse "$COMMIT^{commit}")" = "$COMMIT" ]
if [ -d /nav_env/Temp ]; then default_temp=/nav_env/Temp; else default_temp=${TMPDIR:-/tmp}; fi
BASE=${G31_TEMP_ROOT:-$default_temp}
DIR=${G31_DIR:-$(mktemp -d "$BASE/egraph-g31.XXXXXX")}
LOCAL_CACHE="$DIR/local-cache"
GLOBAL_CACHE=${G31_GLOBAL_CACHE_DIR:-$DIR/global-cache}
export TMPDIR="$DIR/tmp"
mkdir -p "$DIR" "$LOCAL_CACHE" "$GLOBAL_CACHE" "$TMPDIR"
mkdir "$DIR/solver"
git -C "$REPO" archive "$COMMIT" > "$DIR/solver.tar"
[ "$(sha256sum "$DIR/solver.tar" | cut -d' ' -f1)" = "$ARCHIVE_HASH" ]
tar -xf "$DIR/solver.tar" -C "$DIR/solver"
[ "$(sha256sum "$DIR/solver/src/root.zig" | cut -d' ' -f1)" = "$ROOT_HASH" ]
[ "$(sha256sum "$DIR/solver/src/model.zig" | cut -d' ' -f1)" = "$MODEL_HASH" ]
[ "$(sha256sum "$DIR/solver/src/milp.zig" | cut -d' ' -f1)" = "$MILP_HASH" ]
chmod -R a-w "$DIR/solver"
cp bench/g31_manifest.json "$DIR/manifest.json"
cat > "$DIR/provenance.zig" <<EOF
pub const qualified = true;
pub const commit = "$COMMIT";
pub const version = "$VERSION";
pub const archive_sha256 = "$ARCHIVE_HASH";
EOF
printf 'Qualified immutable extremum %s at %s\nLocal cache %s; global cache %s\n' "$COMMIT" "$DIR" "$LOCAL_CACHE" "$GLOBAL_CACHE"
for mode in Debug ReleaseSafe; do
    "$ZIG" test -O"$mode" --cache-dir "$LOCAL_CACHE" --global-cache-dir "$GLOBAL_CACHE" \
        --test-filter 'G31 extremum' --dep egraph --dep extremum --dep g31_provenance \
        -Mroot=bench/g31_extremum.zig -Megraph=src/root.zig \
        -Mextremum="$DIR/solver/src/root.zig" -Mg31_provenance="$DIR/provenance.zig"
done
"$ZIG" build-exe -OReleaseFast --cache-dir "$LOCAL_CACHE" --global-cache-dir "$GLOBAL_CACHE" \
    --dep egraph --dep extremum --dep g31_provenance \
    -Mroot=bench/g31_extremum.zig -Megraph=src/root.zig \
    -Mextremum="$DIR/solver/src/root.zig" -Mg31_provenance="$DIR/provenance.zig" -femit-bin="$DIR/consumer"
"$DIR/consumer"
