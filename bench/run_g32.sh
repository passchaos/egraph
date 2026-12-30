#!/bin/sh
# Same-CPU paired ReleaseFast benchmark: immutable a8cb7bb9 native baseline vs G32 native refinement
# (+ optional pinned extremum v0.1.1 G31 MILP on eligible small zero-footprint DAG).
# Never modifies git history or compiles live sibling solver sources.
set -eu
cd "$(dirname "$0")/.."
ZIG=${ZIG:-/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig}
REPO=${EXTREMUM_REPO:-$PWD/../extremum}
BASE_COMMIT=a8cb7bb97e3a3e5fdf0abfda57ecacbdefdc6eee
SOLVER_COMMIT=1e1b9931399d812130e1a7466856f3133f9fed8c
SOLVER_ARCHIVE_SHA=ad833614f92c36bf9fdc665ecb659ceae9ed795c737f703c6587ed0c6ef62caf
SOLVER_ROOT_SHA=723a31812e8109404f6123ca40251a8a8510dd98f148eacc1efeb12d578f3906
CPU=${G32_CPU:-6}
TRIALS=${G32_TRIALS:-5}
BUDGET=${G32_MAX_STATES:-512}

if [ -d /nav_env/Temp ]; then default_temp=/nav_env/Temp; else default_temp=${TMPDIR:-/tmp}; fi
DIR=${G32_BENCH_DIR:-$(mktemp -d "$default_temp/egraph-g32-bench.XXXXXX")}
LOCAL_CACHE="$DIR/local-cache"
GLOBAL_CACHE=${G32_GLOBAL_CACHE_DIR:-$DIR/global-cache}
export TMPDIR="$DIR/tmp"
mkdir -p "$DIR/base" "$DIR/solver" "$LOCAL_CACHE" "$GLOBAL_CACHE" "$TMPDIR"

[ "$("$ZIG" version)" = 0.16.0 ]
[ "$(git rev-parse "$BASE_COMMIT^{commit}")" = "$BASE_COMMIT" ]
git archive "$BASE_COMMIT" src | tar -x -C "$DIR/base"
chmod -R a-w "$DIR/base"

"$ZIG" build-exe -OReleaseFast --cache-dir "$LOCAL_CACHE" --global-cache-dir "$GLOBAL_CACHE" \
    bench/wait4.zig -femit-bin="$DIR/wait4"
"$ZIG" build-exe -OReleaseFast --cache-dir "$LOCAL_CACHE" --global-cache-dir "$GLOBAL_CACHE" \
    --dep egraph -Mroot=bench/g32_baseline.zig -Megraph="$DIR/base/src/root.zig" -femit-bin="$DIR/base-bin"
"$ZIG" build-exe -OReleaseFast --cache-dir "$LOCAL_CACHE" --global-cache-dir "$GLOBAL_CACHE" \
    --dep egraph -Mroot=bench/g32_refine.zig -Megraph=src/root.zig -femit-bin="$DIR/refine-bin"

HAVE_MILP=0
if [ -d "$REPO/.git" ] && [ "$(git -C "$REPO" rev-parse "$SOLVER_COMMIT^{commit}" 2>/dev/null || true)" = "$SOLVER_COMMIT" ]; then
    git -C "$REPO" archive "$SOLVER_COMMIT" > "$DIR/solver.tar"
    [ "$(sha256sum "$DIR/solver.tar" | cut -d' ' -f1)" = "$SOLVER_ARCHIVE_SHA" ]
    tar -xf "$DIR/solver.tar" -C "$DIR/solver"
    [ "$(sha256sum "$DIR/solver/src/root.zig" | cut -d' ' -f1)" = "$SOLVER_ROOT_SHA" ]
    chmod -R a-w "$DIR/solver"
    cat > "$DIR/provenance.zig" <<EOF
pub const qualified = true;
pub const commit = "$SOLVER_COMMIT";
pub const version = "0.1.1";
pub const archive_sha256 = "$SOLVER_ARCHIVE_SHA";
EOF
    "$ZIG" build-exe -OReleaseFast --cache-dir "$LOCAL_CACHE" --global-cache-dir "$GLOBAL_CACHE" \
        --dep egraph --dep extremum --dep g31_provenance \
        -Mroot=bench/g32_milp.zig -Megraph=src/root.zig \
        -Mextremum="$DIR/solver/src/root.zig" -Mg31_provenance="$DIR/provenance.zig" \
        -femit-bin="$DIR/milp-bin"
    HAVE_MILP=1
fi

printf 'G32_BENCH_DIR=%s BASE=%s CPU=%s TRIALS=%s MAX_STATES=%s HAVE_MILP=%s\n' \
    "$DIR" "$BASE_COMMIT" "$CPU" "$TRIALS" "$BUDGET" "$HAVE_MILP"

for case_name in small-4 small-crosscut-4 serial-64 med-k3 med-64L large-256L; do
    i=1
    while [ "$i" -le "$TRIALS" ]; do
        printf -- '--- trial=%s case=%s ---\n' "$i" "$case_name"
        if [ $((i % 2)) -eq 1 ]; then
            taskset -c "$CPU" "$DIR/wait4" "$DIR/base-bin" "$case_name"
            taskset -c "$CPU" "$DIR/wait4" "$DIR/refine-bin" "$case_name" "$BUDGET"
        else
            taskset -c "$CPU" "$DIR/wait4" "$DIR/refine-bin" "$case_name" "$BUDGET"
            taskset -c "$CPU" "$DIR/wait4" "$DIR/base-bin" "$case_name"
        fi
        if [ "$case_name" = small-4 ] || [ "$case_name" = small-crosscut-4 ]; then if [ "$HAVE_MILP" -eq 1 ]; then
            taskset -c "$CPU" "$DIR/wait4" "$DIR/milp-bin" "$case_name"
        fi; fi
        i=$((i + 1))
    done
done
