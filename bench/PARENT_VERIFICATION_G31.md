# G31 parent verification — optional fixed-DAG MILP integration

This focused opt-in slice adds `egraph.schedule_milp` and an actual pinned `extremum.Model` benchmark consumer. The default module and CLI retain zero external dependencies. The package/CLI version remains2.4.0; this is not a default-path promotion or an unrestricted hardware scheduler.

## Immutable solver and source boundary

The consumer compiles only an immutable archive of published extremum v0.1.1:

- Commit: `1e1b9931399d812130e1a7466856f3133f9fed8c`.
- Archive SHA256: `ad833614f92c36bf9fdc665ecb659ceae9ed795c737f703c6587ed0c6ef62caf`.
- The unsafe historical v0.1.0 pin is rejected. Live sibling solver sources are never compiled.
- `bench/g31_manifest.json` has mandatory hashes for exactly seven named source files. The shell guard validates all seven before invoking Zig or extracting the solver.
- Parent independently checked all seven hashes and confirmed the five computational sources remain byte-identical to the independently reviewed first snapshot. Only the runner/documentation and derived manifest changed during provenance hardening.

The package now includes `docs/` and `LICENSE`: the mandatory documentation hash must remain available in a fetched package. Neither a solver package dependency nor a C interface is added.

## Parent default and interface gates

- Full Debug **219/219** tests:213 baseline plus six G31 tests; run32s, maximum RSS151MiB.
- Full ReleaseSafe **219/219**: run5s, maximum RSS144MiB. The original combined dual-mode command hit its600s observation deadline during the cold ReleaseSafe compile, after Debug had passed. Its diagnostic-free log was retained; a separate ReleaseSafe-only invocation used the completed cached compilation and passed. The passing Debug suite was not repeated.
- Static ReleaseSafe CLI **20/20** existing DSL scripts, version check, positive JSON and negative `CheckFailed` JSON all passed. `readelf` confirms no ELF interpreter or dynamic `NEEDED` library. Test copies relocate only `/tmp/` artifact paths and use isolated working directories; DSL operations/checks are unchanged.
- An actual `zig fetch` of the release-source archive preserved all seven mandatory source inputs, `docs/` and `LICENSE`. From Zig0.16's fetched compressed-cache package (unpacked outside the repository), the ordinary shell consumer passed **2/2 Debug and2/2 ReleaseSafe**, then made nine ReleaseFast solver calls with makespans4/4/3, oracle/current agreement and all exact/search-complete flags false. Real infeasible/node-limit/tampering controls also passed. See `packaged-consumer.log`; its timings are not substituted into the original table.
- Formatting, shell syntax, diff whitespace and source-manifest checks pass.
- **22/22** provenance-negative gates pass with a compiler sentinel, including missing/empty/malformed hash maps; omission of each of the seven keys; extra/absolute/traversal/alias keys; malformed or wrong hashes; missing source; and the rejected solver pin. An additional positive control reaches the sentinel. Reproduce using `python3 bench/check_g31_manifest.py <new-output-directory>`.

The first source snapshot manifest remains `3dc5975b0532bed67cbce0540b6a5a23ae3dc254ece03a2a6cd92dcd8639b4af`; it is retained rather than overwritten by later documentation/provenance hardening. Parent artifacts: `/nav_env/Temp/egraph-g31-parent-gates-20261230/`.

## Independent mathematical and actual-solver review

Full report: `/nav_env/Temp/egraph-g31-independent-review/REPORT.md`.

- **44** independently Cartesian-enumerated DAGs, including22 backward-index edges:25 feasible/19 infeasible,5,800 complete legal-choice assignments,535 physical schedules,33,075 makespan-variable assignments. The parent separately enumerated the physical schedules and recomputed every optimum and aggregate count.
- Exported integer rows exactly match the supported physical constraints and C>=makespan. Every legal choice is present uniquely; reversed witness operation order is accepted correctly.
- **5/5** independent tests in Debug, ReleaseSafe and ReleaseFast.
- **90 actual pinned solver calls per mode**:88 calls with cuts on/off (50 accepted schedules and38 numerical-infeasible replies), plus real node-limit and successful solve/tampering controls. No wrong optimum or invalid accepted schedule was found in this bounded corpus. All actually accepted raw vectors in it are finite exact integers.
- Frozen native contracts **6/6** and actual consumer tests **2/2** independently reran in Debug/ReleaseSafe, including ownership and the exercised exhaustive allocation-failure paths.

The ingress API permits values within1e-7 of integers and then exactly validates the rounded physical schedule. It does not certify strict membership of every arbitrary raw numerical vector. A claimed numerical-optimal status only echoes the solver; **is_exact=false and search_complete=false remain mandatory**. A valid primal schedule is not a complete optimality or infeasibility proof.

## Measurements and limits

Original paired evidence remains unchanged at `/nav_env/Temp/egraph-g31-final/actual-paired.log`, SHA256 `4c55cf46b0da4ead3cbdbd7d2b3cf2e5a953a5319ca626e7e82436592272897b`. Parent and independent reviewer both recomputed its nine rows and all timing summaries. Later replays are retained separately.

| Case | Actual / oracle / current / FIFO makespan | Actual median | Current median | Actual/current time |
|---|---|---:|---:|---:|
| FIFO trap |4 /4 /4 /6|1774.0us|18.0us|98.56x slower|
| Three flexible |4 /4 /4 /4|82068.9us|35.8us|2292.43x slower|
| Fork affinity |3 /3 /3 /3|1316.3us|16.4us|80.26x slower|

This establishes real optional solver integration and schedule quality versusFIFO, **not speedup versus the existing extractor**, GPU benefit, or industrial-scale completion. Solver times include model construction, solving and auditing; current times include graph construction, extraction and auditing. Cold allocator effects are retained in the original observations.

Supported scope: fixed positive-integer-duration DAGs, two lanes, at most16 tasks, horizon64 and2049 variables. Memory/register/live-value budgets, nonzero output/scratch footprints, alias/liveness/in-place/shared-resource requirements, preemption and other lane counts are rejected. Eclass/enode choice optimization, complete exact MILP proof traces and unrestricted asynchronous hardware Pareto extraction are outside this adapter.
