# Independent release verification — egraph 2.4.0 (G30)

Verified on Linux aarch64, Zig 0.16.0, 2026-12-30.

## Gates

- **213/213 Debug and ReleaseSafe tests passed**, including exercised allocation-failure and new partial-zone/duplicate/deletion regressions.
- **20/20 CLI DSL scripts passed**; positive JSON parsed, and a missing-input negative case returned valid error JSON with exit code 1.
- Pure-Zig CLI/library-module build passed. No C ABI/library/header installation remains.
- Trusted `proof_verifier.zig` is unchanged at **248 lines**.
- Full ReleaseFast `bench-vs` assertions passed; formatting, diff and credential scans passed.

## Parent-run synthetic measurements

| Workload | Measurement | Verified result / scope |
|---|---:|---|
| G27 uncompressed 200k-row range + semijoin + group-by | **308.5 us** | range 40,400; semijoin 100,000; groups 1,000; sum 7,899,520 |
| 2M-row mmap selective range | **30.8 us**, versus **1,674.2 us** without zone maps | skips 30/31 zones; warm file-cache, selective access |
| 16-delta mmap chain | **0.395 ms** open + SHA; **10.7 us** query | 1,278 matching rows |
| 256L hardware schedule candidates | **8.69 ms 1T / 4.46 ms 4T** | 3 verified candidates; **exact=false, local_exact=false, barrier=true** |

The parent previously reproduced G27 at 1,320.5 us before this repair; the same benchmark now runs at 308.5 us. The worker additionally compared immutable historical G27 and v2.3.0 on the same CPU/data/compiler and located the earlier regression in generic compressed-column decoding, with matching result hashes. These observations do not assert universal performance non-regression or unrestricted scheduling optimality.

## Interpretation

Persisted mmap cache reuse versus Rust fresh materialization is a different-workload comparison and must not be called equal-work in-memory query superiority. Selective mmap access uses a warm filesystem cache and does not imply full SHA validation; delta-chain opening includes SHA validation. Mmap support is currently Linux-only. Large segmented/list-scheduled hardware candidate extraction is not an unrestricted globally optimal Pareto frontier.
