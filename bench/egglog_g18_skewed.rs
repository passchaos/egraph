use egglog::EGraph;
use std::time::Instant;

fn run_query(label: &str, setup: &str, rule: &str, out_table: &str, runs: usize) {
    let mut total_ns = 0u128;
    let mut rows = 0usize;
    for _ in 0..runs {
        let mut eg = EGraph::default();
        let scmds = eg.parser.get_program_from_string(None, setup).unwrap();
        eg.run_program(scmds).unwrap();
        let rcmds = eg.parser.get_program_from_string(None, rule).unwrap();

        let t0 = Instant::now();
        eg.run_program(rcmds).unwrap();
        total_ns += t0.elapsed().as_nanos();

        let out = eg
            .parse_and_run_program(None, &format!("(print-size {})", out_table))
            .unwrap();
        rows = out
            .last()
            .and_then(|s| s.to_string().trim().parse::<usize>().ok())
            .unwrap_or(0);
    }
    println!(
        "G18a Rust egglog 3.0.0 {:<32}: {:7.3} ms  (rows={}, parse/setup excluded)",
        label,
        total_ns as f64 / runs as f64 / 1e6,
        rows
    );
}

fn main() {
    let mut setup5 = String::from(
        "(relation Tensor (i64 i64))\n\
         (relation Layout (i64 i64))\n\
         (relation Dim (i64 i64))\n\
         (function FuncTarget (i64) i64 :no-merge)\n\
         (relation HotKernel (i64 i64))\n",
    );
    for i in 0..20_000usize {
        setup5.push_str(&format!(
            "(Tensor {} {}) (Layout {} {})\n",
            i,
            (i * 3) % 5000,
            i % 5000,
            (i * 7) % 2500
        ));
    }
    for i in 0..10_000usize {
        let tag = if i < 8 { 999 } else { 1 + (i % 500) };
        setup5.push_str(&format!(
            "(Dim {} {}) (set (FuncTarget {}) {}) (HotKernel {} {})\n",
            i % 2500,
            i,
            i + 100,
            i,
            tag,
            i + 100
        ));
    }
    let rule5 = "(relation Out5 (i64 i64 i64 i64 i64))\n\
        (rule ((Tensor v4 v3) (Layout v3 v2) (Dim v2 v1) (= v1 (FuncTarget v0)) (HotKernel 999 v0))\n\
              ((Out5 v0 v1 v2 v3 v4)))\n\
        (run 1)\n";
    run_query("Skewed 5-Way Compiler (70k)", &setup5, rule5, "Out5", 5);

    let mut setup6 = String::from(
        "(relation E1 (i64 i64))\n\
         (relation E2 (i64 i64))\n\
         (relation E3 (i64 i64))\n\
         (relation E4 (i64 i64))\n\
         (relation E5 (i64 i64))\n\
         (relation Hot (i64 i64))\n",
    );
    for i in 0..10_000usize {
        let tag = if i < 16 { 777 } else { 1 + (i % 400) };
        setup6.push_str(&format!(
            "(E1 {} {}) (E2 {} {}) (E3 {} {}) (E4 {} {}) (E5 {} {}) (Hot {} {})\n",
            i,
            (i + 1) % 2000,
            i % 2000,
            (i + 3) % 2000,
            i % 2000,
            (i + 5) % 2000,
            i % 2000,
            (i + 7) % 2000,
            i % 2000,
            (i + 11) % 2000,
            tag,
            i % 2000
        ));
    }
    let rule6 = "(relation Out6 (i64 i64 i64 i64 i64 i64))\n\
        (rule ((E1 v5 v4) (E2 v4 v3) (E3 v3 v2) (E4 v2 v1) (E5 v1 v0) (Hot 777 v0))\n\
              ((Out6 v0 v1 v2 v3 v4 v5)))\n\
        (run 1)\n";
    run_query("Skewed 6-Way Chain (60k)", &setup6, rule6, "Out6", 5);
}
