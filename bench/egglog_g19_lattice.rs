use egglog::EGraph;
use std::time::Instant;

fn run_case(label: &str, setup: &str, rule: &str, table: &str, expected_sum: i64, runs: usize) {
    let mut total_ns = 0u128;
    let mut rows = 0usize;
    let mut checksum = 0i64;
    for run_i in 0..runs {
        let mut eg = EGraph::default();
        let scmds = eg.parser.get_program_from_string(None, setup).unwrap();
        eg.run_program(scmds).unwrap();
        let rcmds = eg.parser.get_program_from_string(None, rule).unwrap();

        let t0 = Instant::now();
        eg.run_program(rcmds).unwrap();
        total_ns += t0.elapsed().as_nanos();

        if run_i + 1 == runs {
            let out = eg
                .parse_and_run_program(None, &format!("(print-function {} 5000)", table))
                .unwrap();
            rows = 0;
            checksum = 0;
            for msg in &out {
                for line in msg.to_string().lines() {
                    if let Some((_, rhs)) = line.rsplit_once("->") {
                        if let Ok(v) = rhs.trim().trim_end_matches(')').parse::<i64>() {
                            rows += 1;
                            checksum += v;
                        }
                    }
                }
            }
            assert_eq!(rows, 2000, "row count mismatch for {}", label);
            assert_eq!(checksum, expected_sum, "checksum mismatch for {}", label);
        }
    }
    println!(
        "G19b Rust egglog 3.0.0 {:<34}: {:7.3} ms  (rows={}, sum={}, exact=true, parse/setup excluded)",
        label,
        total_ns as f64 / runs as f64 / 1e6,
        rows,
        checksum
    );
}

fn main() {
    let n_procs = 50usize;

    // 1. CFG Reaching-Definitions (`:merge (| old new)`) over 2,000 basic blocks (50 x 40)
    let mut bit_setup = String::from(
        "(relation Edge (i64 i64))\n\
         (function Reach (i64) i64 :merge (| old new))\n",
    );
    for p in 0..n_procs {
        let base = p * 40;
        for s in 0..39 {
            bit_setup.push_str(&format!("(Edge {} {})\n", base + s, base + s + 1));
        }
        bit_setup.push_str(&format!("(Edge {} {})\n", base + 35, base + 10));
        bit_setup.push_str(&format!("(Edge {} {})\n", base + 5, base + 20));
        for s in (0..40).step_by(5) {
            let bit: i64 = 1i64 << ((s / 5) & 31);
            bit_setup.push_str(&format!("(set (Reach {}) {})\n", base + s, bit));
        }
    }
    let bit_rule = "(rule ((= m (Reach u)) (Edge u v)) ((set (Reach v) m)))\n(run 128)\n";
    run_case(
        "CFG Bitset Dataflow (bit_or, 2k)",
        &bit_setup,
        bit_rule,
        "Reach",
        383500,
        5,
    );

    // 2. Weighted Cost-Lattice Shortest Paths (`:merge (min old new)`) over 2,000 nodes (50 x 40)
    let mut min_setup = String::from(
        "(relation WEdge (i64 i64 i64))\n\
         (function Cost (i64) i64 :merge (min old new))\n",
    );
    for p in 0..n_procs {
        let base = p * 40;
        for s in 0..39 {
            min_setup.push_str(&format!(
                "(WEdge {} {} {})\n",
                base + s,
                base + s + 1,
                2 + (s % 5)
            ));
        }
        min_setup.push_str(&format!("(WEdge {} {} 3)\n", base + 2, base + 25));
        min_setup.push_str(&format!("(WEdge {} {} 8)\n", base + 10, base + 30));
        min_setup.push_str(&format!("(set (Cost {}) 0)\n", base));
    }
    let min_rule = "(rule ((= d (Cost u)) (WEdge u v w)) ((set (Cost v) (+ d w))))\n(run 128)\n";
    run_case(
        "Cost Lattice Fixpoint (min, 2k)",
        &min_setup,
        min_rule,
        "Cost",
        83000,
        5,
    );
}
