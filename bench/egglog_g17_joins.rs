use egglog::EGraph;
use std::time::Instant;

fn run_egglog_query(label: &str, setup_src: &str, rule_src: &str, tables: &[&str], runs: usize) {
    let mut total_ns = 0u128;
    let mut total_rows = 0usize;
    for _ in 0..runs {
        let mut egraph = EGraph::default();
        let setup_cmds = egraph
            .parser
            .get_program_from_string(None, setup_src)
            .unwrap();
        egraph.run_program(setup_cmds).unwrap();
        let rule_cmds = egraph
            .parser
            .get_program_from_string(None, rule_src)
            .unwrap();

        let t0 = Instant::now();
        egraph.run_program(rule_cmds).unwrap();
        total_ns += t0.elapsed().as_nanos();

        let mut sum = 0usize;
        for tbl in tables {
            let out = egraph
                .parse_and_run_program(None, &format!("(print-size {})", tbl))
                .unwrap();
            sum += out
                .last()
                .and_then(|s| s.to_string().trim().parse::<usize>().ok())
                .unwrap_or(0);
        }
        total_rows = sum;
    }
    println!(
        "G17c Rust egglog 3.0.0 {:<30}: {:7.3} ms  (rows={}, parse/setup excluded)",
        label,
        total_ns as f64 / runs as f64 / 1e6,
        total_rows
    );
}

fn main() {
    let strides: [usize; 10] = [1, 2, 3, 4, 5, 6, 7, 9, 11, 13];
    let n_v = 400usize;
    let mut edge_setup = String::from("(relation Edge (i64 i64))\n");
    for u in 0..n_v {
        for &d in &strides {
            let v = (u + d) % n_v;
            edge_setup.push_str(&format!("(Edge {} {})\n", u, v));
        }
    }

    // 1. 3-Way Triangle Join
    let tri_rule = "(relation Tri (i64 i64 i64))\n\
        (rule ((Edge a b) (Edge b c) (Edge a c)) ((Tri a b c)))\n\
        (run 1)\n";
    run_egglog_query(
        "3-Way Triangle (400v/4k)",
        &edge_setup,
        tri_rule,
        &["Tri"],
        5,
    );

    // 2. 4-Way 4-Clique Join
    let clq_rule = "(relation Clq4 (i64 i64 i64 i64))\n\
        (rule ((Edge a b) (Edge b c) (Edge a c) (Edge a d) (Edge b d) (Edge c d)) ((Clq4 a b c d)))\n\
        (run 1)\n";
    run_egglog_query(
        "4-Way 4-Clique (400v/4k)",
        &edge_setup,
        clq_rule,
        &["Clq4"],
        5,
    );

    // 3. 5-Way Cyclic Tensor Contraction Ring
    let dim = 200usize;
    let mut tensor_setup = String::from(
        "(relation A (i64 i64))\n(relation B (i64 i64))\n(relation C (i64 i64))\n(relation D (i64 i64))\n(relation E (i64 i64))\n",
    );
    for u in 0..dim {
        for d in [1usize, 2, 3, 4] {
            let v = (u + d) % dim;
            tensor_setup.push_str(&format!(
                "(A {0} {1}) (B {0} {1}) (C {0} {1}) (D {0} {1})\n",
                u, v
            ));
        }
        for d in [4usize, 6, 8, 10] {
            let v = (u + d) % dim;
            tensor_setup.push_str(&format!("(E {} {})\n", u, v));
        }
    }
    let tensor_rule = "(relation Out5 (i64 i64 i64 i64 i64))\n\
        (rule ((A i j) (B j k) (C k l) (D l m) (E i m)) ((Out5 i j k l m)))\n\
        (run 1)\n";
    run_egglog_query(
        "5-Way Tensor Ring (200d)",
        &tensor_setup,
        tensor_rule,
        &["Out5"],
        5,
    );

    // 4. 4-Rule Shared-Prefix Batch Epoch
    let batch_rule = "(relation Tri (i64 i64 i64))\n\
        (relation Cyc (i64 i64 i64))\n\
        (relation Clq4 (i64 i64 i64 i64))\n\
        (relation Wedge (i64 i64 i64))\n\
        (rule ((Edge a b) (Edge b c) (Edge a c)) ((Tri a b c)))\n\
        (rule ((Edge a b) (Edge b c) (Edge c a)) ((Cyc a b c)))\n\
        (rule ((Edge a b) (Edge b c) (Edge a c) (Edge a d) (Edge b d) (Edge c d)) ((Clq4 a b c d)))\n\
        (rule ((Edge a b) (Edge b c)) ((Wedge a b c)))\n\
        (run 1)\n";
    run_egglog_query(
        "4-Rule Multi-Query Batch",
        &edge_setup,
        batch_rule,
        &["Tri", "Cyc", "Clq4", "Wedge"],
        5,
    );
}
