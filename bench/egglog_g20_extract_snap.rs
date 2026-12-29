use egglog::EGraph;
use std::time::Instant;

fn bench_extract(layers: usize, runs: usize) {
    let mut prog = String::from(
        "(datatype Expr\n\
           (Input i64 :cost 1)\n\
           (MatMul Expr Expr :cost 10)\n\
           (AddBias Expr Expr :cost 3)\n\
           (Act Expr :cost 2)\n\
           (FusedMMBA Expr Expr Expr :cost 9)\n\
           (Residual Expr Expr :cost 2))\n\
         (let p_0 (Input 0))\n",
    );
    for l in 0..layers {
        prog.push_str(&format!(
            "(let w_{l} (Input {w}))\n\
             (let b_{l} (Input {b}))\n\
             (let act_{l} (Act (AddBias (MatMul p_{l} w_{l}) b_{l})))\n\
             (let fus_{l} (FusedMMBA p_{l} w_{l} b_{l}))\n\
             (union act_{l} fus_{l})\n\
             (let p_{next} (Residual p_{l} act_{l}))\n",
            l = l,
            next = l + 1,
            w = l * 2 + 1,
            b = l * 2 + 2
        ));
    }

    let mut eg = EGraph::default();
    let scmds = eg.parser.get_program_from_string(None, &prog).unwrap();
    eg.run_program(scmds).unwrap();
    let root_expr = eg
        .parser
        .get_expr_from_string(None, &format!("p_{}", layers))
        .unwrap();
    let (sort, val) = eg.eval_expr(&root_expr).unwrap();

    let mut total_ns = 0u128;
    let mut dag_nodes = 0usize;
    let mut tree_cost = 0u64;
    for _ in 0..runs {
        let t0 = Instant::now();
        let (termdag, _tid, cost) = eg.extract_value(&sort, val).unwrap();
        total_ns += t0.elapsed().as_nanos();
        dag_nodes = termdag.size();
        tree_cost = cost;
    }
    println!(
        "G20a Rust egglog 3.0.0 {:2}L ML extract_value    : {:7.3} ms  (termdag_nodes={}, tree_cost={}, zero S-expr)",
        layers,
        total_ns as f64 / runs as f64 / 1e6,
        dag_nodes,
        tree_cost
    );
}

fn bench_remat_100k(runs: usize) {
    let mut setup = String::from(
        "(relation Edge (i64 i64))\n\
         (relation Path (i64 i64))\n",
    );
    for comp in 0..179usize {
        let base = comp * 33;
        for step in 0..32usize {
            setup.push_str(&format!("(Edge {} {})\n", base + step, base + step + 1));
        }
        setup.push_str(&format!("(Edge {} {})\n", base + 29, base + 31));
    }
    let rules = "(rule ((Edge x y)) ((Path x y)))\n\
                 (rule ((Path x y) (Edge y z)) ((Path x z)))\n\
                 (run 64)\n";

    let mut total_ns = 0u128;
    let mut path_rows = 0usize;
    for _ in 0..runs {
        let mut eg = EGraph::default();
        let scmds = eg.parser.get_program_from_string(None, &setup).unwrap();
        let rcmds = eg.parser.get_program_from_string(None, rules).unwrap();
        let t0 = Instant::now();
        eg.run_program(scmds).unwrap();
        eg.run_program(rcmds).unwrap();
        total_ns += t0.elapsed().as_nanos();
        let out = eg.parse_and_run_program(None, "(print-size Path)").unwrap();
        path_rows = out
            .last()
            .and_then(|s| s.to_string().trim().parse::<usize>().ok())
            .unwrap_or(0);
    }
    assert_eq!(path_rows, 179 * 528);
    println!(
        "G20b Rust egglog 3.0.0 100k rematerialize      : {:7.3} ms  (paths={}, parse excluded)",
        total_ns as f64 / runs as f64 / 1e6,
        path_rows
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--remat-only") {
        bench_remat_100k(3);
    } else if args.iter().any(|a| a == "--extract-only") {
        for &l in &[16usize, 32, 64] {
            bench_extract(l, 5);
        }
    } else {
        for &l in &[16usize, 32, 64] {
            bench_extract(l, 5);
        }
        bench_remat_100k(3);
    }
}
