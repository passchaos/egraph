//! Honest companion for bench/g16.zig --ac-only comparing unmodified Rust `egg 0.11.0`
//! and unmodified Rust `egglog 3.0.0` (--release) on:
//!   1. Pure finite AC saturation (comm + assoc-R + assoc-L, N=6, 8, 10: exact 2^N-1 classes,
//!      N + (3^N - 2^(N+1) + 1) binary e-nodes — zero cycles, zero node-limit artifacts).
//!   2. AC sum cancellation (`((((s0 + s1) + ... + s_{N-2}) + neg(s0))) -> s1 + ... + s_{N-2}`).
//! Build in an isolated /tmp Cargo workspace with ~/Work/egg and ~/Work/egglog as read-only
//! path dependencies; never edit ~/Work/egg or ~/Work/egglog.
use egg::{define_language, rewrite, AstSize, Extractor, Id, Runner, SimpleScheduler, Symbol};
use egglog::EGraph as EgglogGraph;
use std::time::Instant;

define_language! {
    enum AcMath {
        Num(i64),
        "+" = Add([Id; 2]),
        "neg" = Neg(Id),
        Sym(Symbol),
    }
}

fn build_pure_sexpr(n_terms: usize) -> String {
    let mut expr = String::from("s0");
    for i in 1..n_terms {
        expr = format!("(+ {expr} s{i})");
    }
    expr
}

fn build_cancel_sexpr(n_terms: usize) -> String {
    let mut expr = String::from("s0");
    for i in 1..(n_terms - 1) {
        expr = format!("(+ {expr} s{i})");
    }
    format!("(+ {expr} (neg s0))")
}

fn bench_egg_pure(n_terms: usize) {
    let rules = vec![
        rewrite!("comm"; "(+ ?a ?b)" => "(+ ?b ?a)"),
        rewrite!("assoc-r"; "(+ (+ ?a ?b) ?c)" => "(+ ?a (+ ?b ?c))"),
        rewrite!("assoc-l"; "(+ ?a (+ ?b ?c))" => "(+ (+ ?a ?b) ?c)"),
    ];
    let expr: egg::RecExpr<AcMath> = build_pure_sexpr(n_terms).parse().unwrap();
    let runs = if n_terms <= 6 { 5 } else { 1 };
    let mut ns: u128 = 0;
    let mut nodes = 0;
    let mut classes = 0;
    let mut stop = String::new();
    for _ in 0..runs {
        let t = Instant::now();
        let runner = Runner::<AcMath, ()>::default()
            .with_scheduler(SimpleScheduler)
            .with_iter_limit(30)
            .with_node_limit(200_000)
            .with_expr(&expr)
            .run(&rules);
        ns += t.elapsed().as_nanos();
        nodes = runner.egraph.total_number_of_nodes();
        classes = runner.egraph.number_of_classes();
        stop = format!("{:?}", runner.stop_reason);
    }
    println!(
        "G16b Rust egg 0.11.0 Pure AC {n_terms:2}-term: {:8.3} ms  (nodes={nodes}, classes={classes}, stop={stop})",
        ns as f64 / runs as f64 / 1e6
    );
}

fn bench_egg_cancel(n_terms: usize, node_limit: usize) {
    let rules = vec![
        rewrite!("comm"; "(+ ?a ?b)" => "(+ ?b ?a)"),
        rewrite!("assoc-r"; "(+ (+ ?a ?b) ?c)" => "(+ ?a (+ ?b ?c))"),
        rewrite!("assoc-l"; "(+ ?a (+ ?b ?c))" => "(+ (+ ?a ?b) ?c)"),
        rewrite!("cancel"; "(+ ?a (neg ?a))" => "0"),
        rewrite!("add-zero"; "(+ ?a 0)" => "?a"),
    ];
    let expr: egg::RecExpr<AcMath> = build_cancel_sexpr(n_terms).parse().unwrap();
    let expected_ast_size = 2 * (n_terms - 2) - 1;
    let runs = if n_terms <= 6 { 3 } else { 1 };
    let mut ns: u128 = 0;
    let mut nodes = 0;
    let mut classes = 0;
    let mut simplified = false;
    let mut stop = String::new();
    for _ in 0..runs {
        let t = Instant::now();
        let runner = Runner::<AcMath, ()>::default()
            .with_scheduler(SimpleScheduler)
            .with_iter_limit(30)
            .with_node_limit(node_limit)
            .with_expr(&expr)
            .run(&rules);
        let root = runner.roots[0];
        let ext = Extractor::new(&runner.egraph, AstSize);
        let (best_cost, _) = ext.find_best(root);
        ns += t.elapsed().as_nanos();
        nodes = runner.egraph.total_number_of_nodes();
        classes = runner.egraph.number_of_classes();
        simplified = best_cost == expected_ast_size;
        stop = format!("{:?}", runner.stop_reason);
    }
    println!(
        "G16b Rust egg 0.11.0 {n_terms:2}-term cancel: {:8.3} ms  (nodes={nodes}, classes={classes}, simplified={simplified}, stop={stop})",
        ns as f64 / runs as f64 / 1e6
    );
}

fn bench_egglog_pure(n_terms: usize) {
    let mut src = String::from(
        "(datatype Expr (Sym String) (Add Expr Expr))\n\
         (rewrite (Add a b) (Add b a))\n\
         (rewrite (Add (Add a b) c) (Add a (Add b c)))\n\
         (rewrite (Add a (Add b c)) (Add (Add a b) c))\n",
    );
    let mut expr = String::from("(Sym \"s0\")");
    for i in 1..n_terms {
        expr = format!("(Add {expr} (Sym \"s{i}\"))");
    }
    src.push_str(&format!("(let root {expr})\n(run 30)\n(print-size Add)\n"));
    let runs = if n_terms <= 6 { 3 } else { 1 };
    let mut ns: u128 = 0;
    let mut add_rows: usize = 0;
    for _ in 0..runs {
        let mut graph = EgglogGraph::default();
        let parsed = graph.parse_program(None, &src).expect("parse");
        let t = Instant::now();
        let out = graph.run_program(parsed).expect("run");
        ns += t.elapsed().as_nanos();
        add_rows = out
            .iter()
            .find_map(|o| match o {
                egglog::CommandOutput::PrintFunctionSize(n) => Some(*n),
                _ => None,
            })
            .unwrap_or(0);
    }
    println!(
        "G16b Rust egglog 3.0.0 Pure AC {n_terms:2}-term: {:8.3} ms  (Add_rows={add_rows}, total_nodes={}, parse/init excluded)",
        ns as f64 / runs as f64 / 1e6,
        add_rows + n_terms
    );
}

fn main() {
    for &n in &[6usize, 8, 10] {
        bench_egg_pure(n);
    }
    for &n in &[6usize, 8, 10] {
        bench_egglog_pure(n);
    }
    for &n in &[6usize, 8, 10] {
        bench_egg_cancel(n, 50_000);
    }
}
