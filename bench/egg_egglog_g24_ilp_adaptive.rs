// Paired Rust companion benchmark for egraph G24 (v1.8.0):
//   - G24b (Rust egg 0.11.0 --release): Identical 100-rule compiler pass (75 absent-op rules +
//     5 AC/distributivity rules + 20 shrinking/cleanup rules over 1024 IR expressions, 120k node limit)
//     using egg's BackoffScheduler!

use egg::{
    define_language, rewrite, AstSize, BackoffScheduler, EGraph, Extractor, Id, RecExpr, Rewrite,
    Runner, Symbol,
};
use std::time::Instant;

define_language! {
    enum CompLang {
        Num(i64),
        "zero" = Zero,
        "one" = One,
        "+" = Add([Id; 2]),
        "*" = Mul([Id; 2]),
        Op(Symbol, Vec<Id>),
    }
}

fn bench_g24b_egg() {
    let mut rules: Vec<Rewrite<CompLang, ()>> = Vec::with_capacity(100);

    // 75 absent-op compiler pass rules (op_20 .. op_94)
    for k in 0..75usize {
        let lhs = format!("(op_{} ?x)", 20 + k);
        let pat_l: egg::Pattern<CompLang> = lhs.parse().unwrap();
        let pat_r: egg::Pattern<CompLang> = "?x".parse().unwrap();
        rules.push(Rewrite::new(format!("absent-{}", k), pat_l, pat_r).unwrap());
    }

    // 5 expansive AC / distributivity rules
    rules.push(rewrite!("add-comm"; "(+ ?a ?b)" => "(+ ?b ?a)"));
    rules.push(rewrite!("mul-comm"; "(* ?a ?b)" => "(* ?b ?a)"));
    rules.push(rewrite!("add-assoc"; "(+ (+ ?a ?b) ?c)" => "(+ ?a (+ ?b ?c))"));
    rules.push(rewrite!("mul-assoc"; "(* (* ?a ?b) ?c)" => "(* ?a (* ?b ?c))"));
    rules.push(rewrite!("mul-dist"; "(* ?a (+ ?b ?c))" => "(+ (* ?a ?b) (* ?a ?c))"));

    // 6 productive shrinking rules
    rules.push(rewrite!("add-0-r"; "(+ ?x zero)" => "?x"));
    rules.push(rewrite!("add-0-l"; "(+ zero ?x)" => "?x"));
    rules.push(rewrite!("mul-1-r"; "(* ?x one)" => "?x"));
    rules.push(rewrite!("mul-1-l"; "(* one ?x)" => "?x"));
    rules.push(rewrite!("mul-0-r"; "(* ?x zero)" => "zero"));
    rules.push(rewrite!("mul-0-l"; "(* zero ?x)" => "zero"));

    // 14 additional absent-op cleanup rules (total = 100 rules!)
    for k in 0..14usize {
        let lhs = format!("(op_{} ?x)", 100 + k);
        let pat_l: egg::Pattern<CompLang> = lhs.parse().unwrap();
        let pat_r: egg::Pattern<CompLang> = "?x".parse().unwrap();
        rules.push(Rewrite::new(format!("clean-{}", k), pat_l, pat_r).unwrap());
    }

    let runs = 5usize;
    let mut total_ns: u128 = 0;
    let mut final_nodes = 0usize;
    let mut final_classes = 0usize;
    let mut final_cost = 0usize;

    for _ in 0..runs {
        let mut eg: EGraph<CompLang, ()> = EGraph::default();
        let mut root0 = Id::from(0);
        for i in 0..1024i64 {
            let expr_s = format!(
                "(* (+ (+ (+ (+ {} zero) (* {} one)) zero) (* {} zero)) one)",
                i + 1,
                i + 101,
                i + 1
            );
            let expr: RecExpr<CompLang> = expr_s.parse().unwrap();
            let id = eg.add_expr(&expr);
            if i == 0 {
                root0 = id;
            }
        }
        eg.rebuild();

        let t0 = Instant::now();
        let runner = Runner::default()
            .with_iter_limit(8)
            .with_node_limit(120_000)
            .with_scheduler(BackoffScheduler::default())
            .with_egraph(eg)
            .run(&rules);
        total_ns += t0.elapsed().as_nanos();
        final_nodes = runner.egraph.total_size();
        final_classes = runner.egraph.number_of_classes();
        let ext = Extractor::new(&runner.egraph, AstSize);
        final_cost = ext.find_best_cost(root0);
    }

    println!(
        "Rust egg 0.11.0 G24b (100-Rule Pass):      {:.3} ms  (nodes={}, classes={}, cost={})",
        (total_ns as f64) / (runs as f64) / 1e6,
        final_nodes,
        final_classes,
        final_cost
    );
}

fn main() {
    bench_g24b_egg();
}
