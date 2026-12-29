use egg::*;
use std::time::Instant;

define_language! {
    enum ScaleLang {
        Num(i64),
        "+" = Add([Id; 2]),
        "*" = Mul([Id; 2]),
        "-" = Sub([Id; 2]),
        "neg" = Neg(Id),
    }
}

fn rules() -> Vec<Rewrite<ScaleLang, ()>> {
    vec![
        rewrite!("add-zero"; "(+ ?x 0)" => "?x"),
        rewrite!("mul-one"; "(* ?x 1)" => "?x"),
        rewrite!("sub-zero"; "(- ?x 0)" => "?x"),
        rewrite!("neg-neg"; "(neg (neg ?x))" => "?x"),
        rewrite!("add-comm"; "(+ ?x ?y)" => "(+ ?y ?x)"),
        rewrite!("mul-comm"; "(* ?x ?y)" => "(* ?y ?x)"),
        rewrite!("mul-zero"; "(* ?x 0)" => "0"),
        rewrite!("sub-self"; "(- ?x ?x)" => "0"),
    ]
}

fn build_graph(n_blocks: usize) -> EGraph<ScaleLang, ()> {
    let mut g = EGraph::default();
    let zero = g.add(ScaleLang::Num(0));
    let one = g.add(ScaleLang::Num(1));
    for i in 0..n_blocks {
        let x = g.add(ScaleLang::Num((i + 2) as i64));
        let y = g.add(ScaleLang::Num((i + 100_002) as i64));
        let t1 = g.add(ScaleLang::Add([x, zero]));
        let t2 = g.add(ScaleLang::Mul([t1, one]));
        let t3 = g.add(ScaleLang::Add([t2, y]));
        let t4 = g.add(ScaleLang::Mul([t3, one]));
        let t5 = g.add(ScaleLang::Sub([t4, zero]));
        let t6 = g.add(ScaleLang::Neg(t5));
        g.add(ScaleLang::Neg(t6));
    }
    g
}

fn main() {
    let n_blocks = 8_000usize;
    let rws = rules();
    let runs = 3usize;
    let mut total_ns = 0u128;
    let mut final_nodes = 0usize;
    let mut final_classes = 0usize;
    for _ in 0..runs {
        let g = build_graph(n_blocks);
        let t0 = Instant::now();
        let runner = Runner::default()
            .with_egraph(g)
            .with_scheduler(SimpleScheduler)
            .with_iter_limit(4)
            .with_node_limit(500_000)
            .run(&rws);
        total_ns += t0.elapsed().as_nanos();
        final_nodes = runner.egraph.total_number_of_nodes();
        final_classes = runner.egraph.number_of_classes();
    }
    println!(
        "G18c Rust egg 0.11.0 72k->104k Scale Sat (1T):   {:7.3} ms  (nodes={}, cls={})",
        total_ns as f64 / runs as f64 / 1e6,
        final_nodes,
        final_classes
    );

    let deep_rules: Vec<Rewrite<ScaleLang, ()>> = vec![
        rewrite!("add-zero"; "(+ ?x 0)" => "?x"),
        rewrite!("mul-one"; "(* ?x 1)" => "?x"),
        rewrite!("sub-zero"; "(- ?x 0)" => "?x"),
        rewrite!("neg-neg"; "(neg (neg ?x))" => "?x"),
        rewrite!("add-comm"; "(+ ?x ?y)" => "(+ ?y ?x)"),
        rewrite!("mul-comm"; "(* ?x ?y)" => "(* ?y ?x)"),
        rewrite!("add-assoc"; "(+ (+ ?x ?y) ?z)" => "(+ ?x (+ ?y ?z))"),
        rewrite!("mul-assoc"; "(* (* ?x ?y) ?z)" => "(* ?x (* ?y ?z))"),
        rewrite!("dist"; "(* ?x (+ ?y ?z))" => "(+ (* ?x ?y) (* ?x ?z))"),
        rewrite!("factor"; "(+ (* ?x ?y) (* ?x ?z))" => "(* ?x (+ ?y ?z))"),
        rewrite!("neg-add"; "(neg (+ ?x ?y))" => "(+ (neg ?x) (neg ?y))"),
        rewrite!("sub-add"; "(- ?x ?y)" => "(+ ?x (neg ?y))"),
    ];
    let mut d_ns = 0u128;
    let mut d_nodes = 0usize;
    let mut d_cls = 0usize;
    for _ in 0..runs {
        let g = build_graph(4_000);
        let t0 = Instant::now();
        let runner = Runner::default()
            .with_egraph(g)
            .with_scheduler(SimpleScheduler)
            .with_iter_limit(3)
            .with_node_limit(1_000_000)
            .run(&deep_rules);
        d_ns += t0.elapsed().as_nanos();
        d_nodes = runner.egraph.total_number_of_nodes();
        d_cls = runner.egraph.number_of_classes();
    }
    println!(
        "G18c Rust egg 0.11.0 Deep 12-Rule Sat (1T):      {:7.3} ms  (nodes={}, cls={})",
        d_ns as f64 / runs as f64 / 1e6,
        d_nodes,
        d_cls
    );
}
