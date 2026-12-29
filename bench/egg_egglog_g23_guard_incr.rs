// Paired Rust companion benchmark for egraph G23 (v1.7.0):
//   - G23a (Rust egg 0.11.0 --release): ConditionalApplier guarded saturation
//     on identical 128-expression workload + `explain_equivalence` proof generation!
//   - G23c (Rust egglog 3.0.0 --release): Full re-materialization of the identical
//     100,419-row compiler database + 100 mutations (since egglog has no delta-snapshot persistence)!

use egg::{rewrite, Analysis, DidMerge, EGraph, Id, RecExpr, Rewrite, Runner, Subst, Var};
use egglog::EGraph as EgglogEGraph;
use std::time::Instant;

egg::define_language! {
    enum GuardLang {
        Num(i64),
        "/" = Div([Id; 2]),
        "vec" = VecLoad(Id),
        "tma" = TmaFast(Id),
        "+" = Add([Id; 2]),
    }
}

#[derive(Default)]
struct ConstAnalysis;

impl Analysis<GuardLang> for ConstAnalysis {
    type Data = Option<i64>;

    fn make(_egraph: &mut EGraph<GuardLang, Self>, enode: &GuardLang, _id: Id) -> Self::Data {
        match enode {
            GuardLang::Num(n) => Some(*n),
            _ => None,
        }
    }

    fn merge(&mut self, a: &mut Self::Data, b: Self::Data) -> DidMerge {
        match (*a, b) {
            (None, Some(v)) => {
                *a = Some(v);
                DidMerge(true, false)
            }
            _ => DidMerge(false, false),
        }
    }
}

fn is_non_zero(var: Var) -> impl Fn(&mut EGraph<GuardLang, ConstAnalysis>, Id, &Subst) -> bool {
    move |egraph, _, subst| matches!(egraph[subst[var]].data, Some(v) if v != 0)
}

fn is_align16(var: Var) -> impl Fn(&mut EGraph<GuardLang, ConstAnalysis>, Id, &Subst) -> bool {
    move |egraph, _, subst| matches!(egraph[subst[var]].data, Some(v) if v % 16 == 0)
}

fn bench_g23a_egg() {
    let runs = 20usize;
    let rules: Vec<Rewrite<GuardLang, ConstAnalysis>> = vec![
        rewrite!("div-self"; "(/ ?x ?x)" => "1" if is_non_zero("?x".parse().unwrap())),
        rewrite!("vec-tma"; "(vec ?x)" => "(tma ?x)" if is_align16("?x".parse().unwrap())),
        rewrite!("add-zero"; "(+ ?x 0)" => "?x"),
    ];

    let mut sat_ns: u128 = 0;
    let mut explain_ns: u128 = 0;
    let mut classes = 0usize;
    let mut nodes = 0usize;

    for _ in 0..runs {
        let mut egraph: EGraph<GuardLang, ConstAnalysis> =
            EGraph::default().with_explanations_enabled();
        let z = egraph.add(GuardLang::Num(0));
        let mut first_lhs: RecExpr<GuardLang> = "(/ (+ 16 0) 16)".parse().unwrap();
        let one_expr: RecExpr<GuardLang> = "1".parse().unwrap();
        let _ = egraph.add_expr(&one_expr);

        for i in 0..64i64 {
            let aligned_v = (i + 1) * 16;
            let bad_v = if i % 2 == 0 { 0 } else { i * 2 + 1 };
            let ca = egraph.add(GuardLang::Num(aligned_v));
            let cb = egraph.add(GuardLang::Num(bad_v));
            let ca_plus_0 = egraph.add(GuardLang::Add([ca, z]));
            let _da = egraph.add(GuardLang::Div([ca_plus_0, ca]));
            let _ = egraph.add(GuardLang::Div([cb, cb]));
            let _ = egraph.add(GuardLang::VecLoad(ca));
            let _ = egraph.add(GuardLang::VecLoad(cb));
        }
        egraph.rebuild();

        let t0 = Instant::now();
        let runner = Runner::default()
            .with_iter_limit(8)
            .with_egraph(egraph)
            .run(&rules);
        sat_ns += t0.elapsed().as_nanos();
        let mut eg = runner.egraph;
        classes = eg.number_of_classes();
        nodes = eg.total_size();

        let t1 = Instant::now();
        let _exp = eg.explain_equivalence(&first_lhs, &one_expr);
        explain_ns += t1.elapsed().as_nanos();
        let _ = &mut first_lhs;
    }

    let rf = runs as f64;
    println!(
        "Rust egg 0.11.0 G23a (128 exprs):          sat={:6.1} us  explain={:5.1} us  (classes={}, nodes={})",
        (sat_ns as f64) / rf / 1e3,
        (explain_ns as f64) / rf / 1e3,
        classes,
        nodes
    );
}

fn bench_g23c_egglog() {
    let mut prog = String::with_capacity(4 * 1024 * 1024);
    prog.push_str("(relation edge (i64 i64))\n");
    prog.push_str("(function cost (i64) i64 :merge (min old new))\n");
    for i in 0..50_209usize {
        use std::fmt::Write;
        let _ = writeln!(prog, "(edge {} {})", i, (i + 1) % 50_209);
        let _ = writeln!(prog, "(set (cost {}) {})", i, 1000 + (i % 500));
    }
    prog.push_str("(edge 0 50208)\n");
    // Plus 100 incremental mutations (no delta persistence in egglog -> full reload!)
    for k in 0..30usize {
        use std::fmt::Write;
        let _ = writeln!(prog, "(edge {} {})", 60_000 + 30 + k, 60_000 + 31 + k);
    }
    for k in 0..20usize {
        use std::fmt::Write;
        let _ = writeln!(prog, "(set (cost {}) 17)", k * 100);
    }

    let runs = 3usize;
    let mut total_ns: u128 = 0;
    for _ in 0..runs {
        let mut eg = EgglogEGraph::default();
        let cmds = eg.parser.get_program_from_string(None, &prog).unwrap();
        let t0 = Instant::now();
        eg.run_program(cmds).unwrap();
        total_ns += t0.elapsed().as_nanos();
    }
    println!(
        "Rust egglog 3.0.0 G23c (100k remat):       full_remat={:6.3} ms",
        (total_ns as f64) / (runs as f64) / 1e6
    );
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "all".to_string());
    match mode.as_str() {
        "egg" => bench_g23a_egg(),
        "egglog" => bench_g23c_egglog(),
        _ => {
            bench_g23a_egg();
            bench_g23c_egglog();
        }
    }
}
