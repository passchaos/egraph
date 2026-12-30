//! Paired unmodified Rust `egg 0.11.0` & `egglog 3.0.0` baselines for G29 (`v2.3.0`):
//!   - G29b: Identical 200,000-row `Sched(op_group, latency, align)` + 250-row `Allow(op_group)`
//!     range scan (`100 <= latency <= 200`) + semi-join (`Sched ⋉ Allow`) in Rust `egglog 3.0.0`!
//!   - G29c: Identical 200,000-row base + 16-session incremental append/update/delete log re-materialized
//!     and queried in Rust `egglog 3.0.0`!

use egglog::EGraph as EgglogGraph;
use std::time::Instant;

fn run_g29b_egglog_200k() {
    let num_rows: usize = 200_000;
    let num_groups: usize = 1_000;
    let per_group = num_rows / num_groups;
    let aligns: [i64; 8] = [64, 128, 256, 512, 1024, 4096, 16384, 65536];

    let mut prog = String::with_capacity(num_rows * 30);
    prog.push_str(
        "(relation Sched (i64 i64 i64))
         (relation Allow (i64))
         (relation RangeHit (i64 i64))
         (relation SemiHit (i64 i64))
        ",
    );
    for g in 0..num_groups {
        if (g & 3) == 0 {
            prog.push_str(&format!("(Allow {})\n", g));
        }
        for j in 0..per_group {
            let lat = 10 + ((g * 17 + j * 13) % 500);
            let aln = aligns[(g + j) & 7];
            prog.push_str(&format!("(Sched {} {} {})\n", g, lat, aln));
        }
    }
    prog.push_str(
        "(rule ((Sched ?g ?lat ?a) (>= ?lat 100) (<= ?lat 200)) ((RangeHit ?g ?lat)))
         (rule ((Sched ?g ?lat ?a) (Allow ?g)) ((SemiHit ?g ?lat)))
         (run 1)
        ",
    );

    let mut eg = EgglogGraph::default();
    let parsed = eg.parser.get_program_from_string(None, &prog).unwrap();
    let t0 = Instant::now();
    eg.run_program(parsed).unwrap();
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    println!(
        "  Rust egglog 3.0.0 G29b (200k-row Sched Range+SemiJoin, pre-parsed AST): {:.3} ms",
        ms
    );
}

fn run_g29c_egglog_16_sessions() {
    let num_rows: usize = 200_000;
    let num_groups: usize = 1_000;
    let per_group = num_rows / num_groups;
    let aligns: [i64; 8] = [64, 128, 256, 512, 1024, 4096, 16384, 65536];

    let mut prog = String::with_capacity((num_rows + 1024) * 32);
    prog.push_str(
        "(function Sched (i64 i64) i64 :merge (min old new))
         (relation RangeHit (i64 i64))
        ",
    );
    for g in 0..num_groups {
        for j in 0..per_group {
            let lat = 10 + ((g * 17 + j * 13) % 500);
            let aln = aligns[(g + j) & 7];
            prog.push_str(&format!("(set (Sched {} {}) {})\n", g, lat, aln));
        }
    }
    for d in 0..16usize {
        for j in 0..32usize {
            let g = d * 10 + (j % 10);
            let lat = 120 + (j * 3) % 70;
            prog.push_str(&format!("(set (Sched {} {}) 256)\n", g, lat));
        }
        for j in 0..8usize {
            let lat = 10 + ((d * 17 + j * 13) % 500);
            prog.push_str(&format!("(set (Sched {} {}) 64)\n", d, lat));
        }
        for j in 0..4usize {
            let g = 500 + d * 4 + j;
            let lat = 10 + ((g * 17) % 500);
            prog.push_str(&format!("(delete (Sched {} {}))\n", g, lat));
        }
    }
    prog.push_str(
        "(rule ((= ?a (Sched ?g ?lat)) (>= ?lat 100) (<= ?lat 200)) ((RangeHit ?g ?lat)))
         (run 1)
        ",
    );

    let mut eg = EgglogGraph::default();
    let parsed = eg.parser.get_program_from_string(None, &prog).unwrap();
    let t0 = Instant::now();
    eg.run_program(parsed).unwrap();
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    println!(
        "  Rust egglog 3.0.0 G29c (200k-row + 16-session log remat+query, pre-parsed AST): {:.3} ms",
        ms
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("all");
    match mode {
        "g29b" => run_g29b_egglog_200k(),
        "g29c" => run_g29c_egglog_16_sessions(),
        _ => {
            run_g29b_egglog_200k();
            run_g29c_egglog_16_sessions();
        }
    }
}
