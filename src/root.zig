//! Standalone, zero-dependency Zig 0.16.0 E-Graph & Equality Saturation library.
//!
//! Designed for ML compilers (tensor graph fusion & measured kernel racing),
//! symbolic physics/CAS optimizers, and general compiler IRs.

pub const id = @import("id.zig");
pub const language = @import("language.zig");
pub const analysis = @import("analysis.zig");
pub const egraph = @import("egraph.zig");
pub const pattern = @import("pattern.zig");
pub const runner = @import("runner.zig");
pub const extract = @import("extract.zig");

pub const Id = id.Id;
pub const UnionFind = id.UnionFind;

pub const SmallIds = language.SmallIds;
pub const LanguageContext = language.LanguageContext;
pub const LanguageArrayContext = language.LanguageArrayContext;
pub const RecExpr = language.RecExpr;
pub const DagExpr = language.DagExpr;

pub const DidMerge = analysis.DidMerge;
pub const NoAnalysis = analysis.NoAnalysis;

pub const EGraph = egraph.EGraph;

pub const Var = pattern.Var;
pub const Subst = pattern.Subst;
pub const Match = pattern.Match;
pub const PatternNode = pattern.PatternNode;
pub const Pattern = pattern.Pattern;
pub const OwnedPattern = pattern.OwnedPattern;
pub const PatternBuilder = pattern.PatternBuilder;
pub const Rewrite = pattern.Rewrite;

pub const StopReason = runner.StopReason;
pub const BackoffConfig = runner.BackoffConfig;
pub const SchedulerConfig = runner.SchedulerConfig;
pub const RunnerConfig = runner.RunnerConfig;
pub const IterationStats = runner.IterationStats;
pub const RunReport = runner.RunReport;
pub const Runner = runner.Runner;

pub const ExtractError = extract.ExtractError;
pub const CostOps = extract.CostOps;
pub const AstSize = extract.AstSize;
pub const AstDepth = extract.AstDepth;
pub const MeasuredCost = extract.MeasuredCost;
pub const TreeExtractor = extract.TreeExtractor;
pub const DagExtractorConfig = extract.DagExtractorConfig;
pub const DagExtractor = extract.DagExtractor;

test {
    _ = @import("tests.zig");
}
