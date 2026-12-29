//! Standalone, zero-dependency Zig 0.16.0 E-Graph & Equality Saturation library.
//!
//! Designed for ML compilers (tensor graph fusion & measured kernel racing),
//! symbolic physics/CAS optimizers, and general compiler IRs.

pub const id = @import("id.zig");
pub const language = @import("language.zig");
pub const analysis = @import("analysis.zig");
pub const egraph = @import("egraph.zig");
pub const explain = @import("explain.zig");
pub const machine = @import("machine.zig");
pub const pattern = @import("pattern.zig");
pub const runner = @import("runner.zig");
pub const guided = @import("guided.zig");
pub const DomainCostModel = guided.DomainCostModel;
pub const extract = @import("extract.zig");
pub const relational = @import("relational.zig");
pub const relational_dred = @import("relational_dred.zig");
pub const DRedMaintenance = relational_dred.DRedMaintenance;
pub const DRedConfig = relational_dred.DRedConfig;
pub const DRedStats = relational_dred.DRedStats;
pub const parallel = @import("parallel.zig");
pub const serialize = @import("serialize.zig");
pub const schedule = @import("schedule.zig");
pub const semi_naive = @import("semi_naive.zig");
pub const colored = @import("colored.zig");
pub const snapshot = @import("snapshot.zig");
pub const slotted = @import("slotted.zig");
pub const ac = @import("ac.zig");
pub const proof_cert = @import("proof_cert.zig");
pub const proof_verifier = @import("proof_verifier.zig");
pub const free_join = @import("free_join.zig");
pub const AcOpSpec = ac.AcOpSpec;
pub const AcRegistry = ac.AcRegistry;
pub const AcNode = ac.AcNode;
pub const AcEGraph = ac.AcEGraph;
pub const AcPatNode = ac.AcPatNode;
pub const AcPattern = ac.AcPattern;
pub const AcMatch = ac.AcMatch;
pub const AcRewrite = ac.AcRewrite;
pub const AcRunnerConfig = ac.AcRunnerConfig;
pub const AcRunReport = ac.AcRunReport;
pub const AcRunner = ac.AcRunner;
pub const AcDomainData = ac.AcDomainData;
pub const AcDomainHooks = ac.AcDomainHooks;
pub const AcExtractConfig = ac.AcExtractConfig;
pub const AcTableCost = ac.AcTableCost;
pub const AcExtractedNode = ac.AcExtractedNode;
pub const AcExtractResult = ac.AcExtractResult;
pub const extractAcOptimal = ac.extractAcOptimal;

pub const DagProofCert = proof_cert.DagProofCert;
pub const CertTerm = proof_cert.CertTerm;
pub const CertStep = proof_cert.CertStep;
pub const CertStepKind = proof_cert.CertStepKind;
pub const buildDagProofCert = proof_cert.buildDagProofCert;
pub const saveProofCert = proof_cert.saveProofCert;
pub const loadProofCert = proof_cert.loadProofCert;
pub const formatProofSExpr = proof_cert.formatProofSExpr;
pub const ProofDagBuilder = proof_cert.ProofDagBuilder;
pub const ExprTermNode = proof_cert.ExprTermNode;
pub const buildAcCanonProofCert = proof_cert.buildAcCanonProofCert;
pub const buildAlphaEquivProofCert = proof_cert.buildAlphaEquivProofCert;
pub const VerifierRuleSpec = proof_verifier.VerifierRuleSpec;
pub const verifyCert = proof_verifier.verifyCert;
pub const verifyProofBytes = proof_verifier.verifyProofBytes;

pub const CompiledBatch = free_join.CompiledBatch;
pub const BatchCompileStats = free_join.BatchCompileStats;
pub const compileBatch = free_join.compileBatch;
pub const executeBatch = free_join.executeBatch;
pub const executeBatchParallel = free_join.executeBatchParallel;
pub const runRulesBatchCompiled = free_join.runRulesBatchCompiled;
pub const intersectSortedSimd = free_join.intersectSortedSimd;
pub const intersectSortedSimdAlloc = free_join.intersectSortedSimdAlloc;
pub const intersectPairSimd = free_join.intersectPairSimd;
pub const sortedFindSimd = free_join.sortedFindSimd;
pub const PlanSummary = free_join.PlanSummary;
pub const planQueryOrder = free_join.planQueryOrder;
pub const slotted_relational = @import("slotted_relational.zig");
pub const SlottedRelationalView = slotted_relational.SlottedRelationalView;
pub const dsl = @import("cli_dsl.zig");
pub const treewidth = @import("treewidth.zig");
pub const optimal_extract = @import("optimal_extract.zig");
pub const stream_extract = @import("stream_extract.zig");
pub const StreamConfig = stream_extract.StreamConfig;
pub const StreamParetoPoint = stream_extract.StreamParetoPoint;
pub const ConcurrentPeakMemoryDagExtractor = stream_extract.ConcurrentPeakMemoryDagExtractor;
pub const extractConcurrentPeakMemoryOptimal = stream_extract.extractConcurrentPeakMemoryOptimal;
pub const verifyStreamSchedule = stream_extract.verifyStreamSchedule;
pub const c_abi = @import("c_abi.zig");

pub const Justification = explain.Justification;
pub const ProofError = explain.ProofError;
pub const ProofCertificate = explain.ProofCertificate;
pub const ProofStep = explain.ProofStep;
pub const Explanation = explain.Explanation;
pub const ExplanationForest = explain.ExplanationForest;
pub const CompiledProgram = machine.CompiledProgram;
pub const CompactMatchBuf = machine.CompactMatchBuf;

pub const Id = id.Id;
pub const UnionFind = id.UnionFind;

pub const SmallIds = language.SmallIds;
pub const LanguageContext = language.LanguageContext;
pub const LanguageArrayContext = language.LanguageArrayContext;
pub const RecExpr = language.RecExpr;
pub const DagExpr = language.DagExpr;

pub const DidMerge = analysis.DidMerge;
pub const NoAnalysis = analysis.NoAnalysis;
pub const KnownSign = analysis.KnownSign;
pub const I64Interval = analysis.I64Interval;
pub const F64FiniteRange = analysis.F64FiniteRange;
pub const IntervalData = analysis.IntervalData;
pub const ProductAnalysis = analysis.ProductAnalysis;
pub const IntervalAnalysis = analysis.IntervalAnalysis;
pub const ConditionalPredicates = analysis.ConditionalPredicates;

pub const EGraph = egraph.EGraph;

pub const Var = pattern.Var;
pub const Subst = pattern.Subst;
pub const Match = pattern.Match;
pub const PatternNode = pattern.PatternNode;
pub const Pattern = pattern.Pattern;
pub const OwnedPattern = pattern.OwnedPattern;
pub const PatternBuilder = pattern.PatternBuilder;
pub const Rewrite = pattern.Rewrite;
pub const MultiPattern = pattern.MultiPattern;
pub const MultiRewrite = pattern.MultiRewrite;

pub const StopReason = runner.StopReason;
pub const BackoffConfig = runner.BackoffConfig;
pub const SchedulerConfig = runner.SchedulerConfig;
pub const RunnerConfig = runner.RunnerConfig;
pub const IterationStats = runner.IterationStats;
pub const RunReport = runner.RunReport;
pub const Runner = runner.Runner;
pub const ParallelDeltaRunner = runner.ParallelDeltaRunner;
pub const GuidedConfig = runner.GuidedConfig;
pub const GuidedRunReport = runner.GuidedRunReport;
pub const GuidedRunner = runner.GuidedRunner;
pub const RulesetId = schedule.RulesetId;
pub const Schedule = schedule.Schedule;
pub const GuidedRuleBudget = schedule.GuidedRuleBudget;

pub const ExtractError = extract.ExtractError;
pub const CostOps = extract.CostOps;
pub const AstSize = extract.AstSize;
pub const AstDepth = extract.AstDepth;
pub const MeasuredCost = extract.MeasuredCost;
pub const TreeExtractor = extract.TreeExtractor;
pub const DagExtractorConfig = extract.DagExtractorConfig;
pub const DagExtractor = extract.DagExtractor;
pub const OptimalDagExtractorConfig = extract.OptimalDagExtractorConfig;
pub const OptimalDagExtractor = extract.OptimalDagExtractor;
pub const extractMultiRootOptimal = extract.extractMultiRootOptimal;
pub const ResourceBudget = extract.ResourceBudget;
pub const ConstrainedExtractError = extract.ConstrainedExtractError;
pub const ConstrainedDagExtractor = extract.ConstrainedDagExtractor;
pub const extractConstrainedOptimal = extract.extractConstrainedOptimal;
pub const MultiResourceBudget = extract.MultiResourceBudget;
pub const MultiBudgetDagExtractor = extract.MultiBudgetDagExtractor;
pub const extractMultiBudgetOptimal = extract.extractMultiBudgetOptimal;
pub const TreewidthConfig = treewidth.TreewidthConfig;
pub const TreewidthError = treewidth.TreewidthError;
pub const TreewidthDagExtractor = treewidth.TreewidthDagExtractor;
pub const extractTreewidthOptimal = treewidth.extractTreewidthOptimal;
pub const extractTreewidthOptimalParallel = treewidth.extractTreewidthOptimalParallel;
pub const extractOptimalAuto = treewidth.extractOptimalAuto;
pub const PeakMemoryConfig = optimal_extract.PeakMemoryConfig;
pub const PeakExtractError = optimal_extract.PeakExtractError;
pub const PeakMemoryDagExtractor = optimal_extract.PeakMemoryDagExtractor;
pub const extractPeakMemoryOptimal = optimal_extract.extractPeakMemoryOptimal;
pub const verifyPeakSchedule = optimal_extract.verifyPeakSchedule;
pub const verifyPeakScheduleWithAliases = optimal_extract.verifyPeakScheduleWithAliases;

pub const DeltaNodeTracker = semi_naive.DeltaNodeTracker;
pub const DeltaPartition = semi_naive.DeltaPartition;
pub const DeltaPlan = semi_naive.DeltaPlan;
pub const TrieCacheKey = semi_naive.TrieCacheKey;
pub const TrieCache = semi_naive.TrieCache;

pub const ColorId = colored.ColorId;
pub const Assumption = colored.Assumption;
pub const ColoredEGraph = colored.ColoredEGraph;

pub const SnapshotError = snapshot.SnapshotError;
pub const SnapshotHeader = snapshot.SnapshotHeader;
pub const SlottedSnapshotHeader = snapshot.SlottedSnapshotHeader;
pub const AnySnapshotHeader = snapshot.AnySnapshotHeader;
pub const verifySnapshot = snapshot.verifySnapshot;
pub const verifySlottedSnapshot = snapshot.verifySlottedSnapshot;
pub const verifyAnySnapshot = snapshot.verifyAnySnapshot;
pub const saveSnapshot = snapshot.saveSnapshot;
pub const loadSnapshot = snapshot.loadSnapshot;
pub const saveSlottedSnapshot = snapshot.saveSlottedSnapshot;
pub const loadSlottedSnapshot = snapshot.loadSlottedSnapshot;

pub const Slot = slotted.Slot;
pub const SlotMap = slotted.SlotMap;
pub const AppliedId = slotted.AppliedId;
pub const SlottedNode = slotted.SlottedNode;
pub const SlottedEGraph = slotted.SlottedEGraph;
pub const SlottedRewrite = slotted.SlottedRewrite;
pub const SlottedRunnerConfig = slotted.SlottedRunnerConfig;
pub const SlottedRunReport = slotted.SlottedRunReport;
pub const SlottedRunner = slotted.SlottedRunner;
pub const SlottedDeltaPlan = slotted.SlottedDeltaPlan;
pub const SlottedDeltaTracker = slotted.SlottedDeltaTracker;

test {
    _ = @import("tests.zig");
    _ = @import("tests_g15.zig");
    _ = @import("tests_dred.zig");
    _ = @import("tests_slotted_delta.zig");
    _ = @import("tests_stream.zig");
    _ = @import("tests_ac.zig");
    _ = @import("tests_g16.zig");
    _ = @import("tests_g17.zig");
    _ = @import("tests_g18.zig");
    _ = @import("tests_g19.zig");
}
