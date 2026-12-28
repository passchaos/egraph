//! Composable declarative rule-schedule combinators (matching `egglog`'s
//! `run-schedule`: `run_ruleset`, `seq`, `repeat`, `saturate`) shared across
//! both `Runner` and `relational.Database`.
//!
//! Zero allocations required to construct schedules — all combinators are
//! comptime-friendly value types!

/// Dense index identifying a ruleset passed to `runSchedule`.
pub const RulesetId = enum(u32) {
    _,

    pub inline fn fromIndex(idx: usize) RulesetId {
        return @enumFromInt(@as(u32, @intCast(idx)));
    }

    pub inline fn index(self: RulesetId) usize {
        return @intCast(@intFromEnum(self));
    }
};

/// Declarative, composable saturation schedule combinator:
/// - `.run_ruleset`: execute one iteration of `RulesetId`
/// - `.seq`: execute child schedules sequentially in order
/// - `.repeat`: execute `body` up to `count` times
/// - `.saturate`: repeat `body` until a full execution produces zero changes (fixpoint)
///
/// Example:
/// ```zig
/// const alg = Schedule.run(.fromIndex(0));
/// const fuse = Schedule.run(.fromIndex(1));
/// const cse = Schedule.run(.fromIndex(2));
/// const plan = Schedule.sequence(&.{
///     Schedule.saturateBody(&alg),
///     Schedule.repeatN(2, &fuse),
///     Schedule.saturateBody(&cse),
/// });
/// ```
pub const Schedule = union(enum) {
    run_ruleset: RulesetId,
    seq: []const Schedule,
    repeat: struct {
        count: usize,
        body: *const Schedule,
    },
    saturate: *const Schedule,

    pub inline fn run(ruleset: RulesetId) Schedule {
        return .{ .run_ruleset = ruleset };
    }

    pub inline fn sequence(steps: []const Schedule) Schedule {
        return .{ .seq = steps };
    }

    pub inline fn repeatN(count: usize, body: *const Schedule) Schedule {
        return .{ .repeat = .{ .count = count, .body = body } };
    }

    pub inline fn saturateBody(body: *const Schedule) Schedule {
        return .{ .saturate = body };
    }
};
