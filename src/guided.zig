//! Composable, live-analysis-aware GuidedRunner cost/feasibility plugins.
//! Optional hooks are eliminated at comptime for existing CostFn implementations.
const Id = @import("id.zig").Id;
const EGraph = @import("egraph.zig").EGraph;
const pattern = @import("pattern.zig");

pub inline fn permitsRewrite(comptime CF: type, cf: *const CF, graph: anytype, rule_index: usize, match: anytype) bool {
    return if (@hasDecl(CF, "allowRewrite")) cf.allowRewrite(graph, rule_index, match) else true;
}
pub inline fn analyzedCostForClass(comptime CF: type, cf: *const CF, graph: anytype, class_id: Id, node: anytype) CF.Cost {
    return if (@hasDecl(CF, "analyzedNodeCost")) cf.analyzedNodeCost(graph, class_id, node) else cf.nodeCost(node);
}

/// Wraps a normal CostFn without changing Tree/Dag extractor compatibility.
/// GuidedRunner additionally evaluates the optional policy against CURRENT
/// canonical class data immediately before instantiating each matched rewrite.
pub fn DomainCostModel(comptime Language: type, comptime Analysis: type, comptime BaseCost: type) type {
    return struct {
        const Self = @This();
        const EG = EGraph(Language, Analysis);
        const Match = pattern.Match;
        pub const Cost = BaseCost.Cost;
        pub const Policy = struct {
            context: ?*const anyopaque = null,
            allow: ?*const fn (?*const anyopaque, *const EG, usize, *const Match) bool = null,
            cost: ?*const fn (?*const anyopaque, *const EG, Id, *const Language) Cost = null,
        };
        base: *const BaseCost,
        policy: Policy = .{},
        pub fn init(base: *const BaseCost, policy: Policy) Self {
            return .{ .base = base, .policy = policy };
        }
        pub fn nodeCost(self: *const Self, node: *const Language) Cost {
            return self.base.nodeCost(node);
        }
        pub fn analyzedNodeCost(self: *const Self, graph: *const EG, class_id: Id, node: *const Language) Cost {
            if (self.policy.cost) |evaluate| return evaluate(self.policy.context, graph, class_id, node);
            return analyzedCostForClass(BaseCost, self.base, graph, class_id, node);
        }
        pub fn allowRewrite(self: *const Self, graph: *const EG, rule_index: usize, match: *const Match) bool {
            if (!permitsRewrite(BaseCost, self.base, graph, rule_index, match)) return false;
            return if (self.policy.allow) |evaluate| evaluate(self.policy.context, graph, rule_index, match) else true;
        }
    };
}
