//! Entropy-gated speculative tree verification planner & exact lossless verifier.
//!
//! Works natively with `llama.cpp`'s coupled-sequence unified KV cache (`kv_unified = true`,
//! `n_seq_max = SPEC_TREE_MAX_LEAVES`) across CUDA, Vulkan, Metal, and CPU.
//!
//! Every tree node carries the list of leaf sequence IDs in its subtree:
//! - Root (`batch_row = 0`, `pos = pos0`) carries `[0..n_leaves]`
//! - Tree node `i` (`batch_row = i + 1`, `pos = pos0 + node.depth`) carries all leaf IDs
//!   reachable from `i`
//! - Leaf `0` is always the leftmost (greedy) path so greedy matches stay on sequence `0`.

use llama_cpp_2::speculative::TreeDraftNode;
use llama_cpp_2::token::LlamaToken;

/// Maximum leaf sequences allocated in a unified KV cache for tree verification.
pub(crate) const SPEC_TREE_MAX_LEAVES: u32 = 4;

/// Default entropy threshold at depth 0: branch top-2 only when draft top-1 probability < 0.80.
pub(crate) const SPEC_TREE_BRANCH_P_THRESH: f32 = 0.80;

/// Minimum probability for a sibling branch #2 at depth 0 (avoids wasting verify budget on noise).
pub(crate) const SPEC_TREE_MIN_BRANCH_P: f32 = 0.08;

/// Hardware-aware tree node & leaf budget `(max_nodes, max_leaves)`.
///
/// - Depth `< 2` or `>= 6` stays pure linear (`max_leaves = 1`, `max_nodes = depth_guess`):
///   when `DraftDepth` has already climbed to `>= 6`, acceptance is `>85%` (code/JSON) so
///   linear drafting has zero wasted width and never truncates deep chains.
/// - Dense discrete GPUs stay memory-bandwidth-bound up to ~12 tokens -> up to 4 leaves, 6..11 nodes.
/// - Integrated GPUs / CPUs scale compute with verify batch size -> compact 2-leaf asymmetric tree
///   (`depth=2 -> 4 nodes`, `depth=3 -> 5 nodes [3+2]`, `depth=4..5 -> 6 nodes`), keeping step time
///   within ~5-8% of linear while capturing 100% of depth-0 sibling rescues (`branch_saves`).
/// - Sparse MoEs multiply active experts with verify tokens -> tight 2 leaves, 3..5 nodes.
pub(crate) fn tree_spec_budget(
    is_moe: bool,
    is_integrated: bool,
    is_cpu: bool,
    depth_guess: usize,
) -> (usize, usize) {
    if depth_guess < 2 || depth_guess >= 6 {
        return (depth_guess, 1);
    }
    if is_moe {
        let max_nodes = depth_guess.saturating_add(1).clamp(3, 5).max(depth_guess);
        (max_nodes, 2)
    } else if is_integrated || is_cpu {
        let max_nodes = depth_guess.saturating_add(2).min(6).max(depth_guess);
        (max_nodes, 2)
    } else {
        let max_nodes = depth_guess.saturating_add(5).clamp(6, 11).max(depth_guess);
        (max_nodes, SPEC_TREE_MAX_LEAVES as usize)
    }
}

/// Effective depth-0 branching probability threshold (`GREENCUBE_SPEC_TREE_THRESH`, default 0.80).
pub(crate) fn spec_tree_branch_thresh() -> f32 {
    std::env::var("GREENCUBE_SPEC_TREE_THRESH")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0)
        .unwrap_or(SPEC_TREE_BRANCH_P_THRESH)
}

/// Effective depth-0 minimum sibling probability (`GREENCUBE_SPEC_TREE_MIN_P`, default 0.08).
pub(crate) fn spec_tree_min_branch_p() -> f32 {
    std::env::var("GREENCUBE_SPEC_TREE_MIN_P")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0)
        .unwrap_or(SPEC_TREE_MIN_BRANCH_P)
}

/// Optional cap on leaf count (`GREENCUBE_SPEC_TREE_MAX_LEAVES`, e.g. `2` for ultra-tight budgets).
pub(crate) fn spec_tree_max_leaves_override() -> Option<usize> {
    std::env::var("GREENCUBE_SPEC_TREE_MAX_LEAVES")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| (1..=SPEC_TREE_MAX_LEAVES as usize).contains(&v))
}

/// Whether entropy-gated speculative tree verification is enabled (`GREENCUBE_SPEC_TREE=0|1`).
pub(crate) fn spec_tree_enabled() -> bool {
    match std::env::var("GREENCUBE_SPEC_TREE") {
        Ok(raw) => !matches!(raw.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false"),
        Err(_) => true,
    }
}

/// Batch layout computed from a drafted tree for single-pass coupled-sequence verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TreeVerifyPlan {
    /// Total distinct leaves (`1..=SPEC_TREE_MAX_LEAVES`). `1` means the tree stayed linear.
    pub n_leaves: usize,
    /// Sequence IDs for root (`batch_row = 0`): `[0, 1, ..., n_leaves - 1]`.
    pub root_seqs: Vec<i32>,
    /// Sequence IDs for each tree node `i` (`batch_row = i + 1`).
    pub node_seqs: Vec<Vec<i32>>,
    /// Direct children of root (`parent_idx == -1`), stored as node indices `0..nodes.len()`.
    pub root_children: Vec<usize>,
    /// Direct children of each node `i`, stored as node indices `0..nodes.len()`.
    pub children: Vec<Vec<usize>>,
}

impl TreeVerifyPlan {
    /// Build a coupled-sequence batch plan from `nodes` (which must be in topological parent-before-child order).
    pub(crate) fn build(nodes: &[TreeDraftNode]) -> Self {
        let n = nodes.len();
        let mut root_children = Vec::new();
        let mut children = vec![Vec::new(); n];
        for (i, node) in nodes.iter().enumerate() {
            if node.parent_idx < 0 {
                root_children.push(i);
            } else if let Some(slot) = children.get_mut(node.parent_idx as usize) {
                slot.push(i);
            }
        }

        // Assign leaf IDs in DFS order so leaf 0 is always the leftmost (greedy) branch.
        let mut node_seqs = vec![Vec::new(); n];
        let mut next_leaf: i32 = 0;

        fn dfs_assign(
            u: usize,
            children: &[Vec<usize>],
            node_seqs: &mut [Vec<i32>],
            next_leaf: &mut i32,
        ) {
            if children[u].is_empty() {
                let leaf = *next_leaf;
                *next_leaf += 1;
                node_seqs[u].push(leaf);
                return;
            }
            for &c in &children[u] {
                dfs_assign(c, children, node_seqs, next_leaf);
                let child_seqs = node_seqs[c].clone();
                node_seqs[u].extend(child_seqs);
            }
        }

        for &rc in &root_children {
            dfs_assign(rc, &children, &mut node_seqs, &mut next_leaf);
        }

        let n_leaves = (next_leaf as usize).max(1);
        let root_seqs: Vec<i32> = (0..n_leaves as i32).collect();

        Self {
            n_leaves,
            root_seqs,
            node_seqs,
            root_children,
            children,
        }
    }
}

/// Outcome of walking the target-verified speculative tree from root.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TreeVerifyOutcome {
    /// Draft tokens accepted along the winning path (in generation order).
    pub accepted: Vec<LlamaToken>,
    /// Exact batch row (`0` = root, `node_idx + 1` = deepest accepted node) whose hidden state
    /// must seed the next draft step (`mtp.sync_row(winning_batch_row)`).
    pub winning_batch_row: i32,
    /// Sequence ID to keep via `seq_keep(winning_seq)` (always `0` when staying on greedy path).
    pub winning_seq: i32,
    /// Bonus token sampled from `winning_batch_row` (next token to emit after `accepted`).
    pub bonus_token: LlamaToken,
    /// Number of accepted tokens rescued by taking a non-greedy sibling branch (child index > 0).
    pub branch_saves: usize,
}

/// Exact lossless tree walk: at each verified node, calls `sample_row(batch_row)` once and
/// descends into whichever child matches the target's sampled token (if any).
pub(crate) fn walk_verified_tree<F>(
    nodes: &[TreeDraftNode],
    plan: &TreeVerifyPlan,
    max_accept: usize,
    mut sample_row: F,
) -> TreeVerifyOutcome
where
    F: FnMut(i32) -> LlamaToken,
{
    let mut cur_node: Option<usize> = None; // None => root (batch_row = 0)
    let mut cur_batch_row: i32 = 0;
    let mut accepted = Vec::new();
    let mut branch_saves = 0usize;

    loop {
        let verified = sample_row(cur_batch_row);
        if accepted.len() >= max_accept {
            let winning_seq = cur_node
                .and_then(|u| plan.node_seqs[u].first().copied())
                .unwrap_or(0);
            return TreeVerifyOutcome {
                accepted,
                winning_batch_row: cur_batch_row,
                winning_seq,
                bonus_token: verified,
                branch_saves,
            };
        }

        let child_list = match cur_node {
            None => &plan.root_children,
            Some(u) => &plan.children[u],
        };
        if let Some((pos_in_siblings, &matched_idx)) = child_list
            .iter()
            .enumerate()
            .find(|(_, &c)| nodes[c].token == verified)
        {
            accepted.push(verified);
            if pos_in_siblings > 0 {
                branch_saves += 1;
            }
            cur_node = Some(matched_idx);
            cur_batch_row = (matched_idx + 1) as i32;
        } else {
            let winning_seq = cur_node
                .and_then(|u| plan.node_seqs[u].first().copied())
                .unwrap_or(0);
            return TreeVerifyOutcome {
                accepted,
                winning_batch_row: cur_batch_row,
                winning_seq,
                bonus_token: verified,
                branch_saves,
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(tok: i32, parent: i32, depth: i32, prob: f32) -> TreeDraftNode {
        TreeDraftNode {
            token: LlamaToken(tok),
            parent_idx: parent,
            depth,
            prob,
        }
    }

    #[test]
    fn linear_chain_collapses_to_single_leaf() {
        let nodes = vec![
            node(10, -1, 1, 0.95),
            node(20, 0, 2, 0.92),
            node(30, 1, 3, 0.91),
        ];
        let plan = TreeVerifyPlan::build(&nodes);
        assert_eq!(plan.n_leaves, 1);
        assert_eq!(plan.root_seqs, vec![0]);
        assert_eq!(plan.node_seqs, vec![vec![0], vec![0], vec![0]]);
    }

    #[test]
    fn binary_tree_assigns_coupled_leaf_seqs_and_rescues_non_greedy_branch() {
        // Root (-1) -> A (0, tok=10) -> A1 (2, tok=101), A2 (3, tok=102)
        //           -> B (1, tok=20) -> B1 (4, tok=201) -> B1a (5, tok=202)
        let nodes = vec![
            node(10, -1, 1, 0.55), // idx 0, batch_row 1
            node(20, -1, 1, 0.35), // idx 1, batch_row 2
            node(101, 0, 2, 0.60), // idx 2, batch_row 3
            node(102, 0, 2, 0.30), // idx 3, batch_row 4
            node(201, 1, 2, 0.80), // idx 4, batch_row 5
            node(202, 4, 3, 0.85), // idx 5, batch_row 6
        ];
        let plan = TreeVerifyPlan::build(&nodes);
        assert_eq!(plan.n_leaves, 3);
        assert_eq!(plan.root_seqs, vec![0, 1, 2]);
        assert_eq!(plan.node_seqs[0], vec![0, 1]); // A covers leaves 0, 1
        assert_eq!(plan.node_seqs[1], vec![2]);    // B covers leaf 2
        assert_eq!(plan.node_seqs[2], vec![0]);
        assert_eq!(plan.node_seqs[3], vec![1]);
        assert_eq!(plan.node_seqs[4], vec![2]);
        assert_eq!(plan.node_seqs[5], vec![2]);

        // Target disagrees with greedy A (10), picks sibling B (20), then accepts B1 (201) & B1a (202),
        // then samples bonus token 999! Linear speculation would have accepted 0 tokens; tree accepts 3!
        let outcome = walk_verified_tree(&nodes, &plan, 10, |row| match row {
            0 => LlamaToken(20),  // matches B (idx 1 -> batch_row 2)
            2 => LlamaToken(201), // matches B1 (idx 4 -> batch_row 5)
            5 => LlamaToken(202), // matches B1a (idx 5 -> batch_row 6)
            6 => LlamaToken(999), // bonus token!
            other => panic!("unexpected sampled row {other}"),
        });
        assert_eq!(outcome.accepted, vec![LlamaToken(20), LlamaToken(201), LlamaToken(202)]);
        assert_eq!(outcome.winning_batch_row, 6);
        assert_eq!(outcome.winning_seq, 2);
        assert_eq!(outcome.bonus_token, LlamaToken(999));
        assert_eq!(outcome.branch_saves, 1);
    }

    #[test]
    fn root_miss_keeps_seq_zero_and_returns_bonus_token() {
        let nodes = vec![node(10, -1, 1, 0.55), node(20, -1, 1, 0.35)];
        let plan = TreeVerifyPlan::build(&nodes);
        let outcome = walk_verified_tree(&nodes, &plan, 10, |row| {
            assert_eq!(row, 0);
            LlamaToken(77)
        });
        assert!(outcome.accepted.is_empty());
        assert_eq!(outcome.winning_batch_row, 0);
        assert_eq!(outcome.winning_seq, 0);
        assert_eq!(outcome.bonus_token, LlamaToken(77));
        assert_eq!(outcome.branch_saves, 0);
    }

    #[test]
    fn hardware_tree_budgets_respect_gpu_igpu_and_moe_physics() {
        assert_eq!(tree_spec_budget(false, false, false, 4), (9, 4));
        assert_eq!(tree_spec_budget(false, true, false, 2), (4, 2));
        assert_eq!(tree_spec_budget(false, true, false, 3), (5, 2));
        assert_eq!(tree_spec_budget(true, false, false, 3), (4, 2));
        assert_eq!(tree_spec_budget(false, false, false, 1), (1, 1));
        assert_eq!(tree_spec_budget(false, true, false, 8), (8, 1));
    }
}
