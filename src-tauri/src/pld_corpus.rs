//! Universal Zero-RAM Prompt Lookup 2.0 (`PLD 2.0`):
//!   1. Entropy/unanimity-gated 3-gram lookup on the current turn (`table3`) —
//!      rejects ambiguous English stop-word 3-grams while accelerating repeated
//!      code/JSON/identifier 3-grams (`self.`, `": "`, function/variable names).
//!   2. Persistent per-model cross-turn session corpus (`SessionCorpus`, 64K-token
//!      bounded buffer, ~256 KB RAM) — strict 5..8-gram lookup across earlier turns
//!      with `TURN_SEP` sentinels so matches never bridge unrelated turns.
//!
//! 100% lossless (every drafted token is verified by the target model) and works on
//! EVERY model in GreenCube without requiring any external neural draft model.

use std::collections::HashMap;
use llama_cpp_2::token::LlamaToken;

/// Sentinel token ID inserted between ingested turns so n-grams never span turn boundaries.
const TURN_SEP: i32 = i32::MIN;

/// Maximum tokens retained in the persistent per-model session corpus (~256 KB RAM).
const SESSION_CORPUS_MAX_TOKENS: usize = 65_536;

/// Runtime toggle for PLD 2.0 (`GREENCUBE_PLD2=0|1`, default `1`).
pub(crate) fn pld2_enabled() -> bool {
    match std::env::var("GREENCUBE_PLD2") {
        Ok(raw) => !matches!(raw.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false"),
        Err(_) => true,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PldDraftSource {
    Turn4Gram,
    TurnUnanimous3Gram,
    TurnUnique3Gram,
    Session5Gram,
}

#[inline]
fn hash3(a: i32, b: i32, c: i32) -> u64 {
    let mut h = (a as u32 as u64) | ((b as u32 as u64) << 32);
    h = h.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h ^= (c as u32 as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

#[inline]
fn hash4(a: i32, b: i32, c: i32, d: i32) -> u64 {
    let mut h = (a as u32 as u64) | ((b as u32 as u64) << 32);
    h = h.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h ^= (c as u32 as u64) | ((d as u32 as u64) << 32);
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^ (h >> 31)
}

#[inline]
fn push_ring4(slot: &mut [u32; 4], pos: u32) {
    if slot[0] != pos {
        slot[3] = slot[2];
        slot[2] = slot[1];
        slot[1] = slot[0];
        slot[0] = pos;
    }
}

/// Persistent per-model cross-turn token corpus (bounded 64K tokens, strict 5..8-gram lookup).
pub(crate) struct SessionCorpus {
    model_key: usize,
    tokens: Vec<i32>,
    table4: HashMap<u64, [u32; 4]>,
}

impl SessionCorpus {
    pub(crate) fn new(model_key: usize) -> Self {
        Self {
            model_key,
            tokens: Vec::with_capacity(4096),
            table4: HashMap::with_capacity(4096),
        }
    }

    pub(crate) fn model_key(&self) -> usize {
        self.model_key
    }

    fn index_range(&mut self, start_idx: usize) {
        let len = self.tokens.len().min(u32::MAX as usize);
        let start = start_idx.max(3);
        for end in start..len {
            let a = self.tokens[end - 3];
            let b = self.tokens[end - 2];
            let c = self.tokens[end - 1];
            let d = self.tokens[end];
            if a == TURN_SEP || b == TURN_SEP || c == TURN_SEP || d == TURN_SEP {
                continue;
            }
            let h = hash4(a, b, c, d);
            let slot = self.table4.entry(h).or_insert([u32::MAX; 4]);
            push_ring4(slot, end as u32);
        }
    }

    /// Append a completed turn's token stream to the session corpus (separated by `TURN_SEP`).
    pub(crate) fn ingest(&mut self, turn_tokens: &[LlamaToken]) {
        if turn_tokens.len() < 8 {
            return;
        }
        // Only keep the most recent 16K tokens of a single massive prompt to preserve ring diversity.
        let slice = if turn_tokens.len() > 16_384 {
            &turn_tokens[turn_tokens.len() - 16_384..]
        } else {
            turn_tokens
        };
        if !self.tokens.is_empty() && *self.tokens.last().unwrap() != TURN_SEP {
            self.tokens.push(TURN_SEP);
        }
        let prev_len = self.tokens.len();
        self.tokens.extend(slice.iter().map(|t| t.0));

        if self.tokens.len() > SESSION_CORPUS_MAX_TOKENS {
            let drop_n = self.tokens.len() - (SESSION_CORPUS_MAX_TOKENS / 2);
            self.tokens.drain(..drop_n);
            self.table4.clear();
            self.index_range(3);
        } else {
            self.index_range(prev_len);
        }
    }

    /// Strict 5..8-gram lookup against earlier turns in this model's session.
    pub(crate) fn draft_5gram(
        &self,
        history: &[LlamaToken],
        last_token: LlamaToken,
        max_draft: usize,
    ) -> Vec<LlamaToken> {
        const MIN_N: usize = 5;
        const MAX_N: usize = 8;
        if max_draft == 0 || history.len() < MIN_N - 1 || self.tokens.len() < MIN_N + 1 {
            return Vec::new();
        }
        let hlen = history.len();
        let h = hash4(
            history[hlen - 3].0,
            history[hlen - 2].0,
            history[hlen - 1].0,
            last_token.0,
        );
        let Some(&candidates) = self.table4.get(&h) else {
            return Vec::new();
        };
        let upper_n = MAX_N.min(hlen + 1);
        for n in (MIN_N..=upper_n).rev() {
            let prefix_len = n - 1;
            let tail_prefix = &history[hlen - prefix_len..];
            for &raw_end in &candidates {
                if raw_end == u32::MAX {
                    break;
                }
                let end = raw_end as usize;
                if end < prefix_len || end + 1 >= self.tokens.len() {
                    continue;
                }
                if self.tokens[end] != last_token.0 {
                    continue;
                }
                let mut matched = true;
                for k in 0..prefix_len {
                    if self.tokens[end - prefix_len + k] != tail_prefix[k].0 {
                        matched = false;
                        break;
                    }
                }
                if matched {
                    let start = end + 1;
                    let mut out = Vec::with_capacity(max_draft);
                    for &tok_id in &self.tokens[start..(start + max_draft).min(self.tokens.len())] {
                        if tok_id == TURN_SEP {
                            break;
                        }
                        out.push(LlamaToken(tok_id));
                    }
                    if !out.is_empty() {
                        return out;
                    }
                }
            }
        }
        Vec::new()
    }
}

/// Per-turn unanimity-gated 3-gram index paired with live unique-3-gram acceptance tracking.
pub(crate) struct Turn3GramIndex {
    table3: HashMap<u64, [u32; 4]>,
    indexed_len: usize,
    unique_drafted: usize,
    unique_accepted: usize,
}

impl Turn3GramIndex {
    pub(crate) fn new(capacity_hint: usize) -> Self {
        Self {
            table3: HashMap::with_capacity(capacity_hint.min(65_536)),
            indexed_len: 0,
            unique_drafted: 0,
            unique_accepted: 0,
        }
    }

    fn sync(&mut self, history: &[LlamaToken]) {
        if history.len() < self.indexed_len {
            self.table3.clear();
            self.indexed_len = 0;
        }
        let start = self.indexed_len.max(2);
        let limit = history.len().min(u32::MAX as usize);
        for end in start..limit {
            let h = hash3(history[end - 2].0, history[end - 1].0, history[end].0);
            let slot = self.table3.entry(h).or_insert([u32::MAX; 4]);
            push_ring4(slot, end as u32);
        }
        self.indexed_len = limit;
    }

    /// Record outcome of a `TurnUnique3Gram` draft so low-acceptance prose auto-mutes unique 3-grams.
    pub(crate) fn observe_unique_outcome(&mut self, drafted: usize, accepted: usize) {
        self.unique_drafted += drafted;
        self.unique_accepted += accepted;
    }

    fn allow_unique_3gram(&self) -> bool {
        // After 12 drafted tokens (~4 unique-3-gram attempts), require >= 35% acceptance.
        self.unique_drafted < 12 || (self.unique_accepted * 100 >= self.unique_drafted * 35)
    }

    /// Query unanimous or unique 3-gram match in `history`.
    /// - Ambiguous 3-grams (>= 2 matches with disagreeing next token) are REJECTED (returns empty).
    /// - Unanimous repeated 3-grams (>= 2 matches, all followed by the SAME next token) draft up to `max_draft.min(8)`.
    /// - Unique single-occurrence 3-grams draft a compact `max_draft.min(3)` tokens while live acceptance >= 35%.
    pub(crate) fn draft_unanimous_or_unique(
        &mut self,
        history: &[LlamaToken],
        last_token: LlamaToken,
        max_draft: usize,
        allow_unique: bool,
    ) -> Option<(Vec<LlamaToken>, PldDraftSource)> {
        if max_draft == 0 || history.len() < 3 {
            return None;
        }
        self.sync(history);
        let len = history.len();
        let p0 = history[len - 2];
        let p1 = history[len - 1];
        let h = hash3(p0.0, p1.0, last_token.0);
        let &candidates = self.table3.get(&h)?;

        let mut hits = 0usize;
        let mut most_recent_end = 0usize;
        let mut consensus_next: Option<LlamaToken> = None;
        for &raw_end in &candidates {
            if raw_end == u32::MAX {
                break;
            }
            let end = raw_end as usize;
            if end < 2 || end + 1 >= len {
                continue;
            }
            if history[end] == last_token && history[end - 1] == p1 && history[end - 2] == p0 {
                let next_tok = history[end + 1];
                if hits == 0 {
                    most_recent_end = end;
                    consensus_next = Some(next_tok);
                } else if consensus_next != Some(next_tok) {
                    // Ambiguous 3-gram (e.g. "of the " -> multiple continuations): reject!
                    return None;
                }
                hits += 1;
            }
        }

        if hits == 0 {
            return None;
        }
        let start = most_recent_end + 1;
        if hits >= 2 {
            let cap = max_draft.min(8);
            let avail = (len - start).min(cap);
            if avail > 0 {
                return Some((history[start..start + avail].to_vec(), PldDraftSource::TurnUnanimous3Gram));
            }
        } else if allow_unique && self.allow_unique_3gram() {
            let cap = max_draft.min(3);
            let avail = (len - start).min(cap);
            if avail > 0 {
                return Some((history[start..start + avail].to_vec(), PldDraftSource::TurnUnique3Gram));
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toks(xs: &[i32]) -> Vec<LlamaToken> {
        xs.iter().copied().map(LlamaToken).collect()
    }

    #[test]
    fn ambiguous_3gram_is_rejected_while_unanimous_3gram_drafts() {
        // 3-gram [10, 20, 30] appears twice with DIFFERENT next tokens (100 vs 200) -> REJECT!
        // 3-gram [40, 50, 60] appears twice with IDENTICAL next token 700 -> ACCEPT!
        let mut h = toks(&[
            10, 20, 30, 100, 1, 2,
            10, 20, 30, 200, 3, 4,
            40, 50, 60, 700, 701, 702, 5, 6,
            40, 50, 60, 700, 701, 703, 7, 8,
            10, 20,
        ]);
        let mut idx = Turn3GramIndex::new(h.len());
        assert!(
            idx.draft_unanimous_or_unique(&h, LlamaToken(30), 8, true).is_none(),
            "ambiguous 3-gram must be rejected"
        );

        h.extend(toks(&[40, 50]));
        let (draft, src) = idx
            .draft_unanimous_or_unique(&h, LlamaToken(60), 8, true)
            .expect("unanimous 3-gram must fire");
        assert_eq!(src, PldDraftSource::TurnUnanimous3Gram);
        assert_eq!(&draft[..3], &toks(&[700, 701, 703])[..]);
    }

    #[test]
    fn unique_3gram_auto_mutes_on_low_acceptance_prose() {
        let h = toks(&[91, 92, 93, 500, 501, 502, 503, 1, 2, 91, 92]);
        let mut idx = Turn3GramIndex::new(h.len());
        let (d, src) = idx
            .draft_unanimous_or_unique(&h, LlamaToken(93), 15, true)
            .expect("unique 3-gram initially allowed");
        assert_eq!(src, PldDraftSource::TurnUnique3Gram);
        assert_eq!(d.len(), 3, "unique 3-gram capped at compact 3 tokens");

        // Simulate 4 misses (12 drafted, 1 accepted = 8% < 35%) -> auto-mute!
        idx.observe_unique_outcome(12, 1);
        assert!(
            idx.draft_unanimous_or_unique(&h, LlamaToken(93), 15, true).is_none(),
            "unique 3-gram must auto-mute when acceptance < 35%"
        );
    }

    #[test]
    fn session_corpus_recalls_5gram_across_turns_and_never_crosses_turn_sep() {
        let mut corpus = SessionCorpus::new(12345);
        corpus.ingest(&toks(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]));
        corpus.ingest(&toks(&[20, 21, 22, 23, 24, 25, 26, 27, 28, 29]));

        // Query 5-gram [2, 3, 4, 5] + 6 from Turn 1 -> drafts [7, 8, 9, 10, 11, 12] and stops at TURN_SEP!
        let history = toks(&[99, 2, 3, 4, 5]);
        let d = corpus.draft_5gram(&history, LlamaToken(6), 15);
        assert_eq!(d, toks(&[7, 8, 9, 10, 11, 12]));

        // Query across turn boundary [10, 11, 12, 20] + 21 -> must NOT match!
        let cross = toks(&[10, 11, 12, 20]);
        assert!(corpus.draft_5gram(&cross, LlamaToken(21), 15).is_empty());
    }
}
