//! Per-step entropy-sliced verification for parallel block drafters (`DFlash`, `DFlash2`, `DSpark`).
//!
//! Parallel block drafters generate `m` (up to 15) candidate tokens in a single pass along with
//! each slot's top-1 confidence probability `p_i`. Verifying all 15 tokens blindly wastes target
//! compute, KV/recurrent-state rollback work, and MoE expert fanout whenever `p_i` collapses early.
//!
//! On every step, [`DFlashCostModel::optimal_prefix`] picks the exact prefix length `k* in [min_k..=m]`
//! maximizing expected throughput:
//!
//!     E[tokens(k)] / (T_draft + T_verify(k))
//!     where E[tokens(k)] = 1 + sum_{j=1..k} prod_{i=1..j} p_i^alpha
//!
//! using live per-length timings measured directly on the user's GPU / iGPU / CPU.

/// Maximum DFlash block length tracked in the per-length verify timing table.
pub(crate) const MAX_SLICE_K: usize = 16;

/// Default calibration exponent for parallel DFlash slot probabilities (`GREENCUBE_DFLASH_SLICE_ALPHA`).
/// Slightly > 1.0 accounts for conditional-independence overconfidence across parallel mask slots.
pub(crate) const DEFAULT_DFLASH_SLICE_ALPHA: f32 = 1.15;

/// Whether per-step entropy-sliced DFlash verification is enabled (`GREENCUBE_DFLASH_SLICE=0|1`).
///
/// Opt-in (default `false`): 3-run alternating EN+ES benchmarks on Qwen 3.5 4B showed that even
/// on flat `cols=16` Vulkan curves, computing full-vocab softmax on CPU (`+5-15 ms/step`) and
/// pruning the 15-token block down to `4-5` tokens lost 5-31% across all 6 prompts compared to
/// letting `BlockDraftGate` verify full blocks without softmax overhead.
pub(crate) fn dflash_slice_enabled() -> bool {
    match std::env::var("GREENCUBE_DFLASH_SLICE") {
        Ok(raw) => matches!(raw.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"),
        Err(_) => false,
    }
}

/// Calibration exponent for DFlash probabilities (`GREENCUBE_DFLASH_SLICE_ALPHA`, default `1.15`).
pub(crate) fn dflash_slice_alpha() -> f32 {
    std::env::var("GREENCUBE_DFLASH_SLICE_ALPHA")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v >= 0.5 && *v <= 3.0)
        .unwrap_or(DEFAULT_DFLASH_SLICE_ALPHA)
}

/// Live hardware-calibrated cost model for parallel block drafters.
#[derive(Debug, Clone)]
pub(crate) struct DFlashCostModel {
    off_ms: f32,
    off_samples: u32,
    draft_ms: f32,
    draft_samples: u32,
    draft_cold_skipped: bool,
    verify_ms: [f32; MAX_SLICE_K + 1],
    verify_samples: [u32; MAX_SLICE_K + 1],
    verify_cold_skipped: [bool; MAX_SLICE_K + 1],
}

impl Default for DFlashCostModel {
    fn default() -> Self {
        Self::new()
    }
}

impl DFlashCostModel {
    pub(crate) fn new() -> Self {
        Self {
            off_ms: 0.0,
            off_samples: 0,
            draft_ms: 0.0,
            draft_samples: 0,
            draft_cold_skipped: false,
            verify_ms: [0.0; MAX_SLICE_K + 1],
            verify_samples: [0; MAX_SLICE_K + 1],
            verify_cold_skipped: [false; MAX_SLICE_K + 1],
        }
    }

    fn update_ema(cur: &mut f32, count: &mut u32, sample_ms: f32) {
        let s = sample_ms.max(0.05);
        *cur = match *count {
            0 => s,
            1 => cur.min(s),
            _ => *cur + 0.25 * (s.min(2.2 * *cur) - *cur),
        };
        *count = count.saturating_add(1);
    }

    /// Record a 0-draft baseline step time (ms).
    pub(crate) fn observe_off(&mut self, step_ms: f32) {
        if step_ms.is_finite() && step_ms > 0.05 {
            Self::update_ema(&mut self.off_ms, &mut self.off_samples, step_ms);
        }
    }

    /// Record a completed DFlash step's draft time and verify+process time for `verify_k` draft tokens.
    pub(crate) fn observe_step(&mut self, draft_ms: f32, verify_k: usize, verify_ms: f32) {
        if draft_ms.is_finite() && draft_ms > 0.05 {
            // Skip one-shot lazy Vulkan shader JIT compile spike on the very first draft pass.
            if self.draft_samples == 0
                && !self.draft_cold_skipped
                && self.off_samples > 0
                && draft_ms > 3.0 * self.off_ms
            {
                self.draft_cold_skipped = true;
            } else {
                Self::update_ema(&mut self.draft_ms, &mut self.draft_samples, draft_ms);
            }
        }
        let k = verify_k.min(MAX_SLICE_K);
        if k > 0 && verify_ms.is_finite() && verify_ms > 0.05 {
            // One-shot lazy Vulkan pipeline compile guard: the very first time a new
            // batch size `k` runs in a process it can trigger a 700ms-10s shader compile.
            // Skip that single cold outlier once; if the *next* warm probe at `k` is still
            // > 3.5x baseline (a true hardware kernel cliff), it is immediately recorded.
            if self.verify_samples[k] == 0
                && !self.verify_cold_skipped[k]
                && self.off_samples > 0
                && verify_ms > 3.5 * self.off_ms
            {
                self.verify_cold_skipped[k] = true;
                return;
            }
            Self::update_ema(&mut self.verify_ms[k], &mut self.verify_samples[k], verify_ms);
        }
    }

    pub(crate) fn effective_off_ms(&self) -> f32 {
        if self.off_samples > 0 {
            self.off_ms
        } else {
            50.0
        }
    }

    pub(crate) fn effective_draft_ms(&self) -> f32 {
        if self.draft_samples > 0 {
            self.draft_ms
        } else {
            self.effective_off_ms() * 0.35
        }
    }

    /// Expected target-verify + feature-inject time (ms) for verifying `k` draft tokens (`k+1` total).
    /// Enforces physical monotonicity (`expected(k) <= expected(hi)` for any measured `hi > k`)
    /// so a single cold-shader outlier at small `k` can never make small `k` look slower than a larger batch.
    pub(crate) fn expected_verify_ms(&self, k: usize) -> f32 {
        let k = k.clamp(1, MAX_SLICE_K);
        let base = self.effective_off_ms();
        // Upper bound from any measured larger `hi >= k` (physics: verifying fewer tokens is never slower).
        let hi_bound = (k..=MAX_SLICE_K)
            .filter(|&i| self.verify_samples[i] > 0)
            .map(|i| self.verify_ms[i])
            .fold(f32::INFINITY, f32::min);

        if self.verify_samples[k] >= 2 {
            return self.verify_ms[k].min(hi_bound).max(base * 0.85);
        }
        if self.verify_samples[k] == 1 && self.verify_ms[k] <= hi_bound {
            // Trust a single sample if it looks sane (<= 3.5x baseline for k <= 7, or any sane value for k > 7).
            if k > 7 || self.off_samples == 0 || self.verify_ms[k] <= 3.5 * base {
                return self.verify_ms[k].max(base * 0.85);
            }
        }

        // Find nearest trusted neighbors `lo < k` (treating k=0 as `off_ms`) and `hi > k`.
        let trusted = |i: usize| -> bool {
            self.verify_samples[i] >= 2
                || (self.verify_samples[i] == 1 && (i > 7 || self.off_samples == 0 || self.verify_ms[i] <= 3.5 * base))
        };
        let lo = (1..k)
            .rev()
            .find(|&i| trusted(i))
            .map(|i| (i, self.verify_ms[i]))
            .unwrap_or((0, base));
        // Never interpolate a sub-cliff `k <= 7` (`mul_mat_vec`, batch <= 8) against a
        // super-cliff `hi >= 8` (`mul_mat`, batch >= 9) when a kernel cliff (`> 2.2x base`)
        // exists — otherwise a single `k=10` or `k=15` measurement hallucinates an artificial
        // +80 ms/tok slope for `k=4..7` and starves the fast sub-cliff regime!
        let hi_limit = if k <= 7 {
            let has_cliff = (8..=MAX_SLICE_K)
                .any(|i| trusted(i) && self.verify_ms[i] > 2.2 * base);
            if has_cliff { 7 } else { MAX_SLICE_K }
        } else {
            MAX_SLICE_K
        };
        let hi = (k + 1..=hi_limit)
            .find(|&i| trusted(i))
            .map(|i| (i, self.verify_ms[i]));

        let est = match hi {
            Some((hi_k, hi_ms)) => {
                let frac = (k - lo.0) as f32 / (hi_k - lo.0) as f32;
                lo.1 + frac * (hi_ms - lo.1)
            }
            None => {
                if lo.0 > 0 {
                    // Extrapolate gently from measured sub-cliff slope (clamped to sane bounds).
                    let slope = ((lo.1 - base) / lo.0 as f32).clamp(base * 0.02, base * 0.15);
                    lo.1 + slope * (k - lo.0) as f32
                } else {
                    // Cold-start prior before any verify step in this regime: ~6% of plain step per draft token.
                    base * (1.0 + 0.06 * k as f32)
                }
            }
        };
        est.min(hi_bound).max(base * 0.85)
    }

    /// Select the throughput-maximizing verify prefix length `k* in [min_k..=m]` given per-slot
    /// draft confidence probabilities `probs[0..m]`. Returns `(k_star, expected_tok_per_s)`.
    pub(crate) fn optimal_prefix(
        &self,
        probs: &[f32],
        min_k: usize,
        max_k: usize,
        alpha: f32,
    ) -> (usize, f32) {
        let m = probs.len().min(max_k).min(MAX_SLICE_K);
        if m == 0 {
            return (0, 0.0);
        }
        let min_k = min_k.clamp(1, m);
        let draft_ms = self.effective_draft_ms();

        let mut surv = 1.0_f32;
        let mut exp_toks = 1.0_f32; // bonus token from root
        let mut best_k = min_k;
        let mut best_tps = -1.0_f32;

        for (idx, &raw_p) in probs[..m].iter().enumerate() {
            let k = idx + 1;
            let p = raw_p.clamp(0.0, 1.0).powf(alpha);
            surv *= p;
            exp_toks += surv;
            // Quantize wide prefixes (k > 7, batch 9..16) to `{11, m}` (typically `{11, 15}`,
            // i.e. batch 12 and 16) so Vulkan only ever JIT-compiles at most 2 wide mat-vec
            // specialization widths instead of 8 (4x less cold compile overhead, <1% delta).
            let wide_bucket_ok = k <= 7 || k == 11 || k == m || k == min_k;
            if k >= min_k && wide_bucket_ok {
                let step_ms = (draft_ms + self.expected_verify_ms(k)).max(0.5);
                let tps = exp_toks / (step_ms * 0.001);
                if tps > best_tps {
                    best_tps = tps;
                    best_k = k;
                }
            }
        }
        (best_k, best_tps.max(0.0))
    }

    /// Returns true once the live timing curve confirms a >2.2x hardware kernel cliff
    /// at batch >= 9 (`k >= 8`, e.g. non-Intel Vulkan `cols=8` GPUs falling onto `mul_mmq`).
    /// On such GPUs, drafting >7 tokens just to slice back down wastes draft compute.
    pub(crate) fn has_batch9_cliff(&self) -> bool {
        if self.off_samples == 0 {
            return false;
        }
        let base = self.effective_off_ms();
        (8..=MAX_SLICE_K).any(|k| self.verify_samples[k] >= 2 && self.verify_ms[k] > 2.2 * base)
    }

    /// Compact summary of measured verify timings `[(k, ms), ...]` for diagnostic logging.
    pub(crate) fn measured_curve(&self) -> Vec<(usize, u32)> {
        (1..=MAX_SLICE_K)
            .filter(|&k| self.verify_samples[k] > 0)
            .map(|k| (k, self.verify_ms[k].round() as u32))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn high_confidence_code_keeps_full_block_on_discrete_gpu() {
        let mut model = DFlashCostModel::new();
        model.observe_off(20.0);
        model.observe_step(5.0, 15, 36.0);
        let probs = [0.98_f32; 15];
        let (k, tps) = model.optimal_prefix(&probs, 1, 15, 1.15);
        assert_eq!(k, 15, "high-confidence code/JSON on discrete GPU must keep full 15-token burst");
        assert!(tps > 200.0);
    }

    #[test]
    fn high_confidence_code_stays_below_vulkan_cliff_on_igpu() {
        let mut model = DFlashCostModel::new();
        model.observe_off(95.0);
        // Confirmed hardware cliff: 2 consecutive observations at 700ms (1st skipped as potential cold JIT).
        model.observe_step(90.0, 15, 700.0);
        model.observe_step(90.0, 15, 700.0);
        let probs = [0.98_f32; 15];
        let (k, tps) = model.optimal_prefix(&probs, 1, 15, 1.15);
        assert_eq!(k, 7, "6x Vulkan cliff should keep optimal slice at k=7 (batch=8)");
        assert!(tps > 20.0);
    }

    #[test]
    fn cold_shader_spike_at_k15_cannot_poison_full_block() {
        let mut model = DFlashCostModel::new();
        model.observe_off(89.0);
        model.observe_step(59.0, 7, 113.0);
        model.observe_step(59.0, 7, 113.0);
        // First k=15 pass hits one-time lazy Vulkan pipeline compile (705ms or 10051ms) -> skipped!
        model.observe_step(59.0, 15, 705.0);
        // Second warm k=15 pass runs fast on 16-col mul_mat_vec (172ms) -> recorded!
        model.observe_step(59.0, 15, 172.0);
        let probs = [0.98_f32; 15];
        let (k, tps) = model.optimal_prefix(&probs, 1, 15, 1.15);
        assert_eq!(k, 15, "warm 172ms k=15 must NOT be poisoned by one-time cold compile, got {k}");
        assert!(tps > 50.0, "expected >50 tok/s at warm k=15, got {tps}");
    }

    #[test]
    fn sub_cliff_k4_to_7_never_interpolates_against_batch9_cliff() {
        // Real measured laptop case from Qwen 3.5 4B:
        // k=1..3 measured at 88..91ms, k=10..15 measured at 667..704ms.
        // High-confidence JSON must NOT hallucinate +80ms/tok for k=4..7; it must pick k=7!
        let mut model = DFlashCostModel::new();
        model.observe_off(88.0);
        model.observe_step(85.0, 1, 88.0);
        model.observe_step(85.0, 2, 90.0);
        model.observe_step(85.0, 3, 91.0);
        model.observe_step(85.0, 10, 667.0);
        model.observe_step(85.0, 10, 667.0);
        model.observe_step(85.0, 15, 704.0);
        model.observe_step(85.0, 15, 704.0);
        let probs = [0.97_f32; 7];
        let (k, _) = model.optimal_prefix(&probs, 1, 7, 1.15);
        assert_eq!(k, 7, "high-confidence JSON must pick k=7 (not stall at k=3), got {k}");
        assert!(
            model.expected_verify_ms(7) < 160.0,
            "expected_verify_ms(7) should extrapolate smoothly below cliff, got {}",
            model.expected_verify_ms(7)
        );
    }

    #[test]
    fn cold_shader_spike_cannot_poison_small_k() {
        let mut model = DFlashCostModel::new();
        model.observe_off(95.0);
        model.observe_step(90.0, 1, 760.0); // rejected cold Vulkan shader compile (> 5x off_ms)
        model.observe_step(90.0, 5, 105.0);
        model.observe_step(90.0, 5, 103.0);
        assert!(
            model.expected_verify_ms(1) <= 110.0,
            "cold spike must not make k=1 look slower than k=5: got {}",
            model.expected_verify_ms(1)
        );
    }

    #[test]
    fn creative_chat_slices_short_on_igpu() {
        let mut model = DFlashCostModel::new();
        model.observe_off(112.0);
        model.observe_step(160.0, 15, 630.0);
        model.observe_step(160.0, 15, 630.0);
        // Typical creative prose: first 2 tokens decent, then sharp entropy collapse.
        let probs = [0.75, 0.55, 0.30, 0.18, 0.15, 0.12, 0.10, 0.10, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08];
        let (k, _) = model.optimal_prefix(&probs, 1, 15, 1.15);
        assert!((1..=3).contains(&k), "creative chat should slice sharply to 1..3, got {k}");
    }

    #[test]
    fn boundary_cliff_slices_right_before_uncertainty() {
        let mut model = DFlashCostModel::new();
        model.observe_off(20.0);
        model.observe_step(5.0, 15, 42.0); // T4-like discrete GPU timing
        // 4 certain JSON tokens, then uncertain value token at slot 5.
        let probs = [0.99, 0.98, 0.97, 0.95, 0.20, 0.15, 0.15, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10];
        let (k, _) = model.optimal_prefix(&probs, 1, 15, 1.15);
        assert!((4..=5).contains(&k), "should cut right at confidence cliff (4..5), got {k}");
    }

    #[test]
    fn vulkan_batch9_cliff_avoids_crossing_for_weak_tail() {
        let mut model = DFlashCostModel::new();
        model.observe_off(112.0);
        model.observe_step(150.0, 7, 210.0);
        model.observe_step(150.0, 8, 445.0); // Intel Vulkan batch=9 cliff (2nd confirms)
        model.observe_step(150.0, 8, 445.0);
        model.observe_step(150.0, 15, 630.0);
        model.observe_step(150.0, 15, 630.0);
        let probs = [0.96, 0.95, 0.94, 0.92, 0.90, 0.88, 0.85, 0.55, 0.40, 0.30, 0.25, 0.20, 0.20, 0.20, 0.20];
        let (k, _) = model.optimal_prefix(&probs, 1, 15, 1.15);
        assert_eq!(k, 7, "must stay at k=7 right before the 2.1x Vulkan cliff, got {k}");
    }

    #[test]
    fn calibration_alpha_scales_conservatively() {
        let mut model = DFlashCostModel::new();
        model.observe_off(20.0);
        model.observe_step(5.0, 15, 45.0);
        let probs = [0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40];
        let (k_raw, _) = model.optimal_prefix(&probs, 1, 10, 1.0);
        let (k_cal, _) = model.optimal_prefix(&probs, 1, 10, 1.5);
        assert!(k_cal <= k_raw, "higher alpha must never pick a longer prefix ({k_cal} vs {k_raw})");
    }

    #[test]
    fn wide_prefix_buckets_to_11_or_full_block() {
        let mut model = DFlashCostModel::new();
        model.observe_off(90.0);
        model.observe_step(55.0, 7, 115.0);
        model.observe_step(55.0, 11, 148.0);
        model.observe_step(55.0, 15, 180.0);
        // Strong through slot 9 then drops: should snap cleanly to k=7 or k=11, never k=8/9/10/12/13/14.
        let probs = [0.97, 0.96, 0.95, 0.95, 0.94, 0.93, 0.92, 0.90, 0.88, 0.30, 0.20, 0.15, 0.10, 0.10, 0.10];
        let (k, _) = model.optimal_prefix(&probs, 1, 15, 1.15);
        assert!(k <= 7 || k == 11 || k == 15, "wide prefix must bucket to <=7, 11, or 15, got {k}");
        assert!(!model.has_batch9_cliff(), "smooth cols=16 curve must not report a batch9 cliff");
    }

    #[test]
    fn detects_confirmed_batch9_cliff() {
        let mut model = DFlashCostModel::new();
        model.observe_off(90.0);
        // Single cold JIT spike is skipped and must not trip cliff detection.
        model.observe_step(85.0, 15, 700.0);
        assert!(!model.has_batch9_cliff());
        // Confirmed cliff (2+ warm samples > 2.2x off_ms) must trip detection.
        model.observe_step(85.0, 15, 650.0);
        model.observe_step(85.0, 15, 640.0);
        assert!(model.has_batch9_cliff());
    }
}
