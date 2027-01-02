//! How many words ahead the helper model should guess, learned while it writes.
//!
//! One more guess costs time on every step and pays only when it is right. How
//! much time depends on the engine and the computer: a big graphics card hardly
//! notices ten, a laptop's processor feels the second. How often depends on the
//! text: chat rarely lets a fourth guess through, a code edit nearly always
//! does. So the times are kept from one answer to the next, the hits are counted
//! afresh for each answer, and nobody has to say what kind of computer this is.

/// Steps at a depth before its time is trusted.
const FIRST_LOOKS: u32 = 2;
/// Afterwards, one step in this many tries the depth next to the best one. Twice as
/// rarely after each look that brought nothing, up to `RAREST_LOOK`.
const LOOK_AGAIN: u32 = 12;
const RAREST_LOOK: u32 = 48;
/// While not guessing the silent guesses tell how the text is doing; this one only
/// notices a computer that has become faster.
const LOOK_FROM_REST: u32 = 96;
/// While not guessing: silent guesses in a row when an answer starts, then one step in
/// `SILENT_EVERY`, backing off exponentially up to `RAREST_SILENT` on consecutive misses
/// so plain chat pays ~3% instead of ~12.5% probe overhead while resting.
const FIRST_SILENT: u32 = 6;
const SILENT_EVERY: u32 = 8;
const RAREST_SILENT: u32 = 32;
/// Timed before anything is preferred. Deeper ones only when they promise more.
const FIRST_DEPTHS: usize = 2;
/// Before any guess was timed: what one costs, as a share of a step without.
const UNTRIED_COST: f32 = 0.05;
/// What an answer starts from, worth `USUAL_WEIGHT` guesses already seen.
const USUAL_CHANCE: f32 = 0.6;
/// The same for words copied from the text so far: they follow a long exact match.
const USUAL_CHANCE_COPIED: f32 = 0.9;
const USUAL_WEIGHT: f32 = 4.0;
const USUAL_WEIGHT_COPIED: f32 = 16.0;
/// Guessing must promise this much more than not guessing, or a lucky streak in a chat
/// would start it.
const WORTH_IT: f32 = 1.05;
/// The least a new guess counts, so a change inside an answer is noticed.
const SLOWEST_LEARNING: f32 = 0.06;

#[derive(Debug, Clone)]
pub struct DraftDepth {
    /// How often a guess is right when every guess before it was. One number for
    /// all depths: measured, it hardly changes from one guess to the next.
    chance: f32,
    usual_chance: f32,
    usual_weight: f32,
    /// Guesses put to the test in this answer.
    tested: u32,
    /// At `[n]`: seconds for a step with `n` guesses, and how many were timed.
    seconds: Vec<(f32, u32)>,
    /// Steps since the last look beside the best depth, and how many to wait for the next.
    since_look: u32,
    wait: u32,
    looking: bool,
    look_deeper: bool,
    /// Steps without guesses in this answer.
    resting: u32,
    /// Steps since the last silent guess while resting, and how many to wait for the next.
    since_silent: u32,
    silent_wait: u32,
    /// Times in a row the other way of guessing was faster.
    passed_over: u32,
    /// The last look past the best depth went well: look once more right away.
    promising: bool,
}

impl DraftDepth {
    pub fn new(deepest: usize) -> Self {
        Self::starting_from(USUAL_CHANCE, USUAL_WEIGHT, deepest)
    }

    /// For guesses copied from the text so far instead of the helper's.
    pub fn copied(deepest: usize) -> Self {
        Self::starting_from(USUAL_CHANCE_COPIED, USUAL_WEIGHT_COPIED, deepest)
    }

    fn starting_from(usual_chance: f32, usual_weight: f32, deepest: usize) -> Self {
        Self {
            chance: usual_chance,
            usual_chance,
            usual_weight,
            tested: 0,
            seconds: vec![(0.0, 0); deepest + 1],
            since_look: 0,
            wait: LOOK_AGAIN,
            looking: false,
            look_deeper: false,
            resting: 0,
            since_silent: 0,
            silent_wait: SILENT_EVERY,
            passed_over: 0,
            promising: false,
        }
    }

    pub fn deepest(&self) -> usize {
        self.seconds.len() - 1
    }

    /// A new answer is a new text; the computer is still the same.
    pub fn begin_answer(&mut self) {
        self.chance = self.usual_chance;
        self.tested = 0;
        self.since_look = 0;
        self.wait = LOOK_AGAIN;
        self.resting = 0;
        self.since_silent = 0;
        self.silent_wait = SILENT_EVERY;
        self.looking = false;
        self.promising = false;
    }

    /// The number of guesses for the next step.
    pub fn next(&mut self) -> usize {
        // One guess is the likely winner on most computers, so start there.
        let first = FIRST_DEPTHS.min(self.deepest());
        let unknown = (0..=first)
            .filter(|&depth| self.seconds[depth].1 < FIRST_LOOKS)
            .min_by_key(|&depth| (self.seconds[depth].1, depth.abs_diff(1)));
        if let Some(depth) = unknown {
            return depth;
        }
        let best = self.best();
        let deeper = (best + 1).min(self.deepest());
        if best == self.known() && deeper > best && self.promise(deeper) > self.speed(best) {
            return deeper;
        }
        if self.promising {
            return self.next_worthwhile(best);
        }
        self.since_look += 1;
        if self.since_look < if best == 0 { LOOK_FROM_REST } else { self.wait } {
            return best;
        }
        self.since_look = 0;
        self.looking = true;
        self.look_deeper = best == 0 || !self.look_deeper;
        match (best, self.look_deeper) {
            (0, _) => self.next_worthwhile(0),
            (_, true) => deeper,
            _ => best - 1,
        }
    }

    /// Asked on a step without guesses: should the helper make one all the same, that the
    /// engine does not check? The next word shows whether it was right (`learn_silent`),
    /// for a small part of what a checked guess costs.
    pub fn wants_silent_guess(&mut self) -> bool {
        self.resting += 1;
        if self.resting <= FIRST_SILENT {
            return true;
        }
        self.since_silent += 1;
        if self.since_silent >= self.silent_wait {
            self.since_silent = 0;
            true
        } else {
            false
        }
    }

    pub fn learn_silent(&mut self, right: bool) {
        self.count(right);
        if right {
            self.silent_wait = SILENT_EVERY;
            self.since_silent = 0;
        } else if self.resting > FIRST_SILENT {
            self.silent_wait = (self.silent_wait * 2).min(RAREST_SILENT);
        }
    }

    fn count(&mut self, right: bool) {
        self.tested += 1;
        let counts = (1.0 / (self.tested as f32 + self.usual_weight)).max(SLOWEST_LEARNING);
        self.chance += counts * (if right { 1.0 } else { 0.0 } - self.chance);
    }

    /// Whether copied words should go before the helper's guesses now: the faster one of
    /// the two, with a try now and then for the slower one.
    pub fn preferred_to(&mut self, other: &DraftDepth) -> bool {
        let slower = other.known() > 0 && self.timed(0) && self.promise(self.next_copied()) < other.speed(other.best());
        self.passed_over = if slower { self.passed_over + 1 } else { 0 };
        !slower || self.passed_over % LOOK_AGAIN == 0
    }

    /// How many words to copy. Copying costs nothing, only the check does, and that is
    /// close to a straight line this far: no need to feel the way there one by one.
    pub fn next_copied(&self) -> usize {
        (1..=self.deepest()).max_by(|&a, &b| self.promise(a).total_cmp(&self.promise(b))).unwrap_or(0)
    }

    fn timed(&self, depth: usize) -> bool {
        self.seconds[depth].1 >= FIRST_LOOKS
    }

    /// Words per second at a depth, tried or not.
    fn promise(&self, depth: usize) -> f32 {
        self.words(depth) / self.expected_seconds(depth)
    }

    /// The depth past `best` that adds guesses for the least time each. Not always the next
    /// one: a processor checks four words at once as fast as three.
    fn next_worthwhile(&self, best: usize) -> usize {
        let each = |depth: usize| (self.seconds[depth].0 - self.seconds[best].0) / (depth - best) as f32;
        (best + 1..=self.known())
            .min_by(|&a, &b| each(a).total_cmp(&each(b)))
            .unwrap_or((best + 1).min(self.deepest()))
    }

    /// The deepest depth whose time, and that of all before it, is trusted.
    fn known(&self) -> usize {
        (0..self.seconds.len()).take_while(|&depth| self.timed(depth)).count().saturating_sub(1)
    }

    /// Words a step brings: the one the engine writes itself, and each guess that gets through.
    fn words(&self, depth: usize) -> f32 {
        (0..=depth as i32).map(|guess| self.chance.powi(guess)).sum()
    }

    fn speed(&self, depth: usize) -> f32 {
        self.words(depth) / self.seconds[depth].0.max(1e-6)
    }

    /// The time of a depth; when not tried yet, one more guess costs what the others did.
    fn expected_seconds(&self, depth: usize) -> f32 {
        if self.timed(depth) {
            return self.seconds[depth].0.max(1e-6);
        }
        let alone = self.seconds[0].0;
        let each = (1..self.seconds.len())
            .rev()
            .find(|&tried| self.timed(tried))
            .map_or(alone * UNTRIED_COST, |tried| (self.seconds[tried].0 - alone) / tried as f32);
        (alone + each.max(0.0) * depth as f32).max(1e-6)
    }

    /// The depth that writes the most words per second.
    pub fn best(&self) -> usize {
        let best = (0..=self.known()).max_by(|&a, &b| self.speed(a).total_cmp(&self.speed(b))).unwrap_or(0);
        if self.speed(best) > WORTH_IT * self.speed(0) { best } else { 0 }
    }

    /// What a finished step showed: `guessed` words, the first `right` of them
    /// kept. `seconds` is None when the time says nothing about the depth.
    pub fn learn(&mut self, guessed: usize, right: usize, seconds: Option<f32>) {
        let guessed = guessed.min(self.deepest());
        // Guesses after the first wrong one were never put to the test.
        for guess in 0..guessed.min(right + 1) {
            self.count(guess < right);
        }
        if let Some(took) = seconds {
            let (usual, timed) = &mut self.seconds[guessed];
            // One hiccup of the computer must not rule a depth out.
            *usual = match *timed {
                0 => took,
                1 => usual.min(took),
                _ => *usual + 0.2 * (took.min(2.0 * *usual) - *usual),
            };
            *timed = timed.saturating_add(1);
        }
        let best = self.best();
        self.promising = guessed > best && right >= guessed;
        if self.looking {
            self.looking = false;
            self.wait = if self.promising || guessed == best { LOOK_AGAIN } else { (self.wait * 2).min(RAREST_LOOK) };
        }
    }

    /// Milliseconds a step takes with 0, 1, 2... guesses (0: not tried), for the log.
    pub fn milliseconds(&self) -> Vec<u32> {
        let tried = self.seconds.iter().rposition(|(_, timed)| *timed > 0).map_or(0, |last| last + 1);
        self.seconds[..tried].iter().map(|(took, _)| (took * 1000.0).round() as u32).collect()
    }
}

/// Adaptive controller (`OFF` vs `HALF_BLOCK` vs `FULL_BLOCK`) for parallel block-diffusion
/// drafters (`DFlash`, `DFlash2`, `DSpark`, `LiliCorr`).
///
/// Unlike sequential MTP heads, block-diffusion drafters generate their entire block
/// in one parallel pass. On dense models verifying 15 draft tokens costs nearly the
/// same as 7, so `OFF` vs `FULL_BLOCK` is optimal. On wide Mixture-of-Experts models
/// (e.g. 128–256 experts, top-8 active), verifying 15 draft tokens touches ~2x as many
/// unique experts as verifying 7 — so `for_moe(deepest)` adds a half-block step-down
/// (`15 -> 7 -> 0`) before resting, and promotes `7 -> 15` automatically whenever a
/// code/JSON burst saturates the half-block.
#[derive(Debug, Clone)]
pub struct BlockDraftGate {
    deepest: usize,
    half_depth: usize,
    using_half: bool,
    off_step_s: f32,
    off_samples: u32,
    on_step_s: f32,
    on_samples: u32,
    cold_skipped_on: bool,
    half_step_s: f32,
    half_samples: u32,
    cold_skipped_half: bool,
    mean_tokens: f32,
    on_steps_in_answer: u32,
    half_saturated: u32,
    resting_steps: u32,
    failed_probes: u32,
    resting: bool,
}

impl BlockDraftGate {
    const BASELINE_SAMPLES: u32 = 2;
    const WARMUP_ON_STEPS: u32 = 4;
    const HIGH_RATIO_WARMUP_ON_STEPS: u32 = 2;
    const PROBE_EVERY: u32 = 24;
    const HIGH_RATIO_PROBE_EVERY: u32 = 48;
    const HIGH_COST_RATIO: f32 = 3.0;
    /// Over this the waits are 48, 96, then 192 steps (an RX 6600 pays 6.5 plain steps for a block). Under it
    /// the longer waits would cost an answer that turns into code more than they save in chat.
    const VERY_HIGH_COST_RATIO: f32 = 5.0;
    const MOST_DOUBLINGS: u32 = 2;
    /// Keep drafting enabled as long as net speed is within 2% of baseline (avoids
    /// oscillating on Qwen 3.5 4B chat where DFlash is ~0.98x-1.08x).
    const KEEP_ON_RATIO: f32 = 0.98;
    /// Schmitt-trigger wake-up margin while resting: require a clear +12% net speed
    /// win on a probe before snapping back ON so noisy plain-chat probes hovering near
    /// 1.0x breakeven never chatter back ON for multi-step losing bursts (measured 62
    /// wasted steps on T4 Qwen 3.5 4B chat and 28 on L4 Gemma 4 26B without hysteresis).
    const WAKE_UP_RATIO: f32 = 1.12;
    const INITIAL_MEAN_TOKENS: f32 = 4.0;
    /// Consecutive saturated half-block steps (`right >= half_depth`) before promoting back to full.
    const PROMOTE_SATURATED_STEPS: u32 = 2;

    fn probe_step_s(&self) -> (f32, u32) {
        if self.half_depth > 0 && self.half_samples >= 2 {
            (self.half_step_s, self.half_samples)
        } else {
            (self.on_step_s, self.on_samples)
        }
    }

    fn is_high_cost_ratio(&self) -> bool {
        let (step_s, samples) = self.probe_step_s();
        self.off_samples >= Self::BASELINE_SAMPLES
            && samples >= 1
            && step_s > Self::HIGH_COST_RATIO * self.off_step_s
    }

    fn probe_interval(&self) -> u32 {
        if self.is_high_cost_ratio() {
            let (step_s, _) = self.probe_step_s();
            let very_high = step_s > Self::VERY_HIGH_COST_RATIO * self.off_step_s;
            Self::HIGH_RATIO_PROBE_EVERY << if very_high { self.failed_probes.min(Self::MOST_DOUBLINGS) } else { 0 }
        } else {
            Self::PROBE_EVERY
        }
    }

    fn warmup_on_steps(&self, step_s: f32, samples: u32) -> u32 {
        if self.off_samples >= Self::BASELINE_SAMPLES
            && samples >= 1
            && step_s > Self::HIGH_COST_RATIO * self.off_step_s
        {
            Self::HIGH_RATIO_WARMUP_ON_STEPS
        } else {
            Self::WARMUP_ON_STEPS
        }
    }

    pub fn new(deepest: usize) -> Self {
        Self::with_half_slice(deepest, false)
    }

    /// Enable the compact half-block step-down (`(deepest / 2).min(7)`, keeping `verify_batch <= 8`
    /// below Vulkan's `batch = 9` matrix-kernel cliff!) when `enable_half` is true and `deepest >= 8`.
    pub fn with_half_slice(deepest: usize, enable_half: bool) -> Self {
        let half_depth = if enable_half && deepest >= 8 {
            (deepest / 2).min(7)
        } else {
            0
        };
        Self {
            deepest,
            half_depth,
            using_half: false,
            off_step_s: 0.0,
            off_samples: 0,
            on_step_s: 0.0,
            on_samples: 0,
            cold_skipped_on: false,
            half_step_s: 0.0,
            half_samples: 0,
            cold_skipped_half: false,
            mean_tokens: Self::INITIAL_MEAN_TOKENS,
            on_steps_in_answer: 0,
            half_saturated: 0,
            resting_steps: 0,
            failed_probes: 0,
            resting: false,
        }
    }

    pub const fn deepest(&self) -> usize {
        self.deepest
    }

    pub const fn is_resting(&self) -> bool {
        self.resting
    }

    /// True on the single resting step immediately before the next probe step,
    /// so the caller can skip `mtp.process` on every other resting token and
    /// still feed a fresh anchor feature into `ctx_dft` right before probing.
    pub fn will_probe_next(&self) -> bool {
        self.resting && self.resting_steps.saturating_add(1) >= self.probe_interval()
    }

    pub const fn active_depth(&self) -> usize {
        if self.resting {
            0
        } else if self.using_half && self.half_depth > 0 {
            self.half_depth
        } else {
            self.deepest
        }
    }

    /// Reset text-specific acceptance for a new answer while keeping learned PC step timings.
    pub fn begin_answer(&mut self) {
        self.on_steps_in_answer = 0;
        self.half_saturated = 0;
        self.resting_steps = 0;
        self.failed_probes = 0;
        self.resting = false;
        // On high-cost MoEs where we already timed half-block as meaningfully cheaper than
        // full-block, start new answers at half-block (and promote to full in 2 steps if code).
        let start_half = self.half_depth > 0
            && self.off_samples >= Self::BASELINE_SAMPLES
            && self.on_samples >= 2
            && self.half_samples >= 2
            && self.on_step_s > Self::HIGH_COST_RATIO * self.off_step_s
            && self.half_step_s < 0.75 * self.on_step_s;
        self.using_half = start_half;
        self.mean_tokens = if start_half {
            Self::INITIAL_MEAN_TOKENS.min((1 + self.half_depth) as f32)
        } else {
            Self::INITIAL_MEAN_TOKENS
        };
    }

    /// Returns `0` (rest / baseline), `self.half_depth` (MoE half-block), or `self.deepest` (full block).
    pub fn next(&mut self) -> usize {
        if self.deepest == 0 {
            return 0;
        }
        // Learn this machine's exact 0-draft baseline step time once per loaded model.
        if self.off_samples < Self::BASELINE_SAMPLES {
            return 0;
        }
        if !self.resting {
            return if self.using_half && self.half_depth > 0 {
                self.half_depth
            } else {
                self.deepest
            };
        }
        self.resting_steps += 1;
        if self.resting_steps >= self.probe_interval() {
            self.resting_steps = 0;
            return if self.half_depth > 0 {
                self.half_depth
            } else {
                self.deepest
            };
        }
        0
    }

    /// Record a finished step (`guessed == 0` for baseline, `guessed > 0` for half/full block).
    pub fn learn(&mut self, guessed: usize, right: usize, seconds: Option<f32>) {
        if guessed == 0 {
            if let Some(took) = seconds {
                let took = took.max(1e-6);
                self.off_step_s = match self.off_samples {
                    0 => took,
                    1 => self.off_step_s.min(took),
                    _ => self.off_step_s + 0.2 * (took.min(2.0 * self.off_step_s) - self.off_step_s),
                };
                self.off_samples = self.off_samples.saturating_add(1);
            }
            return;
        }

        let is_half = self.half_depth > 0 && (self.using_half || guessed <= self.half_depth);
        let produced = (1 + right) as f32;
        if let Some(took) = seconds {
            let took = took.max(1e-6);
            if is_half {
                let is_cold_spike = self.half_samples == 0
                    && !self.cold_skipped_half
                    && self.off_samples > 0
                    && took > 12.0 * self.off_step_s;
                if is_cold_spike {
                    self.cold_skipped_half = true;
                } else {
                    self.half_step_s = match self.half_samples {
                        0 => took,
                        1 => self.half_step_s.min(took),
                        _ => self.half_step_s + 0.2 * (took.min(2.0 * self.half_step_s) - self.half_step_s),
                    };
                    self.half_samples = self.half_samples.saturating_add(1);
                }
            } else {
                let is_cold_spike = self.on_samples == 0
                    && !self.cold_skipped_on
                    && self.off_samples > 0
                    && took > 12.0 * self.off_step_s;
                if is_cold_spike {
                    self.cold_skipped_on = true;
                } else {
                    self.on_step_s = match self.on_samples {
                        0 => took,
                        1 => self.on_step_s.min(took),
                        _ => self.on_step_s + 0.2 * (took.min(2.0 * self.on_step_s) - self.on_step_s),
                    };
                    self.on_samples = self.on_samples.saturating_add(1);
                }
            }
        }

        let (active_step_s, active_samples) = if is_half {
            (self.half_step_s, self.half_samples)
        } else {
            (self.on_step_s, self.on_samples)
        };

        if self.resting {
            // A probe step landed while resting: require a clear +12% Schmitt-trigger
            // speedup to snap back ON, and seed `mean_tokens = produced` (never inflating
            // to 4.0) with `on_steps_in_answer = 2` so any lucky one-off probe rests right
            // back down if the next step reverts to plain prose.
            let probe_s = seconds.unwrap_or(active_step_s).max(1e-6);
            if active_samples > 0
                && self.off_samples >= Self::BASELINE_SAMPLES
                && (produced / probe_s) >= Self::WAKE_UP_RATIO * (1.0 / self.off_step_s)
            {
                self.resting = false;
                self.using_half = is_half && right < self.half_depth;
                self.mean_tokens = produced;
                self.on_steps_in_answer = 2;
                self.half_saturated = 0;
                self.resting_steps = 0;
                self.failed_probes = 0;
            } else {
                self.failed_probes = self.failed_probes.saturating_add(1);
            }
            return;
        }

        self.on_steps_in_answer = self.on_steps_in_answer.saturating_add(1);
        let alpha = (1.0 / (self.on_steps_in_answer as f32 + 2.0)).max(0.2);
        self.mean_tokens += alpha * (produced - self.mean_tokens);

        if is_half {
            if right >= self.half_depth {
                self.half_saturated = self.half_saturated.saturating_add(1);
                if self.half_saturated >= Self::PROMOTE_SATURATED_STEPS {
                    // Only promote back to `deepest` if full-block is within 1.1x of
                    // half-block's throughput ceiling (prevents crossing Vulkan's 4-6x
                    // batch=9 cliff on iGPUs where k=7 at 195ms crushes k=15 at 855ms!).
                    let ceiling_ratio = ((1 + self.deepest) as f32 / (1 + self.half_depth) as f32) * 1.1;
                    let full_can_beat_half = self.on_samples < 2
                        || self.half_samples < 2
                        || (self.on_step_s / self.half_step_s.max(1e-6)) < ceiling_ratio;
                    if full_can_beat_half {
                        self.using_half = false;
                        self.on_steps_in_answer = 0;
                        self.half_saturated = 0;
                        self.mean_tokens = produced.max(Self::INITIAL_MEAN_TOKENS);
                        return;
                    }
                    self.half_saturated = 0;
                }
            } else {
                self.half_saturated = 0;
            }
        }

        if self.on_steps_in_answer >= self.warmup_on_steps(active_step_s, active_samples)
            && active_samples >= 1
            && self.off_samples >= Self::BASELINE_SAMPLES
        {
            let speed_on = self.mean_tokens / active_step_s;
            let speed_off = 1.0 / self.off_step_s;
            if speed_on < Self::KEEP_ON_RATIO * speed_off {
                if !is_half && self.half_depth > 0 && guessed > self.half_depth {
                    // On MoE models, step down to half-block before giving up completely
                    // (only when the drafter actually produced more than `half_depth`
                    // tokens; if `block_size - 1 <= half_depth` already, rest immediately).
                    self.using_half = true;
                    self.on_steps_in_answer = 0;
                    self.half_saturated = 0;
                    self.mean_tokens = self.mean_tokens.min((1 + self.half_depth) as f32).max(2.5);
                } else {
                    self.resting = true;
                    self.resting_steps = 0;
                }
            }
        }
    }

    pub fn summary(&self) -> (u32, u32, f32, bool) {
        let on_ms = if self.using_half && self.half_samples > 0 {
            self.half_step_s
        } else {
            self.on_step_s
        };
        (
            (self.off_step_s * 1000.0).round() as u32,
            (on_ms * 1000.0).round() as u32,
            self.mean_tokens,
            self.resting,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Run `steps` steps on a pretend computer and return the depth it settled on
    /// and the share of steps spent there.
    fn settle(depth: &mut DraftDepth, steps: usize, chance: f32, seconds: impl Fn(usize, usize) -> f32) -> (usize, f32) {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut used = vec![0usize; depth.deepest() + 1];
        for step in 0..steps {
            let guessed = depth.next();
            let mut right = 0;
            while right < guessed {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                if (seed >> 40) as f32 / (1u64 << 24) as f32 >= chance {
                    break;
                }
                right += 1;
            }
            depth.learn(guessed, right, Some(seconds(guessed, step)));
            if step >= steps / 2 {
                used[guessed] += 1;
            }
        }
        let most = (0..used.len()).max_by_key(|&n| used[n]).unwrap();
        (most, used[most] as f32 / (steps - steps / 2) as f32)
    }

    #[test]
    fn guesses_deep_when_guesses_are_right_and_cheap() {
        let (depth, share) = settle(&mut DraftDepth::new(4), 400, 0.95, |n, _| 0.050 + 0.004 * n as f32);
        assert_eq!(depth, 4);
        assert!(share > 0.85, "{share}");
    }

    #[test]
    fn stops_guessing_when_it_does_not_pay() {
        let (depth, _) = settle(&mut DraftDepth::new(4), 400, 0.2, |n, _| 0.010 + 0.005 * n as f32);
        assert_eq!(depth, 0);
    }

    #[test]
    fn follows_a_change_from_chat_to_code() {
        let mut depth = DraftDepth::new(4);
        let time = |n: usize, _| 0.040 + 0.010 * n as f32;
        assert!(settle(&mut depth, 300, 0.5, time).0 <= 2);
        assert_eq!(settle(&mut depth, 100, 0.97, time).0, 4);
    }

    #[test]
    fn a_hiccup_does_not_rule_a_depth_out() {
        let (depth, _) = settle(&mut DraftDepth::new(2), 600, 0.9, |n, step| if step % 37 == 0 { 3.0 } else { 0.040 + 0.003 * n as f32 });
        assert_eq!(depth, 2);
    }

    #[test]
    fn a_big_card_goes_as_deep_as_the_text_allows() {
        let card = |n: usize, _| 0.010 + 0.0003 * n as f32;
        let mut depth = DraftDepth::new(10);
        assert!(settle(&mut depth, 400, 0.97, card).0 >= 9);
        depth.begin_answer();
        assert!((1..=5).contains(&settle(&mut depth, 400, 0.5, card).0));
    }

    #[test]
    fn a_processor_never_pays_for_the_deep_ones() {
        // Steps measured on a laptop: 80 ms alone, about 31 ms more for each guess.
        let mut depth = DraftDepth::new(10);
        let mut deepest = 0;
        for _ in 0..300 {
            let guessed = depth.next();
            deepest = deepest.max(guessed);
            depth.learn(guessed, 0, Some(0.080 + 0.031 * guessed as f32));
        }
        assert_eq!(depth.best(), 0);
        assert!(deepest <= 2, "{deepest}");
    }

    #[test]
    fn a_new_answer_forgets_the_text_but_not_the_computer() {
        let time = |n: usize, _| 0.080 + 0.031 * n as f32;
        let mut depth = DraftDepth::new(10);
        settle(&mut depth, 200, 0.2, time);
        assert_eq!(depth.best(), 0);
        let timed = depth.seconds.clone();
        depth.begin_answer();
        assert_eq!(depth.seconds, timed);
        assert!(settle(&mut depth, 60, 0.97, time).0 >= 3);
    }

    #[test]
    fn a_ceiling_of_one_or_none_is_fine() {
        assert!(settle(&mut DraftDepth::new(1), 50, 0.9, |_, _| 0.05).0 <= 1);
        assert_eq!(settle(&mut DraftDepth::new(0), 50, 0.9, |_, _| 0.05).0, 0);
    }

    #[test]
    fn the_fastest_computers_are_not_held_back() {
        let time = |n: usize, _| 0.010 + 0.0001 * n as f32;
        assert!(settle(&mut DraftDepth::new(32), 1500, 0.99, time).0 > 10);
        // The same computer writing chat gains nothing from going that deep.
        assert!(settle(&mut DraftDepth::new(32), 1500, 0.4, time).0 <= 6);
    }

    #[test]
    fn room_for_more_changes_nothing_on_a_slow_computer() {
        let time = |n: usize, _| 0.080 + 0.031 * n as f32;
        for chance in [0.2, 0.5, 0.9] {
            assert_eq!(settle(&mut DraftDepth::new(10), 400, chance, time).0, settle(&mut DraftDepth::new(32), 400, chance, time).0);
        }
    }

    #[test]
    fn chat_on_a_slow_computer_is_left_alone() {
        let mut depth = DraftDepth::new(32);
        settle(&mut depth, 60, 0.5, |n, _| 0.080 + 0.031 * n as f32);
        depth.begin_answer();
        let mut guesses = 0;
        for _ in 0..200 {
            let guessed = depth.next();
            guesses += guessed;
            depth.learn(guessed, 0, Some(0.080 + 0.031 * guessed as f32));
        }
        assert!(guesses <= 10, "{guesses}");
    }

    #[test]
    fn the_better_way_of_guessing_goes_first() {
        let mut helper = DraftDepth::new(32);
        let mut copied = DraftDepth::copied(6);
        assert!(copied.preferred_to(&helper));
        settle(&mut helper, 100, 0.95, |n, _| 0.080 + 0.031 * n as f32);
        settle(&mut copied, 100, 0.5, |n, _| 0.080 + 0.025 * n as f32);
        let chosen = (0..120).filter(|_| copied.preferred_to(&helper)).count();
        assert_eq!(chosen, 10);
        settle(&mut copied, 100, 0.98, |n, _| 0.080 + 0.025 * n as f32);
        assert!((0..120).all(|_| copied.preferred_to(&helper)));
    }

    // Step times measured on a laptop (Core Ultra 5 125U), in seconds.
    fn processor(n: usize, _: usize) -> f32 {
        *[0.072, 0.128, 0.175, 0.173, 0.227, 0.284].get(n).unwrap_or(&(0.030 * n as f32 + 0.150))
    }

    #[test]
    fn a_processor_skips_the_depth_that_brings_nothing() {
        let mut depth = DraftDepth::new(32);
        assert_eq!(settle(&mut depth, 300, 0.95, processor).0, 3);
    }

    #[test]
    fn silent_guesses_wake_it_up() {
        let mut depth = DraftDepth::new(32);
        settle(&mut depth, 200, 0.1, processor);
        depth.begin_answer();
        while depth.best() != 0 { depth.learn(1, 0, None); }
        let silent = (0..40).filter(|_| depth.wants_silent_guess()).count();
        assert!((8..=12).contains(&silent), "{silent}");
        for _ in 0..30 { depth.learn_silent(true); }
        assert!(depth.best() > 0);
        assert_eq!(settle(&mut depth, 60, 0.95, processor).0, 3);
    }

    #[test]
    fn silent_guesses_back_off_on_plain_chat_misses_and_snap_back_on_hit() {
        let mut depth = DraftDepth::new(32);
        settle(&mut depth, 200, 0.1, processor);
        depth.begin_answer();
        while depth.best() != 0 {
            depth.learn(1, 0, None);
        }
        // 300 resting plain-chat tokens with every silent guess missing:
        // backs off 8 -> 16 -> 32, cutting total silent draft calls well below 43 (old fixed 1/8).
        let mut probes = 0;
        for _ in 0..300 {
            if depth.wants_silent_guess() {
                probes += 1;
                depth.learn_silent(false);
            }
        }
        assert!(probes <= 20, "expected <= 20 backed-off probes in 300 steps, got {probes}");

        // A single silent hit resets the probe cadence back to SILENT_EVERY (8) immediately.
        depth.learn_silent(true);
        let until_next = (1..=32).find(|_| depth.wants_silent_guess());
        assert_eq!(until_next, Some(8));
    }

    #[test]
    fn copies_far_at_once_when_copying_is_right() {
        let mut copied = DraftDepth::copied(6);
        for _ in 0..3 { copied.learn(0, 0, Some(0.061)); copied.learn(6, 6, Some(0.100)); }
        assert_eq!(copied.next_copied(), 6);
        for _ in 0..30 { copied.learn(6, 0, Some(0.100)); }
        assert!(copied.next_copied() <= 2);
    }

    #[test]
    fn block_gate_stays_on_for_code_and_json() {
        // Measured Qwen 3.5 4B on T4: ~18 ms baseline, ~45 ms full DFlash block, ~10 tokens/step on code.
        let mut gate = BlockDraftGate::new(15);
        let mut on_count = 0;
        for _ in 0..40 {
            let g = gate.next();
            if g > 0 {
                on_count += 1;
                gate.learn(g, 9, Some(0.045));
            } else {
                gate.learn(0, 0, Some(0.018));
            }
        }
        assert!(!gate.is_resting());
        assert_eq!(on_count, 38); // 2 baseline samples + 38 full-block steps
    }

    #[test]
    fn block_gate_rests_on_slow_moe_plain_chat_and_snaps_back_on_for_code() {
        // Measured Gemma 4 26B-A4B MoE on L4: ~17.4 ms baseline, ~47 ms full block, ~2.1 tokens/step on chat
        // -> net speed 44.7 tok/s < 57.5 tok/s baseline -> must rest during prose!
        let mut gate = BlockDraftGate::new(15);
        for _ in 0..20 {
            let g = gate.next();
            if g > 0 {
                gate.learn(g, 1, Some(0.047)); // 2 tokens/step (below breakeven 2.7)
            } else {
                gate.learn(0, 0, Some(0.0174));
            }
        }
        assert!(gate.is_resting(), "should rest when MoE plain chat slows down");

        // Now the answer transitions into a code block (9 accepted = 10 tokens/step).
        // Within 24 resting tokens a probe fires and snaps DFlash right back ON.
        for _ in 0..30 {
            let g = gate.next();
            if g > 0 {
                gate.learn(g, 9, Some(0.047));
            } else {
                gate.learn(0, 0, Some(0.0174));
            }
        }
        assert!(!gate.is_resting(), "probe must snap DFlash back ON when code starts");
    }

    #[test]
    fn block_gate_new_answer_wakes_up_while_keeping_pc_timings() {
        let mut gate = BlockDraftGate::new(15);
        for _ in 0..12 {
            let g = gate.next();
            if g > 0 {
                gate.learn(g, 0, Some(0.050));
            } else {
                gate.learn(0, 0, Some(0.018));
            }
        }
        assert!(gate.is_resting());
        gate.begin_answer();
        assert!(!gate.is_resting());
        // Does not need to re-measure baseline steps on the next answer.
        assert_eq!(gate.next(), 15);
    }

    #[test]
    fn block_gate_cuts_probe_overhead_on_high_cost_ratio_cards() {
        // Measured Qwen 4 35B MoE on older Turing T4: off=26 ms, on=103 ms (4x verify cost).
        // High-cost ratio (>3x) should rest in 2 warmup steps and probe every 48 tokens.
        let mut gate = BlockDraftGate::new(15);
        for _ in 0..2 {
            assert_eq!(gate.next(), 0);
            gate.learn(0, 0, Some(0.026));
        }
        // Two low-acceptance full-block steps learn the 4x ratio and immediately rest.
        for _ in 0..2 {
            assert_eq!(gate.next(), 15);
            gate.learn(15, 1, Some(0.103));
        }
        assert!(gate.is_resting(), "4x verify ratio must rest after 2 warmup steps");
        // No probe should fire for the first 47 resting tokens; probe fires on token 48.
        for _ in 0..47 {
            assert_eq!(gate.next(), 0);
            gate.learn(0, 0, Some(0.026));
        }
        assert_eq!(gate.next(), 15);
    }

    #[test]
    fn block_gate_looks_less_often_when_a_block_is_dear_and_never_pays() {
        // Worked out from an RX 6600 on Vulkan, Qwen 3.5 4B: 17.5 ms plain, 115 ms a full block, about 2 tokens in chat.
        let mut gate = BlockDraftGate::new(15);
        let mut blocks_at = Vec::new();
        for step in 0..600 {
            let g = gate.next();
            if g > 0 {
                blocks_at.push(step);
                gate.learn(g, 1, Some(0.115));
            } else {
                gate.learn(0, 0, Some(0.0175));
            }
        }
        assert_eq!(blocks_at, [2, 3, 51, 147, 339, 531]);
        // A probe that pays turns the helper on again, and the next rest starts from the short wait.
        while gate.next() == 0 {
            gate.learn(0, 0, Some(0.0175));
        }
        gate.learn(15, 14, Some(0.115));
        assert!(!gate.is_resting());
        while !gate.is_resting() {
            gate.learn(15, 0, Some(0.115));
        }
        assert_eq!((1..).find(|_| gate.next() > 0), Some(48));
    }

    #[test]
    fn block_gate_moe_steps_down_to_half_block_and_wins_chat() {
        // Measured Qwen 4 35B MoE physics: off=26ms, full(15)=103ms (4x, touches ~70 experts),
        // half(7)=50ms (1.9x, touches ~35 experts). Chat gives 3.0 tokens/step:
        // full -> 29.1 tok/s < 38.5 tok/s baseline, so gate steps down to 7 -> 60.0 tok/s > 38.5!
        let mut gate = BlockDraftGate::with_half_slice(15, true);
        for _ in 0..2 {
            assert_eq!(gate.next(), 0);
            gate.learn(0, 0, Some(0.026));
        }
        // Two full-block warmup steps learn that 15 loses on chat -> step down to 7 (not 0!).
        for _ in 0..2 {
            assert_eq!(gate.next(), 15);
            gate.learn(15, 2, Some(0.103));
        }
        assert!(!gate.is_resting(), "MoE should step down to half-block instead of resting");
        assert_eq!(gate.active_depth(), 7);
        for _ in 0..20 {
            assert_eq!(gate.next(), 7);
            gate.learn(7, 2, Some(0.050)); // 3 tokens / 50ms = 60 tok/s >> 38.5 baseline
        }
        assert!(!gate.is_resting());
        assert_eq!(gate.active_depth(), 7);

        // Next answer remembers half-block is much cheaper on this MoE and starts at 7.
        gate.begin_answer();
        assert_eq!(gate.next(), 7);
    }

    #[test]
    fn block_gate_moe_promotes_half_to_full_on_code_burst() {
        let mut gate = BlockDraftGate::with_half_slice(15, true);
        for _ in 0..2 {
            gate.learn(0, 0, Some(0.026));
        }
        for _ in 0..2 {
            let g = gate.next();
            gate.learn(g, 1, Some(0.103));
        }
        assert_eq!(gate.active_depth(), 7);
        // Two consecutive saturated half-block steps (7/7 accepted) -> promote back to 15!
        for _ in 0..2 {
            assert_eq!(gate.next(), 7);
            gate.learn(7, 7, Some(0.050));
        }
        assert_eq!(gate.active_depth(), 15);
        assert_eq!(gate.next(), 15);
    }

    #[test]
    fn block_gate_moe_rests_when_even_half_block_loses_and_probes_half() {
        let mut gate = BlockDraftGate::with_half_slice(15, true);
        for _ in 0..2 {
            gate.learn(0, 0, Some(0.026));
        }
        // Full block fails -> steps down to 7
        for _ in 0..2 {
            let g = gate.next();
            gate.learn(g, 0, Some(0.110));
        }
        assert_eq!(gate.active_depth(), 7);
        // Half block also fails -> rests at 0
        for _ in 0..4 {
            let g = gate.next();
            if g == 0 {
                break;
            }
            gate.learn(g, 0, Some(0.060));
        }
        assert!(gate.is_resting());
        // While resting, probes use the cheaper half-block (7) instead of full (15).
        let probe = (0..64).find_map(|_| {
            let g = gate.next();
            (g > 0).then_some(g)
        });
        assert_eq!(probe, Some(7));
    }

    #[test]
    fn block_gate_moe_rests_when_drafter_block_size_is_below_half_depth() {
        // Real L4 case #1: Gemma 4 26B (`n_max=32`, compact `half_depth=7`) with 16-token DFlash
        // emitting 15 draft tokens steps down to compact `half_depth=7` (cutting MoE expert fanout),
        // then rests cleanly if even 7 loses!
        let mut gate26 = BlockDraftGate::with_half_slice(32, true);
        for _ in 0..2 {
            gate26.learn(0, 0, Some(0.016));
        }
        for _ in 0..4 {
            assert!(gate26.next() > 0);
            gate26.learn(15, 1, Some(0.046));
        }
        assert_eq!(gate26.active_depth(), 7, "26B DFlash at guessed=15 steps down to compact half_depth=7");
        for _ in 0..4 {
            let g = gate26.next();
            if g == 0 {
                break;
            }
            gate26.learn(g, 1, Some(0.040));
        }
        assert!(gate26.is_resting(), "26B DFlash must rest cleanly when even half_depth=7 loses");

        // Real L4 case #2: Qwen 4 35B (`n_max=16`, `half_depth=7`) with 8-token DFlash
        // emitting at most 7 draft tokens (`guessed=7 <= half_depth=7`). Must rest immediately!
        let mut gate35 = BlockDraftGate::with_half_slice(16, true);
        for _ in 0..2 {
            gate35.learn(0, 0, Some(0.021));
        }
        for _ in 0..4 {
            assert!(gate35.next() > 0);
            gate35.learn(7, 1, Some(0.060));
        }
        assert!(gate35.is_resting(), "Qwen4 35B DFlash with guessed=7 <= half_depth=7 must rest");
    }

    #[test]
    fn block_gate_refuses_to_promote_across_vulkan_batch9_cliff() {
        // Real laptop Intel Vulkan iGPU case (`Qwen 3.5 4B`):
        // off=90ms, k=15 full block=855ms (9.5x!), k=7 half block=195ms (4.4x cheaper!).
        // Even on 7/7 saturated JSON steps, must NEVER promote back across the 6x cliff!
        let mut gate = BlockDraftGate::with_half_slice(16, true);
        for _ in 0..2 {
            gate.learn(0, 0, Some(0.090));
        }
        for _ in 0..2 {
            let g = gate.next();
            gate.learn(g, 3, Some(0.855));
        }
        assert_eq!(gate.active_depth(), 7);
        for _ in 0..4 {
            assert_eq!(gate.next(), 7);
            gate.learn(7, 7, Some(0.195));
        }
        assert_eq!(gate.active_depth(), 7, "must stay at compact half_depth=7 below Vulkan cliff");
    }

    #[test]
    fn block_gate_will_probe_next_fires_only_on_pre_probe_resting_step() {
        // Normal ratio (2.7x < 3x -> probe_interval = 24): resting steps 1..22 have
        // will_probe_next() == false, step 23 has will_probe_next() == true, step 24 probes!
        let mut gate = BlockDraftGate::new(15);
        for _ in 0..2 {
            assert_eq!(gate.next(), 0);
            gate.learn(0, 0, Some(0.017));
        }
        for _ in 0..4 {
            assert_eq!(gate.next(), 15);
            gate.learn(15, 1, Some(0.046));
        }
        assert!(gate.is_resting());
        let mut woke_at = Vec::new();
        for step in 1..=24 {
            let g = gate.next();
            if g == 0 {
                if gate.will_probe_next() {
                    woke_at.push(step);
                }
                gate.learn(0, 0, Some(0.017));
            } else {
                assert_eq!(step, 24, "probe should fire on step 24");
                assert!(!gate.will_probe_next());
            }
        }
        assert_eq!(woke_at, vec![23], "must wake draft KV only on step 23 right before step 24 probe");
    }

    #[test]
    fn block_gate_high_ratio_rests_in_two_steps_even_if_first_step_untimed() {
        let mut gate = BlockDraftGate::new(15);
        for _ in 0..2 {
            assert_eq!(gate.next(), 0);
            gate.learn(0, 0, Some(0.095));
        }
        // Simulate first active step untimed (`first_step = true` -> `seconds = None`),
        // second active step timed at 350ms (3.68x ratio > 3.0x): must still rest in 2 steps!
        assert_eq!(gate.next(), 15);
        gate.learn(15, 1, None);
        assert!(!gate.is_resting());
        assert_eq!(gate.next(), 15);
        gate.learn(15, 1, Some(0.350));
        assert!(gate.is_resting(), "high-ratio laptop must rest in 2 steps even when step 1 is untimed");
    }

    #[test]
    fn block_gate_schmitt_trigger_prevents_chatter_on_borderline_chat_probes() {
        // Measured L4 Gemma 4 26B: off=17ms (58.8 tok/s), on=48ms (breakeven=2.82 tok).
        // A borderline probe producing 3 tokens (62.5 tok/s = 1.06x < 1.12x WAKE_UP_RATIO)
        // must NOT snap DFlash back ON, while real code (6+ tokens = 2.1x) wakes immediately.
        let mut gate = BlockDraftGate::new(15);
        for _ in 0..2 {
            assert_eq!(gate.next(), 0);
            gate.learn(0, 0, Some(0.017));
        }
        for _ in 0..4 {
            assert_eq!(gate.next(), 15);
            gate.learn(15, 1, Some(0.048));
        }
        assert!(gate.is_resting());
        while gate.next() == 0 {
            gate.learn(0, 0, Some(0.017));
        }
        // Borderline probe (2 accepted -> 3 tokens = 1.06x): stays resting!
        gate.learn(15, 2, Some(0.048));
        assert!(gate.is_resting(), "1.06x borderline probe must not wake gate and chatter");
        while gate.next() == 0 {
            gate.learn(0, 0, Some(0.017));
        }
        // Real code burst (5 accepted -> 6 tokens = 2.12x): wakes immediately!
        gate.learn(15, 5, Some(0.048));
        assert!(!gate.is_resting(), "real code burst must wake gate immediately");
    }
}
