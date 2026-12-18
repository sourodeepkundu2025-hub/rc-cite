//! Shared statistical evaluation primitives:
//! - Deterministic `SplitMix64` PRNG (zero external RNG version drift)
//! - Paired query/claim-unit bootstrap resampling (`B = 2,000`, seed `42`, 95% CI, two-sided p-value)
//! - 5-rep warm median +/- IQR `p50/p95/p99` latency + QPS + OS peak RSS MiB benchmarking.

use std::time::Instant;

use serde::{Deserialize, Serialize};

use rc_cite_core::text::round6;

/// Deterministic 64-bit SplitMix64 PRNG.
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }

    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BootstrapResult {
    pub metric: String,
    pub point_candidate: f64,
    pub point_baseline: f64,
    pub delta: f64,
    pub ci_95_lo: f64,
    pub ci_95_hi: f64,
    pub p_value_two_sided: f64,
    pub resamples: usize,
    pub seed: u64,
    pub ci_excludes_zero: bool,
}

/// Paired claim-unit bootstrap resampling (`B = 2,000`, fixed seed `42`).
/// `eval_pair(indices)` returns `(candidate_value, baseline_value)` on the same resampled units.
pub fn paired_bootstrap<F>(
    n_units: usize,
    resamples: usize,
    seed: u64,
    metric_name: &str,
    eval_pair: F,
) -> BootstrapResult
where
    F: Fn(&[usize]) -> (f64, f64),
{
    if n_units == 0 || resamples == 0 {
        return BootstrapResult {
            metric: metric_name.to_string(),
            point_candidate: 0.0,
            point_baseline: 0.0,
            delta: 0.0,
            ci_95_lo: 0.0,
            ci_95_hi: 0.0,
            p_value_two_sided: 1.0,
            resamples,
            seed,
            ci_excludes_zero: false,
        };
    }

    let full_indices: Vec<usize> = (0..n_units).collect();
    let (point_cand, point_base) = eval_pair(&full_indices);
    let point_delta = point_cand - point_base;

    let mut rng = SplitMix64::new(seed);
    let mut sample_idx = vec![0usize; n_units];
    let mut deltas = Vec::with_capacity(resamples);
    let mut count_le_zero = 0usize;
    let mut count_ge_zero = 0usize;

    for _ in 0..resamples {
        for slot in &mut sample_idx {
            *slot = rng.next_usize(n_units);
        }
        let (c, b) = eval_pair(&sample_idx);
        let d = c - b;
        if d <= 0.0 {
            count_le_zero += 1;
        }
        if d >= 0.0 {
            count_ge_zero += 1;
        }
        deltas.push(d);
    }

    deltas.sort_by(f64::total_cmp);
    let lo = percentile_sorted(&deltas, 0.025);
    let hi = percentile_sorted(&deltas, 0.975);

    // Two-sided bootstrap p-value with +1 continuity correction
    let min_tail = count_le_zero.min(count_ge_zero);
    let p_val = ((2.0 * (min_tail as f64 + 1.0)) / (resamples as f64 + 1.0)).min(1.0);
    let ci_excludes_zero = lo > 0.0 || hi < 0.0;

    BootstrapResult {
        metric: metric_name.to_string(),
        point_candidate: round6(point_cand),
        point_baseline: round6(point_base),
        delta: round6(point_delta),
        ci_95_lo: round6(lo),
        ci_95_hi: round6(hi),
        p_value_two_sided: round6(p_val),
        resamples,
        seed,
        ci_excludes_zero,
    }
}

/// Exact two-sided McNemar binomial test on paired binary indicators.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McNemarResult {
    pub metric: String,
    pub n_total: usize,
    pub candidate_rate: f64,
    pub baseline_rate: f64,
    pub delta: f64,
    /// Discordant count: candidate == true, baseline == false.
    pub b_cand_only: usize,
    /// Discordant count: candidate == false, baseline == true.
    pub c_base_only: usize,
    pub p_value_exact_two_sided: f64,
}

fn log_factorial(n: usize) -> f64 {
    (2..=n).map(|k| (k as f64).ln()).sum()
}

/// Compute exact two-sided McNemar binomial p-value for paired binary vectors.
pub fn mcnemar_exact_test(
    metric: &str,
    candidate_flags: &[bool],
    baseline_flags: &[bool],
) -> McNemarResult {
    let n = candidate_flags.len().min(baseline_flags.len());
    let mut cand_pos = 0usize;
    let mut base_pos = 0usize;
    let mut b = 0usize;
    let mut c = 0usize;
    for i in 0..n {
        if candidate_flags[i] {
            cand_pos += 1;
        }
        if baseline_flags[i] {
            base_pos += 1;
        }
        match (candidate_flags[i], baseline_flags[i]) {
            (true, false) => b += 1,
            (false, true) => c += 1,
            _ => {}
        }
    }
    let m = b + c;
    let p_val = if m == 0 {
        1.0
    } else {
        let k_min = b.min(c);
        let log_n_fact = log_factorial(m);
        let log_half_m = -(m as f64) * std::f64::consts::LN_2;
        let mut tail = 0.0f64;
        for k in 0..=k_min {
            let log_p = log_n_fact - log_factorial(k) - log_factorial(m - k) + log_half_m;
            tail += log_p.exp();
        }
        (2.0 * tail).min(1.0)
    };
    let n_f = n.max(1) as f64;
    let cand_rate = cand_pos as f64 / n_f;
    let base_rate = base_pos as f64 / n_f;
    McNemarResult {
        metric: metric.to_string(),
        n_total: n,
        candidate_rate: round6(cand_rate),
        baseline_rate: round6(base_rate),
        delta: round6(cand_rate - base_rate),
        b_cand_only: b,
        c_base_only: c,
        p_value_exact_two_sided: round6(p_val),
    }
}

/// Single entry in a Holm-Bonferroni step-down multiplicity-adjusted test family.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HolmBonferroniEntry {
    pub test_name: String,
    pub raw_p_value: f64,
    pub p_value_holm_bonferroni: f64,
    pub significant_at_005: bool,
}

/// Exact step-down Holm-Bonferroni multiplicity adjustment preserving original input order.
pub fn holm_bonferroni_adjust(tests: &[(&str, f64)]) -> Vec<HolmBonferroniEntry> {
    let m = tests.len();
    if m == 0 {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| tests[a].1.total_cmp(&tests[b].1).then_with(|| a.cmp(&b)));

    let mut adjusted = vec![1.0f64; m];
    let mut running_max = 0.0f64;
    for (rank, &orig_idx) in order.iter().enumerate() {
        let mult = (m - rank) as f64;
        let p_adj = (tests[orig_idx].1 * mult).min(1.0);
        if p_adj > running_max {
            running_max = p_adj;
        }
        adjusted[orig_idx] = running_max;
    }

    tests
        .iter()
        .enumerate()
        .map(|(i, &(name, raw_p))| HolmBonferroniEntry {
            test_name: name.to_string(),
            raw_p_value: round6(raw_p),
            p_value_holm_bonferroni: round6(adjusted[i]),
            significant_at_005: adjusted[i] < 0.05,
        })
        .collect()
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = p.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = pos - lo as f64;
        sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }
}

fn median_and_iqr(values: &[f64]) -> (f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0);
    }
    let mut s = values.to_vec();
    s.sort_by(f64::total_cmp);
    let med = percentile_sorted(&s, 0.50);
    let q1 = percentile_sorted(&s, 0.25);
    let q3 = percentile_sorted(&s, 0.75);
    (med, (q3 - q1).max(0.0))
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LatencySummary {
    pub warmup_reps: usize,
    pub timed_reps: usize,
    pub n_items: usize,
    pub p50_ms_median: f64,
    pub p50_ms_iqr: f64,
    pub p95_ms_median: f64,
    pub p95_ms_iqr: f64,
    pub p99_ms_median: f64,
    pub p99_ms_iqr: f64,
    pub qps_median: f64,
    pub qps_iqr: f64,
    pub peak_rss_mib: f64,
    pub per_rep_p50_ms: Vec<f64>,
    pub per_rep_p95_ms: Vec<f64>,
    pub per_rep_p99_ms: Vec<f64>,
}

/// Query current OS physical RSS in MiB using safe `memory-stats`.
pub fn current_rss_mib() -> f64 {
    memory_stats::memory_stats()
        .map(|s| s.physical_mem as f64 / (1024.0 * 1024.0))
        .unwrap_or(0.0)
}

/// Shared cross-suite latency harness: 1 full untimed warmup pass followed by
/// 5 independent timed repetitions reporting median +/- IQR (`Q3 - Q1`) across
/// reps for `p50`, `p95`, `p99` (ms), throughput (`QPS`), and OS peak RSS (MiB).
pub fn benchmark_latency_5rep<F>(n_items: usize, mut run_item: F) -> LatencySummary
where
    F: FnMut(usize),
{
    let warmup_reps = 1usize;
    let timed_reps = 5usize;

    if n_items == 0 {
        return LatencySummary {
            warmup_reps,
            timed_reps,
            n_items: 0,
            p50_ms_median: 0.0,
            p50_ms_iqr: 0.0,
            p95_ms_median: 0.0,
            p95_ms_iqr: 0.0,
            p99_ms_median: 0.0,
            p99_ms_iqr: 0.0,
            qps_median: 0.0,
            qps_iqr: 0.0,
            peak_rss_mib: round6(current_rss_mib()),
            per_rep_p50_ms: Vec::new(),
            per_rep_p95_ms: Vec::new(),
            per_rep_p99_ms: Vec::new(),
        };
    }

    // 1 untimed full warmup pass
    for i in 0..n_items {
        run_item(i);
    }

    let mut peak_rss = current_rss_mib();
    let mut rep_p50 = Vec::with_capacity(timed_reps);
    let mut rep_p95 = Vec::with_capacity(timed_reps);
    let mut rep_p99 = Vec::with_capacity(timed_reps);
    let mut rep_qps = Vec::with_capacity(timed_reps);
    let mut per_item_ms = vec![0.0f64; n_items];

    for _ in 0..timed_reps {
        let rep_start = Instant::now();
        for (i, slot) in per_item_ms.iter_mut().enumerate() {
            let t0 = Instant::now();
            run_item(i);
            *slot = t0.elapsed().as_secs_f64() * 1_000.0;
        }
        let rep_secs = rep_start.elapsed().as_secs_f64().max(1e-9);
        per_item_ms.sort_by(f64::total_cmp);

        rep_p50.push(round6(percentile_sorted(&per_item_ms, 0.50)));
        rep_p95.push(round6(percentile_sorted(&per_item_ms, 0.95)));
        rep_p99.push(round6(percentile_sorted(&per_item_ms, 0.99)));
        rep_qps.push(round6(n_items as f64 / rep_secs));

        let rss = current_rss_mib();
        if rss > peak_rss {
            peak_rss = rss;
        }
    }

    let (p50_med, p50_iqr) = median_and_iqr(&rep_p50);
    let (p95_med, p95_iqr) = median_and_iqr(&rep_p95);
    let (p99_med, p99_iqr) = median_and_iqr(&rep_p99);
    let (qps_med, qps_iqr) = median_and_iqr(&rep_qps);

    LatencySummary {
        warmup_reps,
        timed_reps,
        n_items,
        p50_ms_median: round6(p50_med),
        p50_ms_iqr: round6(p50_iqr),
        p95_ms_median: round6(p95_med),
        p95_ms_iqr: round6(p95_iqr),
        p99_ms_median: round6(p99_med),
        p99_ms_iqr: round6(p99_iqr),
        qps_median: round6(qps_med),
        qps_iqr: round6(qps_iqr),
        peak_rss_mib: round6(peak_rss),
        per_rep_p50_ms: rep_p50,
        per_rep_p95_ms: rep_p95,
        per_rep_p99_ms: rep_p99,
    }
}
