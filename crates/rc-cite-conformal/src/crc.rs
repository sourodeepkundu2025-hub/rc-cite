//! Exact finite-sample Split-Conformal Risk Control (`CRC`) threshold calibrator
//! following Angelopoulos, Bates, Fisch, Lei, & Schuster (ICLR 2024):
//!
//! $$\hat{\lambda}(\alpha) = \inf\left\{\lambda \in \Lambda : \frac{n}{n+1}\hat{R}_n(\lambda) + \frac{1}{n+1} \le \alpha\right\}$$
//!
//! Under exchangeability of calibration and test claims, $\mathbb{E}[L_{\text{test}}(\hat{\lambda}(\alpha))] \le \alpha$
//! for any finite $n$ and any underlying verifier quality.

use serde::{Deserialize, Serialize};

use rc_cite_core::text::{round6, sha256_hex};

use crate::stats::SplitMix64;

/// A single labeled calibration or evaluation item produced by a citation verifier.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationSample {
    pub id: String,
    /// Raw hybrid/baseline verifier score. Ignored when `vetoed || conflict` is true.
    pub score: f64,
    /// Ground truth binary support (`true` for `SUPPORTS`, `false` for `CONTRADICTS`/`NEI`/`CONFLICT`).
    pub is_supported: bool,
    /// `true` if D4/D5 invariant engine issued a hard veto (forces rejection at all finite thresholds).
    #[serde(default)]
    pub vetoed: bool,
    /// `true` if cross-evidence conflict detector triggered abstention.
    #[serde(default)]
    pub conflict: bool,
}

impl CalibrationSample {
    pub fn effective_score(&self) -> f64 {
        if self.vetoed || self.conflict || !self.score.is_finite() {
            f64::NEG_INFINITY
        } else {
            self.score
        }
    }

    pub fn is_eligible(&self) -> bool {
        !self.vetoed && !self.conflict && self.score.is_finite()
    }
}

/// Output of finite-sample Split-Conformal Risk Control calibration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CrcCalibrationResult {
    pub alpha: f64,
    pub n_cal: usize,
    /// Whether `1 / (n_cal + 1) <= alpha` (the theoretical minimum finite-sample CRC risk bound).
    pub feasible: bool,
    /// Calibrated acceptance threshold $\hat{\lambda}(\alpha)$ under strict acceptance `score > lambda_hat`.
    /// `None` denotes $+\infty$ (full abstention).
    pub lambda_hat: Option<f64>,
    pub lambda_hat_display: String,
    pub empirical_cal_risk: f64,
    pub conformal_upper_bound: f64,
    pub cal_coverage: f64,
    pub cal_supported_recall: f64,
    pub logical_hash: String,
}

impl CrcCalibrationResult {
    /// Nested monotone acceptance rule $\mathcal{A}_{\hat{\lambda}}(c, E)$:
    /// accepts iff not vetoed, not in conflict, and score strictly exceeds $\hat{\lambda}(\alpha)$
    /// (making the per-claim loss right-continuous in $\lambda$ for exact finite-sample infimum).
    pub fn accepts(&self, sample: &CalibrationSample) -> bool {
        if !sample.is_eligible() {
            return false;
        }
        match self.lambda_hat {
            Some(lam) => sample.score > lam,
            None => false,
        }
    }
}

/// Evaluation of a calibrated CRC threshold on a strictly disjoint test split.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CrcEvaluationResult {
    pub alpha: f64,
    pub n_test: usize,
    pub lambda_hat: Option<f64>,
    pub accepted_count: usize,
    pub false_citation_count: usize,
    /// Marginal false-citation rate $\frac{1}{n_{\text{test}}}\sum L_i(\hat{\lambda})$ (guaranteed $\le \alpha$ in expectation under exchangeability).
    pub empirical_test_risk: f64,
    /// Conditional selective error rate among accepted claims (`false_cites / accepted`).
    pub selective_risk: f64,
    pub coverage: f64,
    pub supported_recall: f64,
    pub wrong_citation_prevention_rate: f64,
}

/// Compute exact Angelopoulos et al. (ICLR 2024) Split-Conformal Risk Control threshold $\hat{\lambda}(\alpha)$.
pub fn calibrate_crc(samples: &[CalibrationSample], alpha: f64) -> CrcCalibrationResult {
    let n = samples.len();
    if n == 0 {
        return build_cal_result(alpha, 0, false, None, 0.0, 1.0, 0.0, 0.0);
    }

    let n_f = n as f64;
    let min_possible_bound = 1.0 / (n_f + 1.0);
    let feasible = min_possible_bound <= alpha + 1e-12;

    if !feasible {
        return build_cal_result(alpha, n, false, None, 0.0, min_possible_bound, 0.0, 0.0);
    }

    // O(n log n) exact scan over eligible calibration samples sorted by score ascending.
    let mut eligible: Vec<(f64, bool)> = samples
        .iter()
        .filter(|s| s.is_eligible())
        .map(|s| (s.score, s.is_supported))
        .collect();
    if eligible.is_empty() {
        return build_cal_result(alpha, n, true, None, 0.0, min_possible_bound, 0.0, 0.0);
    }
    eligible.sort_by(|a, b| a.0.total_cmp(&b.0));

    let total_supported = samples.iter().filter(|s| s.is_supported).count();
    let mut rem_accepted = eligible.len();
    let mut rem_true = eligible.iter().filter(|&&(_, sup)| sup).count();
    let mut rem_false = rem_accepted - rem_true;

    // Candidate 0: threshold strictly below minimum observed score (accepts all eligible).
    // Compute an exact IEEE-754 f64 value guaranteed strictly less than `eligible[0].0`.
    let min_score = eligible[0].0;
    let step = (min_score.abs() * 1e-6).max(1e-6);
    let mut first_lam = min_score - step;
    if first_lam >= min_score {
        first_lam = f64::from_bits(if min_score >= 0.0 {
            if min_score == 0.0 {
                (-f64::MIN_POSITIVE).to_bits()
            } else {
                min_score.to_bits() - 1
            }
        } else {
            min_score.to_bits() + 1
        });
    }
    let r_hat0 = rem_false as f64 / n_f;
    let crc_bound0 = (rem_false + 1) as f64 / (n_f + 1.0);
    if crc_bound0 <= alpha + 1e-12 {
        let cov = rem_accepted as f64 / n_f;
        let rec = if total_supported == 0 {
            0.0
        } else {
            rem_true as f64 / total_supported as f64
        };
        return build_cal_result(
            alpha,
            n,
            true,
            Some(first_lam),
            r_hat0,
            crc_bound0,
            cov,
            rec,
        );
    }

    // Scan ascending exact score plateaus: setting `lam = plateau_val` drops all samples
    // with `score <= plateau_val` under strict acceptance `score > lam`. Grouping strictly
    // by exact IEEE-754 equality (and returning the exact unrounded `f64` value) ensures
    // `rem_false` is bit-exact on rational plateaus (e.g. 5/6, 19/22) and arbitrarily close
    // clusters (e.g. 1e-12 apart), preserving Theorem 1 strictly.
    let mut idx = 0usize;
    while idx < eligible.len() {
        let score_val = eligible[idx].0;
        while idx < eligible.len() && eligible[idx].0 == score_val {
            rem_accepted -= 1;
            if eligible[idx].1 {
                rem_true -= 1;
            } else {
                rem_false -= 1;
            }
            idx += 1;
        }
        let r_hat = rem_false as f64 / n_f;
        let crc_bound = (rem_false + 1) as f64 / (n_f + 1.0);
        if crc_bound <= alpha + 1e-12 {
            let cov = rem_accepted as f64 / n_f;
            let rec = if total_supported == 0 {
                0.0
            } else {
                rem_true as f64 / total_supported as f64
            };
            return build_cal_result(alpha, n, true, Some(score_val), r_hat, crc_bound, cov, rec);
        }
    }

    // Fallback: abstain on all claims (risk = 0, bound = 1/(n+1) <= alpha)
    build_cal_result(alpha, n, true, None, 0.0, min_possible_bound, 0.0, 0.0)
}

#[allow(clippy::too_many_arguments)]
fn build_cal_result(
    alpha: f64,
    n_cal: usize,
    feasible: bool,
    lambda_hat: Option<f64>,
    empirical_cal_risk: f64,
    conformal_upper_bound: f64,
    cal_coverage: f64,
    cal_supported_recall: f64,
) -> CrcCalibrationResult {
    // Preserve exact IEEE-754 `f64` precision for `lambda_hat` (NEVER round downward with `round6`,
    // which breaks strict `score > lambda_hat` on non-dyadic rational plateaus like 5/6 or 19/22!).
    let lambda_hat_exact = lambda_hat.map(|v| if v == 0.0 { 0.0 } else { v });
    let lambda_hat_display = match lambda_hat_exact {
        Some(v) => format!("{v:.6}"),
        None => "+inf (abstain_all)".to_string(),
    };

    #[derive(Serialize)]
    struct CanonicalCrc {
        alpha: f64,
        n_cal: usize,
        feasible: bool,
        lambda_hat_bits: Option<u64>,
        empirical_cal_risk: f64,
        conformal_upper_bound: f64,
        cal_coverage: f64,
        cal_supported_recall: f64,
    }

    let canon = CanonicalCrc {
        alpha: round6(alpha),
        n_cal,
        feasible,
        lambda_hat_bits: lambda_hat_exact.map(f64::to_bits),
        empirical_cal_risk: round6(empirical_cal_risk),
        conformal_upper_bound: round6(conformal_upper_bound),
        cal_coverage: round6(cal_coverage),
        cal_supported_recall: round6(cal_supported_recall),
    };
    let hash_bytes = serde_json::to_vec(&canon).unwrap_or_default();
    let logical_hash = sha256_hex(&hash_bytes);

    CrcCalibrationResult {
        alpha: round6(alpha),
        n_cal,
        feasible,
        lambda_hat: lambda_hat_exact,
        lambda_hat_display,
        empirical_cal_risk: round6(empirical_cal_risk),
        conformal_upper_bound: round6(conformal_upper_bound),
        cal_coverage: round6(cal_coverage),
        cal_supported_recall: round6(cal_supported_recall),
        logical_hash,
    }
}

/// Evaluate a calibrated CRC threshold on a strictly disjoint test set.
pub fn evaluate_crc_on_split(
    test_samples: &[CalibrationSample],
    cal: &CrcCalibrationResult,
) -> CrcEvaluationResult {
    let n = test_samples.len();
    if n == 0 {
        return CrcEvaluationResult {
            alpha: cal.alpha,
            n_test: 0,
            lambda_hat: cal.lambda_hat,
            accepted_count: 0,
            false_citation_count: 0,
            empirical_test_risk: 0.0,
            selective_risk: 0.0,
            coverage: 0.0,
            supported_recall: 0.0,
            wrong_citation_prevention_rate: 1.0,
        };
    }

    let mut accepted = 0usize;
    let mut false_cites = 0usize;
    let mut true_cites = 0usize;
    let mut total_supported = 0usize;
    let mut total_not_supported = 0usize;

    for s in test_samples {
        if s.is_supported {
            total_supported += 1;
        } else {
            total_not_supported += 1;
        }
        if cal.accepts(s) {
            accepted += 1;
            if s.is_supported {
                true_cites += 1;
            } else {
                false_cites += 1;
            }
        }
    }

    let n_f = n as f64;
    let empirical_test_risk = false_cites as f64 / n_f;
    let selective_risk = if accepted == 0 {
        0.0
    } else {
        false_cites as f64 / accepted as f64
    };
    let coverage = accepted as f64 / n_f;
    let supported_recall = if total_supported == 0 {
        0.0
    } else {
        true_cites as f64 / total_supported as f64
    };
    let wrong_citation_prevention_rate = if total_not_supported == 0 {
        1.0
    } else {
        (total_not_supported - false_cites) as f64 / total_not_supported as f64
    };

    CrcEvaluationResult {
        alpha: cal.alpha,
        n_test: n,
        lambda_hat: cal.lambda_hat,
        accepted_count: accepted,
        false_citation_count: false_cites,
        empirical_test_risk: round6(empirical_test_risk),
        selective_risk: round6(selective_risk),
        coverage: round6(coverage),
        supported_recall: round6(supported_recall),
        wrong_citation_prevention_rate: round6(wrong_citation_prevention_rate),
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MonteCarloAlphaSummary {
    pub alpha: f64,
    pub num_splits: usize,
    pub n_cal: usize,
    pub n_test: usize,
    pub mean_empirical_test_risk: f64,
    /// Unbiased sample standard deviation (`ddof = 1`) across `num_splits` splits.
    pub std_empirical_test_risk: f64,
    /// Standard error of the Monte Carlo mean (`std_empirical_test_risk / sqrt(num_splits)`).
    pub se_empirical_test_risk: f64,
    /// Standardized excess `(mean_empirical_test_risk - alpha) / se_empirical_test_risk` (negative means strictly below alpha).
    pub z_excess_over_alpha: f64,
    pub max_empirical_test_risk: f64,
    pub mean_coverage: f64,
    pub std_coverage: f64,
    pub mean_wrong_citation_prevention: f64,
    pub mean_lambda_hat: Option<f64>,
    pub splits_within_alpha: usize,
    /// True iff `mean_empirical_test_risk <= alpha + 1.96 * se_empirical_test_risk` (no statistically
    /// significant exceedance of nominal risk budget alpha at the one-sided 97.5% level).
    pub guarantee_holds_in_expectation: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MonteCarloAuditReport {
    pub seed: u64,
    pub num_splits: usize,
    pub total_pool_size: usize,
    pub cal_size: usize,
    pub test_size: usize,
    pub results: Vec<MonteCarloAlphaSummary>,
}

/// Perform repeated disjoint random calibration/test splits over an exchangeable pool
/// to empirically verify Angelopoulos et al. (ICLR 2024) finite-sample risk control
/// $\mathbb{E}[L_{\text{test}}(\hat{\lambda}(\alpha))] \le \alpha$.
pub fn monte_carlo_exchangeability_audit(
    pool: &[CalibrationSample],
    alphas: &[f64],
    num_splits: usize,
    cal_size: usize,
    seed: u64,
) -> MonteCarloAuditReport {
    let n_total = pool.len();
    let effective_cal = cal_size.min(n_total.saturating_sub(1));
    let test_size = n_total.saturating_sub(effective_cal);
    let mut rng = SplitMix64::new(seed);

    let mut indices: Vec<usize> = (0..n_total).collect();
    let mut split_orderings: Vec<Vec<usize>> = Vec::with_capacity(num_splits);
    for _ in 0..num_splits {
        rng.shuffle(&mut indices);
        split_orderings.push(indices.clone());
    }

    let mut results = Vec::with_capacity(alphas.len());

    for &alpha in alphas {
        let mut risks = Vec::with_capacity(num_splits);
        let mut covs = Vec::with_capacity(num_splits);
        let mut prevs = Vec::with_capacity(num_splits);
        let mut lambdas = Vec::new();
        let mut within = 0usize;

        for perm in &split_orderings {
            let cal_slice: Vec<CalibrationSample> = perm[..effective_cal]
                .iter()
                .map(|&i| pool[i].clone())
                .collect();
            let test_slice: Vec<CalibrationSample> = perm[effective_cal..]
                .iter()
                .map(|&i| pool[i].clone())
                .collect();

            let cal = calibrate_crc(&cal_slice, alpha);
            let eval = evaluate_crc_on_split(&test_slice, &cal);

            risks.push(eval.empirical_test_risk);
            covs.push(eval.coverage);
            prevs.push(eval.wrong_citation_prevention_rate);
            if let Some(lam) = cal.lambda_hat {
                lambdas.push(lam);
            }
            if eval.empirical_test_risk <= alpha + 1e-9 {
                within += 1;
            }
        }

        let (mean_risk, std_risk) = mean_and_sample_std(&risks);
        let se_risk = if risks.is_empty() {
            0.0
        } else {
            std_risk / (risks.len() as f64).sqrt()
        };
        let z_excess = if se_risk > 1e-12 {
            (mean_risk - alpha) / se_risk
        } else if mean_risk <= alpha + 1e-12 {
            0.0
        } else {
            f64::INFINITY
        };
        let (mean_cov, std_cov) = mean_and_sample_std(&covs);
        let (mean_prev, _) = mean_and_sample_std(&prevs);
        let max_risk = risks.iter().copied().fold(0.0f64, f64::max);
        let mean_lambda_hat = if lambdas.is_empty() {
            None
        } else {
            Some(round6(lambdas.iter().sum::<f64>() / lambdas.len() as f64))
        };

        results.push(MonteCarloAlphaSummary {
            alpha: round6(alpha),
            num_splits,
            n_cal: effective_cal,
            n_test: test_size,
            mean_empirical_test_risk: round6(mean_risk),
            std_empirical_test_risk: round6(std_risk),
            se_empirical_test_risk: round6(se_risk),
            z_excess_over_alpha: if z_excess.is_finite() {
                round6(z_excess)
            } else {
                999.0
            },
            max_empirical_test_risk: round6(max_risk),
            mean_coverage: round6(mean_cov),
            std_coverage: round6(std_cov),
            mean_wrong_citation_prevention: round6(mean_prev),
            mean_lambda_hat,
            splits_within_alpha: within,
            guarantee_holds_in_expectation: mean_risk <= alpha + 1.96 * se_risk + 1e-9,
        });
    }

    MonteCarloAuditReport {
        seed,
        num_splits,
        total_pool_size: n_total,
        cal_size: effective_cal,
        test_size,
        results,
    }
}

fn mean_and_sample_std(xs: &[f64]) -> (f64, f64) {
    if xs.is_empty() {
        return (0.0, 0.0);
    }
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    if xs.len() < 2 {
        return (mean, 0.0);
    }
    // Unbiased sample variance (`ddof = 1`).
    let var = xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0);
    (mean, var.sqrt())
}
