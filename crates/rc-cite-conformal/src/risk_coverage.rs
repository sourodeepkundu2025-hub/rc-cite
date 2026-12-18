//! Selective prediction Risk-Coverage curves, exact tie-invariant AURC, E-AURC,
//! Coverage@alpha, and Wrong-Citation Prevention Rate (`geifman2017selective`).

use serde::{Deserialize, Serialize};

use rc_cite_core::text::round6;

use crate::crc::CalibrationSample;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RiskCoveragePoint {
    pub coverage: f64,
    pub selective_risk: f64,
    pub marginal_risk: f64,
    pub threshold: Option<f64>,
    pub accepted: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoverageAtAlpha {
    pub alpha: f64,
    pub coverage: f64,
    pub empirical_marginal_risk: f64,
    pub selective_risk: f64,
    pub threshold: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RiskCoverageSummary {
    pub n_samples: usize,
    pub n_supported: usize,
    pub n_not_supported: usize,
    pub base_error_rate: f64,
    /// Exact tie-averaged Area Under the Risk-Coverage curve (lower is better).
    pub aurc: f64,
    /// Discrete finite-sample oracle AURC (minimum achievable for this class balance).
    pub aurc_oracle: f64,
    /// Excess AURC = `AURC - AURC_oracle >= 0` (lower is better).
    pub e_aurc: f64,
    pub coverage_at_alpha: Vec<CoverageAtAlpha>,
    pub curve: Vec<RiskCoveragePoint>,
}

/// Compute exact tie-averaged AURC, E-AURC, Coverage@alpha, and Risk-Coverage curve.
pub fn compute_risk_coverage(samples: &[CalibrationSample], alphas: &[f64]) -> RiskCoverageSummary {
    let n = samples.len();
    if n == 0 {
        return RiskCoverageSummary {
            n_samples: 0,
            n_supported: 0,
            n_not_supported: 0,
            base_error_rate: 0.0,
            aurc: 0.0,
            aurc_oracle: 0.0,
            e_aurc: 0.0,
            coverage_at_alpha: Vec::new(),
            curve: Vec::new(),
        };
    }

    let n_supported = samples.iter().filter(|s| s.is_supported).count();
    let n_not_supported = n - n_supported;
    let base_error_rate = n_not_supported as f64 / n as f64;

    // Sort by effective_score descending; tie-break deterministically by id.
    let mut ranked: Vec<&CalibrationSample> = samples.iter().collect();
    ranked.sort_by(|a, b| {
        b.effective_score()
            .total_cmp(&a.effective_score())
            .then_with(|| a.id.cmp(&b.id))
    });

    // Assign exact tie-averaged per-item error so tied scores (e.g. lexical coverage plateaus
    // or `-inf` veto blocks) are completely invariant to tie order!
    let mut tie_errors = vec![0.0f64; n];
    let mut i = 0usize;
    while i < n {
        let s_i = ranked[i].effective_score();
        let mut j = i + 1;
        while j < n {
            let s_j = ranked[j].effective_score();
            let same = (s_i.is_infinite() && s_j.is_infinite() && s_i.signum() == s_j.signum())
                || (s_i.is_finite() && s_j.is_finite() && (s_i - s_j).abs() <= 1e-12);
            if same {
                j += 1;
            } else {
                break;
            }
        }
        let group_len = (j - i) as f64;
        let group_errs = ranked[i..j].iter().filter(|s| !s.is_supported).count() as f64;
        let avg_err = group_errs / group_len;
        for slot in &mut tie_errors[i..j] {
            *slot = avg_err;
        }
        i = j;
    }

    let mut cum_err = 0.0f64;
    let mut aurc_sum = 0.0f64;
    let mut full_curve: Vec<RiskCoveragePoint> = Vec::with_capacity(n);

    for k in 1..=n {
        cum_err += tie_errors[k - 1];
        let sel_risk = cum_err / k as f64;
        let marg_risk = cum_err / n as f64;
        aurc_sum += sel_risk;
        let eff = ranked[k - 1].effective_score();
        full_curve.push(RiskCoveragePoint {
            coverage: round6(k as f64 / n as f64),
            selective_risk: round6(sel_risk),
            marginal_risk: round6(marg_risk),
            threshold: if eff.is_finite() {
                Some(round6(eff))
            } else {
                None
            },
            accepted: k,
        });
    }

    let aurc = aurc_sum / n as f64;

    // Exact discrete oracle AURC
    let mut oracle_sum = 0.0f64;
    for k in (n_supported + 1)..=n {
        oracle_sum += (k - n_supported) as f64 / k as f64;
    }
    let aurc_oracle = oracle_sum / n as f64;
    let e_aurc = (aurc - aurc_oracle).max(0.0);

    // Coverage@alpha: maximum coverage achievable with empirical marginal risk <= alpha
    // across exact score-group boundaries (non-vetoed eligible items only).
    let mut coverage_at_alpha = Vec::with_capacity(alphas.len());
    for &alpha in alphas {
        let mut best_cov = 0.0f64;
        let mut best_m_risk = 0.0f64;
        let mut best_s_risk = 0.0f64;
        let mut best_thr: Option<f64> = None;

        // Sweep threshold cutoffs at group boundaries where score is finite
        let mut idx = 0usize;
        let mut running_false = 0usize;
        while idx < n {
            if !ranked[idx].is_eligible() {
                break;
            }
            let s_val = ranked[idx].score;
            let mut end = idx + 1;
            while end < n && ranked[end].is_eligible() && (ranked[end].score - s_val).abs() <= 1e-12
            {
                end += 1;
            }
            for item in &ranked[idx..end] {
                if !item.is_supported {
                    running_false += 1;
                }
            }
            let marg = running_false as f64 / n as f64;
            if marg <= alpha + 1e-12 {
                best_cov = end as f64 / n as f64;
                best_m_risk = marg;
                best_s_risk = running_false as f64 / end as f64;
                best_thr = Some(round6(s_val));
            }
            idx = end;
        }

        coverage_at_alpha.push(CoverageAtAlpha {
            alpha: round6(alpha),
            coverage: round6(best_cov),
            empirical_marginal_risk: round6(best_m_risk),
            selective_risk: round6(best_s_risk),
            threshold: best_thr,
        });
    }

    // Downsample curve cleanly to <= 50 representative points for compact JSON serialization
    let curve = if full_curve.len() <= 50 {
        full_curve
    } else {
        let mut sampled = Vec::with_capacity(50);
        for step in 0..50 {
            let idx = (step * (full_curve.len() - 1)) / 49;
            sampled.push(full_curve[idx].clone());
        }
        sampled
    };

    RiskCoverageSummary {
        n_samples: n,
        n_supported,
        n_not_supported,
        base_error_rate: round6(base_error_rate),
        aurc: round6(aurc),
        aurc_oracle: round6(aurc_oracle),
        e_aurc: round6(e_aurc),
        coverage_at_alpha,
        curve,
    }
}

/// Fast scalar AURC helper for `B=2000` paired bootstrap resampling.
pub fn compute_aurc_scalar(samples: &[CalibrationSample], indices: &[usize]) -> f64 {
    let n = indices.len();
    if n == 0 {
        return 0.0;
    }
    let mut ranked: Vec<&CalibrationSample> = indices.iter().map(|&i| &samples[i]).collect();
    ranked.sort_by(|a, b| {
        b.effective_score()
            .total_cmp(&a.effective_score())
            .then_with(|| a.id.cmp(&b.id))
    });

    let mut cum_err = 0.0f64;
    let mut aurc_sum = 0.0f64;
    let mut i = 0usize;
    while i < n {
        let s_i = ranked[i].effective_score();
        let mut j = i + 1;
        while j < n {
            let s_j = ranked[j].effective_score();
            let same = (s_i.is_infinite() && s_j.is_infinite() && s_i.signum() == s_j.signum())
                || (s_i.is_finite() && s_j.is_finite() && (s_i - s_j).abs() <= 1e-12);
            if same {
                j += 1;
            } else {
                break;
            }
        }
        let group_errs = ranked[i..j].iter().filter(|s| !s.is_supported).count() as f64;
        let avg_err = group_errs / (j - i) as f64;
        for k in (i + 1)..=j {
            cum_err += avg_err;
            aurc_sum += cum_err / k as f64;
        }
        i = j;
    }

    aurc_sum / n as f64
}
