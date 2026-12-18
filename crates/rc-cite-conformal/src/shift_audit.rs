//! Honest Failure-Mode & Domain-Shift Audit (`shift_audit.rs`).
//!
//! Quantifies what happens when Split-Conformal Risk Control thresholds calibrated on
//! a source domain (e.g. biomedical SciFact) are applied blindly to an out-of-domain
//! target (e.g. Wikipedia FEVER or adversarial stress shift) where exchangeability is
//! violated—transparently surfacing every risk violation instead of hiding it.

use serde::{Deserialize, Serialize};

use rc_cite_core::text::{round6, sha256_hex};
use rc_cite_core::{EvidenceSpan, GateConfig, GateEngine, InvariantKind, Verdict};

use crate::crc::{calibrate_crc, evaluate_crc_on_split, CalibrationSample, CrcCalibrationResult};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShiftAlphaAudit {
    pub alpha: f64,
    pub source_lambda_hat: Option<f64>,
    pub source_cal_risk: f64,
    pub target_empirical_risk: f64,
    pub target_selective_risk: f64,
    pub target_coverage: f64,
    pub risk_excess: f64,
    pub guarantee_violated: bool,
    pub accepted_count: usize,
    pub false_citation_count: usize,
    pub wrong_citation_prevention_rate: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErrorTaxonomy {
    pub total: usize,
    pub ground_truth_supported: usize,
    pub ground_truth_not_supported: usize,
    pub blocked_by_d4_d5_veto: usize,
    pub blocked_by_conflict: usize,
    pub blocked_by_threshold_at_alpha_05: usize,
    pub false_citation_leaks_at_alpha_05: usize,
    pub false_rejections_at_alpha_05: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShiftAuditSlice {
    pub slice_name: String,
    pub source_dataset: String,
    pub target_dataset: String,
    pub dataset_track: String,
    pub evidence_mode: String,
    pub exchangeability_expected: bool,
    pub n_source_cal: usize,
    pub n_target: usize,
    pub per_alpha: Vec<ShiftAlphaAudit>,
    pub any_risk_violation: bool,
    pub error_taxonomy: ErrorTaxonomy,
    pub honest_interpretation: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShiftAuditReport {
    pub protocol_version: String,
    pub model_backend: String,
    pub slices: Vec<ShiftAuditSlice>,
    pub logical_hash: String,
}

/// Evaluate source-calibrated CRC thresholds on a target split and surface any
/// empirical risk violation honestly (`target_empirical_risk > alpha`).
#[allow(clippy::too_many_arguments)]
pub fn run_shift_audit_slice(
    slice_name: &str,
    source_dataset: &str,
    target_dataset: &str,
    dataset_track: &str,
    evidence_mode: &str,
    exchangeability_expected: bool,
    source_cal_samples: &[CalibrationSample],
    target_samples: &[CalibrationSample],
    alphas: &[f64],
) -> ShiftAuditSlice {
    let mut per_alpha = Vec::with_capacity(alphas.len());
    let mut cal_at_05: Option<CrcCalibrationResult> = None;

    for &alpha in alphas {
        let cal = calibrate_crc(source_cal_samples, alpha);
        let eval = evaluate_crc_on_split(target_samples, &cal);
        let excess = eval.empirical_test_risk - alpha;
        let violated = eval.empirical_test_risk > alpha + 1e-9;

        if (alpha - 0.05).abs() < 1e-6 {
            cal_at_05 = Some(cal.clone());
        }

        per_alpha.push(ShiftAlphaAudit {
            alpha: round6(alpha),
            source_lambda_hat: cal.lambda_hat,
            source_cal_risk: cal.empirical_cal_risk,
            target_empirical_risk: eval.empirical_test_risk,
            target_selective_risk: eval.selective_risk,
            target_coverage: eval.coverage,
            risk_excess: round6(excess),
            guarantee_violated: violated,
            accepted_count: eval.accepted_count,
            false_citation_count: eval.false_citation_count,
            wrong_citation_prevention_rate: eval.wrong_citation_prevention_rate,
        });
    }

    let ref_cal = cal_at_05.unwrap_or_else(|| calibrate_crc(source_cal_samples, 0.05));
    let mut blocked_veto = 0usize;
    let mut blocked_conflict = 0usize;
    let mut blocked_thresh = 0usize;
    let mut false_leaks = 0usize;
    let mut false_rejs = 0usize;
    let mut gt_sup = 0usize;
    let mut gt_not = 0usize;

    for s in target_samples {
        if s.is_supported {
            gt_sup += 1;
        } else {
            gt_not += 1;
        }
        let accepted = ref_cal.accepts(s);
        if accepted {
            if !s.is_supported {
                false_leaks += 1;
            }
        } else {
            if s.is_supported {
                false_rejs += 1;
            }
            if s.conflict {
                blocked_conflict += 1;
            } else if s.vetoed {
                blocked_veto += 1;
            } else {
                blocked_thresh += 1;
            }
        }
    }

    let any_risk_violation = per_alpha.iter().any(|a| a.guarantee_violated);
    let max_excess = per_alpha
        .iter()
        .map(|a| a.risk_excess)
        .fold(f64::NEG_INFINITY, f64::max);

    let honest_interpretation = if any_risk_violation {
        format!(
            "HONEST SHIFT VIOLATION DETECTED: empirical target false-citation risk exceeded alpha on >=1 budget (max excess {:+.4}). Because exchangeability does not hold across {} -> {}, CRC guarantees require target-domain recalibration or weighted conformal risk control.",
            max_excess, source_dataset, target_dataset
        )
    } else if !exchangeability_expected {
        format!(
            "Under deliberate domain shift ({} -> {}), source-calibrated threshold + D4/D5 invariant veto + conflict abstention kept empirical risk <= alpha across all tested budgets (max excess {:+.4}), paying via conservative abstention (coverage {:.2}% at alpha=0.05).",
            source_dataset,
            target_dataset,
            max_excess,
            per_alpha
                .iter()
                .find(|a| (a.alpha - 0.05).abs() < 1e-6)
                .map(|a| a.target_coverage * 100.0)
                .unwrap_or(0.0)
        )
    } else {
        format!(
            "Exchangeable in-domain evaluation ({} -> {}): empirical risk remained within alpha across all tested budgets (max excess {:+.4}).",
            source_dataset, target_dataset, max_excess
        )
    };

    ShiftAuditSlice {
        slice_name: slice_name.to_string(),
        source_dataset: source_dataset.to_string(),
        target_dataset: target_dataset.to_string(),
        dataset_track: dataset_track.to_string(),
        evidence_mode: evidence_mode.to_string(),
        exchangeability_expected,
        n_source_cal: source_cal_samples.len(),
        n_target: target_samples.len(),
        per_alpha,
        any_risk_violation,
        error_taxonomy: ErrorTaxonomy {
            total: target_samples.len(),
            ground_truth_supported: gt_sup,
            ground_truth_not_supported: gt_not,
            blocked_by_d4_d5_veto: blocked_veto,
            blocked_by_conflict: blocked_conflict,
            blocked_by_threshold_at_alpha_05: blocked_thresh,
            false_citation_leaks_at_alpha_05: false_leaks,
            false_rejections_at_alpha_05: false_rejs,
        },
        honest_interpretation,
    }
}

pub fn finalize_shift_audit_report(
    model_backend: &str,
    slices: Vec<ShiftAuditSlice>,
) -> ShiftAuditReport {
    let protocol_version = rc_cite_core::gate::PROTOCOL_VERSION.to_string();
    let payload = serde_json::to_vec(&slices).unwrap_or_default();
    let logical_hash = sha256_hex(&payload);
    ShiftAuditReport {
        protocol_version,
        model_backend: model_backend.to_string(),
        slices,
        logical_hash,
    }
}

/// Structured audit report for a single draft response (powers CLI `audit` & MCP `cite_audit_response`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DraftAuditReport {
    pub protocol_version: String,
    pub model_backend: String,
    pub total_claims: usize,
    pub supported_claims: usize,
    pub ungrounded_claims: Vec<String>,
    pub contradicted_claims: Vec<String>,
    pub conflict_claims: Vec<String>,
    pub invariant_breakdown: InvariantBreakdown,
    pub abstention_rate: f64,
    pub receipt_logical_hash: String,
    pub audit_logical_hash: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct InvariantBreakdown {
    pub numeric_mismatch: usize,
    pub unit_mismatch: usize,
    pub inequality_violation: usize,
    pub negation_flip: usize,
    pub direction_flip: usize,
    pub ungrounded_numeric: usize,
}

/// Produce a structured honest failure-mode audit for a draft response and evidence passages.
pub fn audit_draft_response(
    draft: &str,
    evidence: &[EvidenceSpan],
    config: GateConfig,
) -> Result<DraftAuditReport, rc_cite_core::RcCiteError> {
    let receipt = GateEngine::new(config).evaluate_draft(draft, evidence)?;

    let mut ungrounded = Vec::new();
    let mut contradicted = Vec::new();
    let mut conflict = Vec::new();
    let mut breakdown = InvariantBreakdown::default();

    for c in &receipt.claims {
        for f in &c.invariant_findings {
            match f.kind {
                InvariantKind::NumericMismatch => breakdown.numeric_mismatch += 1,
                InvariantKind::UnitMismatch => breakdown.unit_mismatch += 1,
                InvariantKind::InequalityViolation => breakdown.inequality_violation += 1,
                InvariantKind::NegationFlip => breakdown.negation_flip += 1,
                InvariantKind::DirectionFlip => breakdown.direction_flip += 1,
                InvariantKind::UngroundedNumeric => breakdown.ungrounded_numeric += 1,
            }
        }
        match &c.verdict {
            Verdict::Supported { .. } => {}
            Verdict::Unsupported { reason, .. } => {
                ungrounded.push(format!(
                    "{}: {} ({reason})",
                    c.claim.claim_id, c.claim.clean_text
                ));
            }
            Verdict::Contradicted { veto_reasons, .. } => {
                let details = veto_reasons
                    .iter()
                    .map(|r| r.detail.as_str())
                    .collect::<Vec<_>>()
                    .join("; ");
                contradicted.push(format!(
                    "{}: {} ({details})",
                    c.claim.claim_id, c.claim.clean_text
                ));
            }
            Verdict::Conflict {
                span_a,
                span_b,
                conflict_reason,
            } => {
                conflict.push(format!(
                    "{}: {} [conflict between {span_a} and {span_b}: {conflict_reason}]",
                    c.claim.claim_id, c.claim.clean_text
                ));
            }
        }
    }

    let mut report = DraftAuditReport {
        protocol_version: receipt.protocol_version,
        model_backend: receipt.model_backend,
        total_claims: receipt.summary.total_claims,
        supported_claims: receipt.summary.supported,
        ungrounded_claims: ungrounded,
        contradicted_claims: contradicted,
        conflict_claims: conflict,
        invariant_breakdown: breakdown,
        abstention_rate: receipt.summary.abstention_rate,
        receipt_logical_hash: receipt.logical_hash,
        audit_logical_hash: String::new(),
    };
    let hash_bytes = serde_json::to_vec(&report)?;
    report.audit_logical_hash = sha256_hex(&hash_bytes);
    Ok(report)
}
