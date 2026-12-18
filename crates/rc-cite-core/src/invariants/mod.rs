//! Unified Deterministic D4/D5 Invariant Veto Engine.
//!
//! Any `VetoSeverity::HardVeto` returned by this module enforces a hard ceiling verdict
//! (`Contradicted` or `Unsupported`) that **cannot** be overridden by lexical or dense
//! cosine similarity.

pub mod inequality;
pub mod negation;
pub mod numeric;
pub mod units;

use crate::types::{InvariantFinding, InvariantKind, VetoSeverity};

#[derive(Debug, Clone, PartialEq)]
pub struct InvariantConfig {
    pub numeric_rel_tol: f64,
    pub strict_binary_iec_bytes: bool,
    pub strict_ungrounded_numeric: bool,
    /// When true (used by cross-document conflict detection), tests mutual satisfiability
    /// instead of one-sided entailment so consistent bounds (`x > 50` vs `x > 60`) do not conflict.
    pub conflict_satisfiability_mode: bool,
}

impl Default for InvariantConfig {
    fn default() -> Self {
        Self {
            numeric_rel_tol: 0.01,
            strict_binary_iec_bytes: true,
            strict_ungrounded_numeric: false,
            conflict_satisfiability_mode: false,
        }
    }
}

/// Run all D4/D5 invariant checks (numeric, unit, inequality, directional trend, negation/antonym)
/// comparing an atomic `claim` against its best-aligned `evidence_sentence` (and `full_evidence`
/// context to prevent false numeric vetoes on cross-sentence references).
pub fn check_invariants(
    claim: &str,
    evidence_sentence: &str,
    full_evidence: &str,
    config: &InvariantConfig,
) -> Vec<InvariantFinding> {
    let mut findings = numeric::check_numeric_and_unit_invariants_with_mode(
        claim,
        evidence_sentence,
        full_evidence,
        config.numeric_rel_tol,
        config.strict_binary_iec_bytes,
        config.strict_ungrounded_numeric,
        config.conflict_satisfiability_mode,
    );

    let dir_findings = inequality::check_directional_invariants(claim, evidence_sentence);
    let has_dir_veto = !dir_findings.is_empty();
    findings.extend(dir_findings);

    let neg_findings = negation::check_negation_and_antonym_invariants(claim, evidence_sentence);
    for nf in neg_findings {
        // Avoid emitting redundant NegationFlip when DirectionFlip already captured the
        // exact negated directional predicate (e.g., "inhibits" vs "does not inhibit").
        if has_dir_veto && nf.kind == InvariantKind::NegationFlip {
            continue;
        }
        findings.push(nf);
    }

    findings
}

/// Returns `true` if any finding triggers a D4/D5 hard veto.
pub fn has_hard_veto(findings: &[InvariantFinding]) -> bool {
    findings
        .iter()
        .any(|f| f.severity == VetoSeverity::HardVeto)
}
