//! End-to-end citation verification gate pipeline with canonical deterministic
//! SHA-256 `logical_hash` audit receipts.

use std::collections::HashMap;
use std::sync::Arc;

use serde::Serialize;

use crate::conflict::detect_claim_conflicts;
use crate::splitter::split_atomic_claims;
use crate::text::{round6, sha256_hex};
use crate::types::{
    AtomicClaim, ClaimVerification, ConflictPair, EvidenceSpan, GateConfig, GateReceipt,
    GateSummary, RcCiteError, ScoreBreakdown, Verdict,
};
use crate::verifier::{CorpusIdf, ExternalNliProbs, HybridVerifier, VerificationInput};

pub const PROTOCOL_VERSION: &str = "rc-cite-v0.3";

#[derive(Debug, Clone)]
pub struct GateEngine {
    config: GateConfig,
    idf: Option<Arc<CorpusIdf>>,
}

impl GateEngine {
    pub fn new(config: GateConfig) -> Self {
        Self { config, idf: None }
    }

    pub fn with_idf(mut self, idf: CorpusIdf) -> Self {
        self.idf = Some(Arc::new(idf));
        self
    }

    pub fn with_shared_idf(mut self, idf: Arc<CorpusIdf>) -> Self {
        self.idf = Some(idf);
        self
    }

    pub fn config(&self) -> &GateConfig {
        &self.config
    }

    /// Resolve which evidence spans an atomic claim's inline citations bind to.
    /// Returns `(subset, missing_citation_ids)`.
    fn resolve_claim_evidence(
        claim: &AtomicClaim,
        evidence: &[EvidenceSpan],
    ) -> (Vec<EvidenceSpan>, Vec<String>) {
        if claim.citations.is_empty() {
            return (evidence.to_vec(), Vec::new());
        }

        let mut matched: Vec<EvidenceSpan> = Vec::new();
        let mut seen_ids: Vec<String> = Vec::new();
        let mut missing: Vec<String> = Vec::new();

        for binding in &claim.citations {
            let target = binding.target_id.trim();
            let mut found_for_binding = false;

            // 1. Exact `doc_id` or `span_id` match
            for span in evidence {
                if span.doc_id == target || span.span_id == target {
                    if !seen_ids.iter().any(|id| id == span.effective_id()) {
                        seen_ids.push(span.effective_id().to_string());
                        matched.push(span.clone());
                    }
                    found_for_binding = true;
                }
            }

            // 2. 1-based numeric citation index `[1]` -> `evidence[0]` when no doc_id is literally "1"
            if !found_for_binding {
                if let Ok(idx1) = target.parse::<usize>() {
                    if idx1 >= 1 && idx1 <= evidence.len() {
                        let span = &evidence[idx1 - 1];
                        if !seen_ids.iter().any(|id| id == span.effective_id()) {
                            seen_ids.push(span.effective_id().to_string());
                            matched.push(span.clone());
                        }
                        found_for_binding = true;
                    }
                }
            }

            if !found_for_binding {
                missing.push(target.to_string());
            }
        }

        (matched, missing)
    }

    /// Verify a single pre-decomposed atomic claim against `evidence`.
    pub fn verify_claim(
        &self,
        claim: &AtomicClaim,
        evidence: &[EvidenceSpan],
        external_nli: Option<ExternalNliProbs>,
    ) -> (ClaimVerification, Vec<ConflictPair>) {
        self.verify_claim_with_doc_nli(claim, evidence, external_nli, None)
    }

    /// Verify a single pre-decomposed atomic claim against `evidence` with optional
    /// per-`doc_id` external ONNX NLI probabilities (`Track R-Neural`).
    pub fn verify_claim_with_doc_nli(
        &self,
        claim: &AtomicClaim,
        evidence: &[EvidenceSpan],
        external_nli: Option<ExternalNliProbs>,
        doc_nli: Option<&HashMap<String, ExternalNliProbs>>,
    ) -> (ClaimVerification, Vec<ConflictPair>) {
        let idf = self
            .idf
            .as_ref()
            .map(Arc::clone)
            .unwrap_or_else(|| Arc::new(CorpusIdf::from_evidence(evidence)));
        let verifier = HybridVerifier::new(self.config.clone(), Arc::clone(&idf));

        let (bound_evidence, missing_ids) = Self::resolve_claim_evidence(claim, evidence);

        if !claim.citations.is_empty() && bound_evidence.is_empty() {
            let ver = ClaimVerification {
                claim: claim.clone(),
                best_evidence_id: None,
                best_evidence_sentence: None,
                scores: ScoreBreakdown {
                    bm25_span: 0.0,
                    dense_cosine: 0.0,
                    entailment_margin: 0.0,
                    p_entail: 0.0,
                    p_contradict: 0.0,
                    p_neutral: 1.0,
                    hybrid_score: 0.0,
                    effective_score: None,
                },
                invariant_findings: Vec::new(),
                verdict: Verdict::Unsupported {
                    best_evidence_id: None,
                    score: 0.0,
                    reason: format!("unknown citation target(s): {}", missing_ids.join(", ")),
                },
                accepted_under_threshold: false,
                d4_d5_vetoed: false,
            };
            return (ver, Vec::new());
        }

        let claim_text = if claim.clean_text.is_empty() {
            claim.text.as_str()
        } else {
            claim.clean_text.as_str()
        };

        // Cross-evidence conflict check first: if sources genuinely disagree on the claim's
        // predicate, emit Verdict::Conflict and abstain from endorsing either citation!
        let conflicts = detect_claim_conflicts(claim_text, &bound_evidence, &self.config, &idf);
        if let Some(primary_conflict) = conflicts.first() {
            let raw_ver = verifier.verify(VerificationInput {
                claim,
                evidence: &bound_evidence,
                external_nli,
                doc_nli,
            });
            let mut scores = raw_ver.scores;
            scores.effective_score = None;
            let ver = ClaimVerification {
                claim: claim.clone(),
                best_evidence_id: Some(primary_conflict.span_a.clone()),
                best_evidence_sentence: raw_ver.best_evidence_sentence,
                scores,
                invariant_findings: primary_conflict.findings.clone(),
                verdict: Verdict::Conflict {
                    span_a: primary_conflict.span_a.clone(),
                    span_b: primary_conflict.span_b.clone(),
                    conflict_reason: primary_conflict.conflict_reason.clone(),
                },
                accepted_under_threshold: false,
                d4_d5_vetoed: false,
            };
            return (ver, conflicts);
        }

        let ver = verifier.verify(VerificationInput {
            claim,
            evidence: &bound_evidence,
            external_nli,
            doc_nli,
        });
        (ver, Vec::new())
    }

    /// Run the full citation verification gate over a draft response and produce a
    /// canonical, dual-build-reproducible SHA-256 `GateReceipt`.
    pub fn evaluate_draft(
        &self,
        draft: &str,
        evidence: &[EvidenceSpan],
    ) -> Result<GateReceipt, RcCiteError> {
        self.evaluate_draft_with_doc_nli(draft, evidence, None)
    }

    /// Run the full citation verification gate over a draft response with optional
    /// per-`doc_id` external ONNX NLI probabilities (`model_backend = "onnx_neural"`).
    pub fn evaluate_draft_with_doc_nli(
        &self,
        draft: &str,
        evidence: &[EvidenceSpan],
        doc_nli: Option<&HashMap<String, ExternalNliProbs>>,
    ) -> Result<GateReceipt, RcCiteError> {
        if draft.trim().is_empty() {
            return Err(RcCiteError::InvalidInput(
                "Draft text cannot be empty.".to_string(),
            ));
        }
        let atomic_claims = split_atomic_claims(draft);
        let idf = self
            .idf
            .as_ref()
            .map(Arc::clone)
            .unwrap_or_else(|| Arc::new(CorpusIdf::from_evidence(evidence)));
        let engine = Self {
            config: self.config.clone(),
            idf: Some(idf),
        };

        let mut claim_results = Vec::with_capacity(atomic_claims.len());
        let mut all_conflicts = Vec::new();

        for claim in &atomic_claims {
            let (ver, conflicts) = engine.verify_claim_with_doc_nli(claim, evidence, None, doc_nli);
            claim_results.push(ver);
            for c in conflicts {
                if !all_conflicts.iter().any(|existing: &ConflictPair| {
                    existing.span_a == c.span_a && existing.span_b == c.span_b
                }) {
                    all_conflicts.push(c);
                }
            }
        }

        all_conflicts.sort_by(|a, b| {
            a.span_a
                .cmp(&b.span_a)
                .then_with(|| a.span_b.cmp(&b.span_b))
        });

        let total = claim_results.len();
        let supported = claim_results
            .iter()
            .filter(|c| c.verdict.is_supported())
            .count();
        let contradicted = claim_results
            .iter()
            .filter(|c| c.verdict.is_contradicted())
            .count();
        let conflict = claim_results
            .iter()
            .filter(|c| c.verdict.is_conflict())
            .count();
        let unsupported = total.saturating_sub(supported + contradicted + conflict);
        let abstention_rate = if total == 0 {
            1.0
        } else {
            round6((total - supported) as f64 / total as f64)
        };

        let summary = GateSummary {
            total_claims: total,
            supported,
            unsupported,
            contradicted,
            conflict,
            abstention_rate,
        };

        let config_hash = compute_config_hash(&self.config)?;
        let logical_hash = compute_receipt_logical_hash(
            PROTOCOL_VERSION,
            self.config.model_backend.as_tag(),
            self.config.acceptance_threshold,
            &config_hash,
            &claim_results,
            &all_conflicts,
            &summary,
        )?;

        Ok(GateReceipt {
            protocol_version: PROTOCOL_VERSION.to_string(),
            model_backend: self.config.model_backend.as_tag().to_string(),
            acceptance_threshold: self.config.acceptance_threshold,
            config_hash,
            claims: claim_results,
            conflicts: all_conflicts,
            summary,
            logical_hash,
        })
    }
}

pub fn compute_config_hash(config: &GateConfig) -> Result<String, RcCiteError> {
    #[derive(Serialize)]
    struct CanonicalConfig<'a> {
        omega_lex: f64,
        omega_vec: f64,
        omega_nli: f64,
        acceptance_threshold: f64,
        numeric_rel_tol: f64,
        strict_binary_iec_bytes: bool,
        strict_ungrounded_numeric: bool,
        enable_d4_d5_veto: bool,
        enable_conflict_detection: bool,
        conflict_min_relevance: f64,
        model_backend: &'a str,
    }
    let canon = CanonicalConfig {
        omega_lex: round6(config.omega_lex),
        omega_vec: round6(config.omega_vec),
        omega_nli: round6(config.omega_nli),
        acceptance_threshold: round6(config.acceptance_threshold),
        numeric_rel_tol: round6(config.numeric_rel_tol),
        strict_binary_iec_bytes: config.strict_binary_iec_bytes,
        strict_ungrounded_numeric: config.strict_ungrounded_numeric,
        enable_d4_d5_veto: config.enable_d4_d5_veto,
        enable_conflict_detection: config.enable_conflict_detection,
        conflict_min_relevance: round6(config.conflict_min_relevance),
        model_backend: config.model_backend.as_tag(),
    };
    let bytes = serde_json::to_vec(&canon)?;
    Ok(sha256_hex(&bytes))
}

fn compute_receipt_logical_hash(
    protocol_version: &str,
    model_backend: &str,
    acceptance_threshold: f64,
    config_hash: &str,
    claims: &[ClaimVerification],
    conflicts: &[ConflictPair],
    summary: &GateSummary,
) -> Result<String, RcCiteError> {
    #[derive(Serialize)]
    struct CanonicalReceipt<'a> {
        protocol_version: &'a str,
        model_backend: &'a str,
        acceptance_threshold: f64,
        config_hash: &'a str,
        claims: &'a [ClaimVerification],
        conflicts: &'a [ConflictPair],
        summary: &'a GateSummary,
    }
    let canon = CanonicalReceipt {
        protocol_version,
        model_backend,
        acceptance_threshold,
        config_hash,
        claims,
        conflicts,
        summary,
    };
    let bytes = serde_json::to_vec(&canon)?;
    Ok(sha256_hex(&bytes))
}

/// Convenience helper evaluating a draft against evidence using `config`.
pub fn evaluate_draft(
    draft: &str,
    evidence: &[EvidenceSpan],
    config: GateConfig,
) -> Result<GateReceipt, RcCiteError> {
    GateEngine::new(config).evaluate_draft(draft, evidence)
}

/// Convenience helper verifying a single claim string against evidence using `config`.
pub fn verify_single_claim(
    claim_text: &str,
    evidence: &[EvidenceSpan],
    config: GateConfig,
) -> ClaimVerification {
    let claim = AtomicClaim {
        claim_id: "c1".to_string(),
        text: claim_text.to_string(),
        clean_text: claim_text.to_string(),
        byte_start: 0,
        byte_end: claim_text.len(),
        citations: Vec::new(),
    };
    GateEngine::new(config)
        .verify_claim(&claim, evidence, None)
        .0
}
