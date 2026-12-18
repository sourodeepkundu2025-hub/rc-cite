//! Multi-source cross-evidence conflict detector (`xie2024conflicts` + `personal-brain` lineage).
//!
//! Pairwise checks high-relevance evidence spans from distinct documents for incompatible
//! numbers, units, inequalities, or negation/directional polarity on shared predicates.
//! When detected, `rc-cite` emits `Verdict::Conflict { span_a, span_b, conflict_reason }`
//! and abstains from endorsing either single citation.

use std::collections::HashSet;
use std::sync::Arc;

use crate::invariants::{check_invariants, has_hard_veto, InvariantConfig};
use crate::text::{content_lemmas, round6, split_sentences_with_spans};
use crate::types::{ConflictPair, EvidenceSpan, GateConfig, Visibility};
use crate::verifier::{bm25_span_score, dense_cosine, embed_dense_256, CorpusIdf, HybridVerifier};

fn topical_overlap(a: &str, b: &str) -> (usize, f64) {
    let la: HashSet<String> = content_lemmas(a).into_iter().collect();
    let lb: HashSet<String> = content_lemmas(b).into_iter().collect();
    if la.is_empty() || lb.is_empty() {
        return (0, 0.0);
    }
    let shared = la.intersection(&lb).count();
    let denom = la.len().min(lb.len()).max(1);
    (shared, shared as f64 / denom as f64)
}

/// Detect cross-evidence conflicts relevant to a specific atomic claim.
pub fn detect_claim_conflicts(
    claim_text: &str,
    evidence: &[EvidenceSpan],
    config: &GateConfig,
    idf: &Arc<CorpusIdf>,
) -> Vec<ConflictPair> {
    if !config.enable_conflict_detection {
        return Vec::new();
    }

    let verifier = HybridVerifier::new(config.clone(), Arc::clone(idf));
    let public_spans: Vec<&EvidenceSpan> = evidence
        .iter()
        .filter(|e| e.visibility == Visibility::Public && !e.text.trim().is_empty())
        .collect();

    if public_spans.len() < 2 {
        return Vec::new();
    }

    // Collect the best-aligned sentence per distinct document that passes relevance threshold
    let mut ranked_docs: Vec<(&EvidenceSpan, String, f64)> = Vec::new();
    for span in public_spans {
        let (sent, bm25, cos) = verifier.best_sentence_for_span(claim_text, span);
        let rel = 0.55 * bm25 + 0.45 * cos;
        if rel >= config.conflict_min_relevance {
            ranked_docs.push((span, sent, rel));
        }
    }

    // Sort by relevance descending, deterministic tie-break by effective_id
    ranked_docs.sort_by(|a, b| {
        b.2.total_cmp(&a.2)
            .then_with(|| a.0.effective_id().cmp(b.0.effective_id()))
    });

    // Deduplicate to the highest-relevance span per distinct `doc_id` BEFORE truncating
    // to the top 6 distinct documents, keeping pairwise checks O(1) per claim.
    let mut seen_doc_ids: HashSet<&str> = HashSet::new();
    ranked_docs.retain(|(span, _, _)| seen_doc_ids.insert(span.doc_id.as_str()));
    ranked_docs.truncate(6);

    let inv_cfg = InvariantConfig {
        numeric_rel_tol: config.numeric_rel_tol,
        strict_binary_iec_bytes: config.strict_binary_iec_bytes,
        strict_ungrounded_numeric: false,
        conflict_satisfiability_mode: true,
    };

    let mut conflicts = Vec::new();

    for i in 0..ranked_docs.len() {
        for j in (i + 1)..ranked_docs.len() {
            let (span_a, sent_a, _) = &ranked_docs[i];
            let (span_b, sent_b, _) = &ranked_docs[j];
            if span_a.doc_id == span_b.doc_id {
                continue;
            }

            let (shared, overlap) = topical_overlap(sent_a, sent_b);
            let is_long_docs = span_a.text.len() > 240 || span_b.text.len() > 240;
            let min_ov = if is_long_docs { 0.45 } else { 0.28 };
            let min_shared = if is_long_docs { 3 } else { 2 };
            if shared < min_shared || overlap < min_ov {
                continue;
            }

            let mut findings = check_invariants(sent_a, sent_b, &span_b.text, &inv_cfg);
            if !has_hard_veto(&findings) {
                findings = check_invariants(sent_b, sent_a, &span_a.text, &inv_cfg);
            }

            if has_hard_veto(&findings) {
                let reason = findings
                    .iter()
                    .map(|f| f.detail.as_str())
                    .collect::<Vec<_>>()
                    .join("; ");
                let (first_span, second_span) = if span_a.effective_id() <= span_b.effective_id() {
                    (*span_a, *span_b)
                } else {
                    (*span_b, *span_a)
                };
                conflicts.push(ConflictPair {
                    span_a: first_span.effective_id().to_string(),
                    span_b: second_span.effective_id().to_string(),
                    doc_a: first_span.doc_id.clone(),
                    doc_b: second_span.doc_id.clone(),
                    conflict_reason: reason,
                    topic_overlap: round6(overlap),
                    findings,
                });
            }
        }
    }

    conflicts.sort_by(|a, b| {
        a.span_a
            .cmp(&b.span_a)
            .then_with(|| a.span_b.cmp(&b.span_b))
    });
    conflicts
}

/// Detect cross-document conflicts across an evidence set (either claim-guided when
/// `query_or_claim` is `Some`, or corpus-wide pairwise across topically aligned spans).
pub fn detect_evidence_conflicts(
    evidence: &[EvidenceSpan],
    query_or_claim: Option<&str>,
    config: &GateConfig,
) -> Vec<ConflictPair> {
    let idf = Arc::new(CorpusIdf::from_evidence(evidence));
    if let Some(claim) = query_or_claim.filter(|s| !s.trim().is_empty()) {
        return detect_claim_conflicts(claim, evidence, config, &idf);
    }

    let public_spans: Vec<&EvidenceSpan> = evidence
        .iter()
        .filter(|e| e.visibility == Visibility::Public && !e.text.trim().is_empty())
        .collect();

    let inv_cfg = InvariantConfig {
        numeric_rel_tol: config.numeric_rel_tol,
        strict_binary_iec_bytes: config.strict_binary_iec_bytes,
        strict_ungrounded_numeric: false,
        conflict_satisfiability_mode: true,
    };

    let mut conflicts = Vec::new();
    for i in 0..public_spans.len() {
        for j in (i + 1)..public_spans.len() {
            let span_a = public_spans[i];
            let span_b = public_spans[j];
            if span_a.doc_id == span_b.doc_id {
                continue;
            }

            let sents_a = split_sentences_with_spans(&span_a.text);
            let sents_b = split_sentences_with_spans(&span_b.text);

            // Find best topically matching sentence pair between the two spans
            let mut best_pair: Option<(&str, &str, f64)> = None;
            for (_, _, sa) in &sents_a {
                let la = content_lemmas(sa);
                let va = embed_dense_256(sa);
                for (_, _, sb) in &sents_b {
                    let (shared, ov) = topical_overlap(sa, sb);
                    if shared < 2 || ov < 0.32 {
                        continue;
                    }
                    let lb = content_lemmas(sb);
                    let bm = bm25_span_score(&la, &lb, &idf);
                    let cos = dense_cosine(&va, &embed_dense_256(sb)).max(0.0);
                    let score = 0.5 * ov + 0.25 * bm + 0.25 * cos;
                    if best_pair.map_or(true, |(_, _, prev)| score > prev) {
                        best_pair = Some((sa, sb, ov));
                    }
                }
            }

            if let Some((sa, sb, ov)) = best_pair {
                let mut findings = check_invariants(sa, sb, sb, &inv_cfg);
                if !has_hard_veto(&findings) {
                    findings = check_invariants(sb, sa, sa, &inv_cfg);
                }
                if has_hard_veto(&findings) {
                    let reason = findings
                        .iter()
                        .map(|f| f.detail.as_str())
                        .collect::<Vec<_>>()
                        .join("; ");
                    let (first, second) = if span_a.effective_id() <= span_b.effective_id() {
                        (span_a, span_b)
                    } else {
                        (span_b, span_a)
                    };
                    conflicts.push(ConflictPair {
                        span_a: first.effective_id().to_string(),
                        span_b: second.effective_id().to_string(),
                        doc_a: first.doc_id.clone(),
                        doc_b: second.doc_id.clone(),
                        conflict_reason: reason,
                        topic_overlap: round6(ov),
                        findings,
                    });
                }
            }
        }
    }

    conflicts.sort_by(|a, b| {
        a.span_a
            .cmp(&b.span_a)
            .then_with(|| a.span_b.cmp(&b.span_b))
    });
    conflicts
}
