//! Faithful Rust port of Sourodeep Kundu's `evidence-gate-lab/src/gate.mjs`
//! lexical word-coverage + exact normalized quote verification gate (`Frozen Baseline B0`).

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::text::{normalize_tokens, unicode_words};
use crate::types::{EvidenceSpan, RcCiteError, Visibility};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct B0Config {
    pub budget_words: usize,
    pub min_coverage: f64,
    pub capability: String,
    pub granted: Vec<String>,
}

impl Default for B0Config {
    fn default() -> Self {
        Self {
            budget_words: 120,
            min_coverage: 0.4,
            capability: "read".to_string(),
            granted: vec!["read".to_string()],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct B0RetrievedDoc {
    pub id: String,
    pub title: String,
    pub text: String,
    pub hits: Vec<String>,
    pub score: f64,
    pub word_count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct B0QuoteResult {
    pub quote: String,
    pub citation: String,
    pub title: String,
    pub verified: bool,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct B0GateOutput {
    pub status: String,
    pub reason: String,
    pub claims: Vec<B0QuoteResult>,
    pub context_words: usize,
    pub best_score: f64,
}

/// Faithful port of `retrieve(query, documents)` from `evidence-gate-lab/src/gate.mjs`.
pub fn retrieve_b0(
    query: &str,
    documents: &[EvidenceSpan],
) -> Result<Vec<B0RetrievedDoc>, RcCiteError> {
    let mut ids = HashSet::new();
    for d in documents {
        let id = d.doc_id.trim();
        if id.is_empty() || d.text.trim().is_empty() || !ids.insert(d.doc_id.clone()) {
            return Err(RcCiteError::InvalidEvidence(
                "Evidence documents need unique IDs and nonempty text.".to_string(),
            ));
        }
    }

    let query_words: HashSet<String> = unicode_words(query).into_iter().collect();
    let mut ranked: Vec<B0RetrievedDoc> = documents
        .iter()
        .filter(|d| d.visibility == Visibility::Public)
        .filter_map(|d| {
            let combined = format!("{} {}", d.text, d.title);
            let vocabulary: HashSet<String> = unicode_words(&combined).into_iter().collect();
            let mut hits: Vec<String> = query_words
                .iter()
                .filter(|w| vocabulary.contains(*w))
                .cloned()
                .collect();
            hits.sort();
            if hits.is_empty() {
                return None;
            }
            let score = if query_words.is_empty() {
                0.0
            } else {
                hits.len() as f64 / query_words.len() as f64
            };
            Some(B0RetrievedDoc {
                id: d.doc_id.clone(),
                title: d.title.clone(),
                text: d.text.clone(),
                hits,
                score,
                word_count: unicode_words(&d.text).len(),
            })
        })
        .collect();

    ranked.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
    Ok(ranked)
}

/// Faithful port of `verifyQuotes(claims, evidence)` from `evidence-gate-lab/src/gate.mjs`.
pub fn verify_b0_quotes(
    claims: &[(String, String, String)],
    evidence: &[EvidenceSpan],
) -> Result<Vec<B0QuoteResult>, RcCiteError> {
    let mut seen = HashSet::new();
    let mut by_id: HashMap<&str, &EvidenceSpan> = HashMap::new();
    for doc in evidence {
        if doc.doc_id.trim().is_empty()
            || doc.text.trim().is_empty()
            || !seen.insert(doc.doc_id.as_str())
        {
            return Err(RcCiteError::InvalidEvidence(
                "Evidence needs unique IDs and nonempty text.".to_string(),
            ));
        }
        by_id.insert(doc.doc_id.as_str(), doc);
    }

    Ok(claims
        .iter()
        .map(|(quote_raw, citation, title)| {
            let doc = by_id.get(citation.as_str());
            let quote = normalize_tokens(quote_raw);
            let matches = doc.is_some_and(|d| {
                !quote.is_empty()
                    && format!(" {} ", normalize_tokens(&d.text)).contains(&format!(" {quote} "))
            });
            let reason = if doc.is_none() {
                "unknown citation"
            } else if quote.is_empty() {
                "empty quote"
            } else if matches {
                "exact normalized token sequence"
            } else {
                "quote absent from cited evidence"
            };
            B0QuoteResult {
                quote: quote_raw.clone(),
                citation: citation.clone(),
                title: title.clone(),
                verified: matches,
                reason: reason.to_string(),
            }
        })
        .collect())
}

/// Faithful port of `run(query, documents, options)` from `evidence-gate-lab/src/gate.mjs`.
pub fn run_b0_gate(
    query: &str,
    documents: &[EvidenceSpan],
    config: &B0Config,
) -> Result<B0GateOutput, RcCiteError> {
    if query.trim().is_empty() {
        return Err(RcCiteError::InvalidInput("Query is required.".to_string()));
    }
    if !config.min_coverage.is_finite() || !(0.0..=1.0).contains(&config.min_coverage) {
        return Err(RcCiteError::InvalidInput(
            "Invalid evidence budget or coverage threshold.".to_string(),
        ));
    }
    if config.capability != "read" || !config.granted.iter().any(|g| g == &config.capability) {
        return Ok(B0GateOutput {
            status: "abstained".to_string(),
            reason: "This reference pipeline only permits authorized reads.".to_string(),
            claims: Vec::new(),
            context_words: 0,
            best_score: 0.0,
        });
    }

    let ranked = retrieve_b0(query, documents)?;
    let best_score = ranked.first().map(|d| d.score).unwrap_or(0.0);
    let qualified: Vec<B0RetrievedDoc> = ranked
        .into_iter()
        .filter(|d| d.score >= config.min_coverage)
        .collect();
    if qualified.is_empty() {
        return Ok(B0GateOutput {
            status: "abstained".to_string(),
            reason: "No public evidence reaches the requested lexical coverage.".to_string(),
            claims: Vec::new(),
            context_words: 0,
            best_score,
        });
    }

    let mut remaining = config.budget_words;
    let mut selected = Vec::new();
    for d in qualified {
        if d.word_count <= remaining {
            remaining -= d.word_count;
            selected.push(d);
        }
    }
    if selected.is_empty() {
        return Ok(B0GateOutput {
            status: "abstained".to_string(),
            reason: "No complete evidence passage fits the word budget.".to_string(),
            claims: Vec::new(),
            context_words: 0,
            best_score,
        });
    }

    let selected_spans: Vec<EvidenceSpan> = selected
        .iter()
        .map(|d| EvidenceSpan::new(&d.id, &d.title, &d.text))
        .collect();
    let quote_inputs: Vec<(String, String, String)> = selected
        .iter()
        .map(|d| (d.text.clone(), d.id.clone(), d.title.clone()))
        .collect();
    let claims = verify_b0_quotes(&quote_inputs, &selected_spans)?;
    if claims.iter().any(|c| !c.verified) {
        return Ok(B0GateOutput {
            status: "abstained".to_string(),
            reason: "Citation verification failed.".to_string(),
            claims: Vec::new(),
            context_words: 0,
            best_score,
        });
    }

    Ok(B0GateOutput {
        status: "supported".to_string(),
        reason: "Extractive evidence only; assess relevance before making a decision.".to_string(),
        claims,
        context_words: config.budget_words - remaining,
        best_score,
    })
}

/// Evaluate frozen baseline `B0` lexical coverage score for a claim against candidate evidence spans
/// (no D4/D5 invariant veto, no conflict detector, no conformal calibration).
/// Returns `(best_lexical_coverage_score, best_doc_id, exact_quote_match, accepted_at_0_4)`.
pub fn score_b0_claim(
    claim_text: &str,
    evidence: &[EvidenceSpan],
    min_coverage: f64,
) -> (f64, Option<String>, bool, bool) {
    let claim_words: HashSet<String> = unicode_words(claim_text).into_iter().collect();
    if claim_words.is_empty() {
        return (0.0, None, false, false);
    }
    let norm_claim = normalize_tokens(claim_text);

    let mut best_score = 0.0f64;
    let mut best_id: Option<String> = None;
    let mut exact_quote = false;

    for span in evidence
        .iter()
        .filter(|e| e.visibility == Visibility::Public)
    {
        let combined = format!("{} {}", span.text, span.title);
        let vocab: HashSet<String> = unicode_words(&combined).into_iter().collect();
        let hits = claim_words.iter().filter(|w| vocab.contains(*w)).count();
        let score = hits as f64 / claim_words.len() as f64;
        let is_exact = !norm_claim.is_empty()
            && format!(" {} ", normalize_tokens(&span.text)).contains(&format!(" {norm_claim} "));
        let better = score > best_score
            || ((score - best_score).abs() <= f64::EPSILON
                && best_id
                    .as_deref()
                    .map_or(true, |cur| span.effective_id() < cur));
        if better {
            best_score = score;
            best_id = Some(span.effective_id().to_string());
            exact_quote = is_exact;
        }
    }

    (best_score, best_id, exact_quote, best_score >= min_coverage)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn b0_gate_matches_evidence_gate_lab_semantics() {
        let docs = vec![
            EvidenceSpan::new(
                "d1",
                "Latency Budget",
                "Perplexity Photon achieves 160 ms p50 search latency in Rust.",
            ),
            EvidenceSpan::new("d2", "Private", "Secret internal latency is 10 ms.")
                .with_visibility(Visibility::Restricted),
        ];
        let out = run_b0_gate("Photon 160 ms p50 latency", &docs, &B0Config::default()).unwrap();
        assert_eq!(out.status, "supported");
        assert_eq!(out.claims.len(), 1);
        assert!(out.claims[0].verified);

        // Unauthorized capability abstains cleanly
        let denied = run_b0_gate(
            "Photon 160 ms",
            &docs,
            &B0Config {
                capability: "write".to_string(),
                ..B0Config::default()
            },
        )
        .unwrap();
        assert_eq!(denied.status, "abstained");
    }
}
