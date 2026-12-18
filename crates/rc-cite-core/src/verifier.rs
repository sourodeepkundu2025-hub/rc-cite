//! Hybrid claim-to-evidence verifier combining:
//! 1. BM25+ sentence/window span alignment
//! 2. Deterministic 256-dim subword/char-ngram + word-bigram dense cosine similarity
//! 3. Structural entailment-vs-contradiction probability margin (`P(entail) - P(contradict)`)
//! 4. Deterministic D4/D5 hard-veto override (caps verdict to `Contradicted`/`Unsupported`
//!    regardless of cosine/lexical overlap)
//! 5. Opt-in `--features onnx` external NLI probability hook with explicit `model_backend` provenance.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use crate::invariants::{check_invariants, has_hard_veto, InvariantConfig};
use crate::text::{
    content_lemmas, extract_salient_tokens, round6, split_sentences_with_spans, unicode_words,
};
use crate::types::{
    AtomicClaim, ClaimVerification, EvidenceSpan, GateConfig, InvariantFinding, InvariantKind,
    ScoreBreakdown, Verdict, Visibility,
};

const DENSE_DIM: usize = 256;

/// Corpus-level inverse document frequency table for BM25+ span alignment.
#[derive(Debug, Clone, Default)]
pub struct CorpusIdf {
    doc_count: usize,
    df: HashMap<String, usize>,
    avg_sent_len: f64,
}

impl CorpusIdf {
    pub fn from_evidence(spans: &[EvidenceSpan]) -> Self {
        let mut df: HashMap<String, usize> = HashMap::new();
        let mut total_sent_len = 0usize;
        let mut sent_count = 0usize;

        for span in spans {
            let mut seen_in_doc = HashSet::new();
            for lemma in content_lemmas(&span.text)
                .into_iter()
                .chain(content_lemmas(&span.title))
            {
                seen_in_doc.insert(lemma);
            }
            for lemma in seen_in_doc {
                *df.entry(lemma).or_insert(0) += 1;
            }
            for (_, _, sent) in split_sentences_with_spans(&span.text) {
                total_sent_len += content_lemmas(sent).len().max(1);
                sent_count += 1;
            }
        }

        let avg_sent_len = if sent_count == 0 {
            14.0
        } else {
            (total_sent_len as f64 / sent_count as f64).clamp(6.0, 40.0)
        };

        Self {
            doc_count: spans.len(),
            df,
            avg_sent_len,
        }
    }

    pub fn from_texts<'a, I>(texts: I) -> Self
    where
        I: IntoIterator<Item = &'a str>,
    {
        let mut df: HashMap<String, usize> = HashMap::new();
        let mut doc_count = 0usize;
        let mut total_sent_len = 0usize;
        let mut sent_count = 0usize;

        for text in texts {
            doc_count += 1;
            let seen: HashSet<String> = content_lemmas(text).into_iter().collect();
            for lemma in seen {
                *df.entry(lemma).or_insert(0) += 1;
            }
            for (_, _, sent) in split_sentences_with_spans(text) {
                total_sent_len += content_lemmas(sent).len().max(1);
                sent_count += 1;
            }
        }

        let avg_sent_len = if sent_count == 0 {
            14.0
        } else {
            (total_sent_len as f64 / sent_count as f64).clamp(6.0, 40.0)
        };

        Self {
            doc_count,
            df,
            avg_sent_len,
        }
    }

    pub fn idf(&self, term: &str) -> f64 {
        if self.doc_count >= 5 {
            let n = self.doc_count as f64;
            let df = *self.df.get(term).unwrap_or(&0) as f64;
            ((n - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.2)
        } else {
            // Smooth rarity prior when verifying standalone passages without a background corpus
            let len_boost = (term.len().min(12) as f64) * 0.12;
            let code_boost = if term.chars().any(|c| c.is_ascii_digit()) {
                0.55
            } else {
                0.0
            };
            1.0 + len_boost + code_boost
        }
    }

    pub fn avg_sent_len(&self) -> f64 {
        if self.avg_sent_len > 0.0 {
            self.avg_sent_len
        } else {
            14.0
        }
    }
}

/// Optional external NLI logits/probabilities (supplied via ONNX sidecar/batch scorer or MCP `doc_nli`).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ExternalNliProbs {
    pub p_entail: f64,
    pub p_contradict: f64,
    pub p_neutral: f64,
}

#[cfg(feature = "onnx")]
/// Opt-in adapter interface for ONNX MiniCheck / DeBERTa NLI cross-encoders.
/// Keeps `rc-cite-core` `#![forbid(unsafe_code)]` while tagging reports as `onnx_neural`.
pub trait OnnxNliProvider: Send + Sync {
    fn model_id(&self) -> &str;
    fn score_pair(&self, premise: &str, hypothesis: &str) -> Option<ExternalNliProbs>;
}

/// Deterministic FNV-1a 64-bit hash + SplitMix64 finalizer for signed feature hashing.
#[inline]
fn hash_feature(seed: u64, bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ seed;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

#[inline]
fn add_hashed_bytes(vec: &mut [f64; DENSE_DIM], seed: u64, bytes: &[u8], weight: f64) {
    let h = hash_feature(seed, bytes);
    let idx = (h as usize) & (DENSE_DIM - 1);
    let sign = if ((h >> 63) & 1) == 0 { 1.0 } else { -1.0 };
    vec[idx] += sign * weight;
}

/// Compute deterministic L2-normalized 256-dim dense vector over word lemmas,
/// word bigrams, and zero-allocation byte 3/4-grams (captures morphological & scientific stems).
pub fn embed_dense_256(text: &str) -> [f64; DENSE_DIM] {
    let mut vec = [0.0f64; DENSE_DIM];
    let raw_words = unicode_words(text);
    let lemmas = content_lemmas(text);

    for w in &raw_words {
        if w.len() >= 2 {
            add_hashed_bytes(&mut vec, 0x1111_2222, w.as_bytes(), 1.0);
        }
    }

    let mut scratch = [0u8; 64];
    for lemma in &lemmas {
        let lb = lemma.as_bytes();
        add_hashed_bytes(&mut vec, 0x3333_4444, lb, 1.5);
        // Zero-allocation padded 3-grams and 4-grams on stack buffer
        let copy_len = lb.len().min(62);
        scratch[0] = b'^';
        scratch[1..1 + copy_len].copy_from_slice(&lb[..copy_len]);
        scratch[1 + copy_len] = b'$';
        let padded = &scratch[..copy_len + 2];
        for win in padded.windows(3) {
            add_hashed_bytes(&mut vec, 0x5555_6666, win, 0.45);
        }
        for win in padded.windows(4) {
            add_hashed_bytes(&mut vec, 0x7777_8888, win, 0.55);
        }
    }

    // Zero-allocation content word bigrams on stack buffer
    let mut bg_buf = [0u8; 96];
    for pair in lemmas.windows(2) {
        let a = pair[0].as_bytes();
        let b = pair[1].as_bytes();
        let a_len = a.len().min(46);
        let b_len = b.len().min(46);
        bg_buf[..a_len].copy_from_slice(&a[..a_len]);
        bg_buf[a_len] = b'_';
        bg_buf[a_len + 1..a_len + 1 + b_len].copy_from_slice(&b[..b_len]);
        add_hashed_bytes(&mut vec, 0x9999_aaaa, &bg_buf[..a_len + 1 + b_len], 1.15);
    }

    let norm = vec.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm > 1e-12 {
        for x in &mut vec {
            *x /= norm;
        }
    }
    vec
}

/// Cosine similarity between two L2-normalized 256-dim dense embeddings.
pub fn dense_cosine(a: &[f64; DENSE_DIM], b: &[f64; DENSE_DIM]) -> f64 {
    let dot: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    dot.clamp(-1.0, 1.0)
}

/// Normalized BM25+ (`k1=1.2, b=0.75, delta=0.5`) span similarity in `[0.0, 1.0]`.
pub fn bm25_span_score(claim_lemmas: &[String], doc_lemmas: &[String], idf: &CorpusIdf) -> f64 {
    if claim_lemmas.is_empty() || doc_lemmas.is_empty() {
        return 0.0;
    }
    let k1 = 1.2f64;
    let b = 0.75f64;
    let delta = 0.5f64;
    let avgdl = idf.avg_sent_len();
    let dl = doc_lemmas.len() as f64;
    let cl = claim_lemmas.len() as f64;

    let mut doc_tf: HashMap<&str, usize> = HashMap::new();
    for t in doc_lemmas {
        *doc_tf.entry(t.as_str()).or_insert(0) += 1;
    }
    let mut claim_tf: BTreeMap<&str, usize> = BTreeMap::new();
    for t in claim_lemmas {
        *claim_tf.entry(t.as_str()).or_insert(0) += 1;
    }

    let mut score = 0.0f64;
    let mut self_score = 0.0f64;

    for (term, &q_tf) in &claim_tf {
        let w_idf = idf.idf(term);
        let qf = q_tf as f64;
        let self_norm = (qf * (k1 + 1.0)) / (qf + k1 * (1.0 - b + b * (cl / avgdl))) + delta;
        self_score += w_idf * self_norm;

        if let Some(&d_tf) = doc_tf.get(term) {
            let tf = d_tf as f64;
            let norm = (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (dl / avgdl))) + delta;
            score += w_idf * norm;
        }
    }

    if self_score <= 1e-12 {
        0.0
    } else {
        (score / self_score).clamp(0.0, 1.0)
    }
}

/// Structural entailment-vs-contradiction probability estimator for the local deterministic backend.
/// Returns `(p_entail, p_contradict, p_neutral, margin)`.
#[allow(clippy::too_many_arguments)]
fn structural_nli_probs(
    claim_text: &str,
    claim_lemmas: &[String],
    candidate_text: &str,
    candidate_lemmas: &[String],
    span_title: &str,
    bm25: f64,
    cos: f64,
    idf: &CorpusIdf,
) -> (f64, f64, f64, f64) {
    let cand_set: HashSet<&str> = candidate_lemmas.iter().map(String::as_str).collect();
    let title_lemmas: HashSet<String> = content_lemmas(span_title).into_iter().collect();

    // 1. IDF-weighted claim concept coverage inside the aligned window
    let mut total_w = 0.0f64;
    let mut hit_w = 0.0f64;
    for t in claim_lemmas {
        let w = idf.idf(t);
        total_w += w;
        if cand_set.contains(t.as_str()) {
            hit_w += w;
        } else if title_lemmas.contains(t) {
            hit_w += 0.65 * w;
        }
    }
    let idf_recall = if total_w > 1e-9 { hit_w / total_w } else { 0.0 };

    // 2. Salient entity / acronym / gene-symbol grounding recall
    let salient = extract_salient_tokens(claim_text);
    let salient_recall = if salient.is_empty() {
        idf_recall
    } else {
        let hits = salient
            .iter()
            .filter(|s| cand_set.contains(s.as_str()) || title_lemmas.contains(*s))
            .count();
        hits as f64 / salient.len() as f64
    };

    // 3. Local bigram / co-occurrence proximity alignment inside candidate window
    let bigram_score = if claim_lemmas.len() >= 2 {
        let mut pos_map: HashMap<&str, Vec<usize>> = HashMap::new();
        for (idx, tok) in candidate_lemmas.iter().enumerate() {
            pos_map.entry(tok.as_str()).or_default().push(idx);
        }
        let mut pairs = 0usize;
        let mut close_hits = 0usize;
        for win in claim_lemmas.windows(2) {
            pairs += 1;
            if let (Some(p1), Some(p2)) =
                (pos_map.get(win[0].as_str()), pos_map.get(win[1].as_str()))
            {
                let close = p1.iter().any(|&a| p2.iter().any(|&b| a.abs_diff(b) <= 5));
                if close {
                    close_hits += 1;
                }
            }
        }
        if pairs == 0 {
            0.0
        } else {
            close_hits as f64 / pairs as f64
        }
    } else {
        idf_recall
    };

    // 4. Soft numeric/directional alignment cues (hard vetoes override afterward)
    let cl_qs = crate::invariants::numeric::extract_quantities(claim_text);
    let ev_qs = crate::invariants::numeric::extract_quantities(candidate_text);
    let numeric_signal: f64 = if cl_qs.is_empty() {
        0.0
    } else if ev_qs.is_empty() {
        // Claim asserts specific numbers absent from evidence -> pulls toward neutral/unsupported
        -0.45
    } else {
        let matched = cl_qs.iter().any(|cq| {
            ev_qs.iter().any(|eq| {
                cq.dimension == eq.dimension
                    && (cq.canonical_value - eq.canonical_value).abs()
                        <= cq.canonical_value.abs().max(eq.canonical_value.abs()) * 0.02 + 1e-6
            })
        });
        if matched {
            0.40
        } else {
            -0.35
        }
    };

    let cl_dirs = crate::invariants::inequality::extract_directions(claim_text);
    let ev_dirs = crate::invariants::inequality::extract_directions(candidate_text);
    let dir_signal: f64 = if !cl_dirs.is_empty() && !ev_dirs.is_empty() {
        let agrees = cl_dirs
            .iter()
            .any(|cd| ev_dirs.iter().any(|ed| !cd.contradicts(ed)));
        let conflicts = cl_dirs
            .iter()
            .any(|cd| ev_dirs.iter().any(|ed| cd.contradicts(ed)));
        if conflicts && !agrees {
            -1.15
        } else if agrees {
            0.30
        } else {
            0.0
        }
    } else {
        0.0
    };

    let z_entail = -1.65
        + 1.65 * idf_recall
        + 1.10 * salient_recall
        + 0.75 * bigram_score
        + 0.65 * cos.max(0.0)
        + 0.45 * bm25
        + numeric_signal.max(0.0)
        + dir_signal.max(0.0);

    let z_contradict = -1.90
        + 1.35 * (-dir_signal).max(0.0)
        + 0.90 * (-numeric_signal).max(0.0)
        + 0.50 * (1.0 - salient_recall) * idf_recall;

    let z_neutral = 0.25 + 1.25 * (1.0 - idf_recall) + 0.85 * (1.0 - salient_recall);

    let max_z = z_entail.max(z_contradict).max(z_neutral);
    let e_ent = (z_entail - max_z).exp();
    let e_con = (z_contradict - max_z).exp();
    let e_neu = (z_neutral - max_z).exp();
    let denom = e_ent + e_con + e_neu;

    let p_entail = e_ent / denom;
    let p_contradict = e_con / denom;
    let p_neutral = e_neu / denom;
    let margin = (p_entail - p_contradict).clamp(-1.0, 1.0);

    (p_entail, p_contradict, p_neutral, margin)
}

#[derive(Debug, Clone)]
pub struct VerificationInput<'a> {
    pub claim: &'a AtomicClaim,
    pub evidence: &'a [EvidenceSpan],
    pub external_nli: Option<ExternalNliProbs>,
    /// Optional per-`doc_id` neural NLI probabilities (e.g. from ONNX DeBERTa-v3-xsmall).
    pub doc_nli: Option<&'a HashMap<String, ExternalNliProbs>>,
}

#[derive(Debug, Clone)]
pub struct HybridVerifier {
    config: GateConfig,
    idf: Arc<CorpusIdf>,
}

impl HybridVerifier {
    pub fn new(config: GateConfig, idf: Arc<CorpusIdf>) -> Self {
        Self { config, idf }
    }

    pub fn config(&self) -> &GateConfig {
        &self.config
    }

    pub fn idf(&self) -> &CorpusIdf {
        &self.idf
    }

    /// Find the best-aligned sentence inside a single evidence span along with its raw relevance score.
    pub fn best_sentence_for_span(
        &self,
        claim_text: &str,
        span: &EvidenceSpan,
    ) -> (String, f64, f64) {
        let claim_lemmas = content_lemmas(claim_text);
        let claim_vec = embed_dense_256(claim_text);
        let sentences = split_sentences_with_spans(&span.text);
        if sentences.is_empty() {
            return (span.text.clone(), 0.0, 0.0);
        }

        let mut best_sent = sentences[0].2.to_string();
        let mut best_bm25 = 0.0f64;
        let mut best_cos = 0.0f64;
        let mut best_comb = -1.0f64;

        for (_, _, sent) in &sentences {
            let s_lemmas = content_lemmas(sent);
            let bm25 = bm25_span_score(&claim_lemmas, &s_lemmas, &self.idf);
            let s_vec = embed_dense_256(sent);
            let cos = dense_cosine(&claim_vec, &s_vec).max(0.0);
            let comb = 0.55 * bm25 + 0.45 * cos;
            if comb > best_comb {
                best_comb = comb;
                best_sent = (*sent).to_string();
                best_bm25 = bm25;
                best_cos = cos;
            }
        }

        (best_sent, best_bm25, best_cos)
    }

    /// Score and verify a single atomic claim against candidate evidence spans.
    pub fn verify(&self, input: VerificationInput<'_>) -> ClaimVerification {
        let claim_text = if input.claim.clean_text.is_empty() {
            input.claim.text.as_str()
        } else {
            input.claim.clean_text.as_str()
        };
        let claim_lemmas = content_lemmas(claim_text);
        let claim_vec = embed_dense_256(claim_text);

        let public_spans: Vec<&EvidenceSpan> = input
            .evidence
            .iter()
            .filter(|e| e.visibility == Visibility::Public && !e.text.trim().is_empty())
            .collect();

        if public_spans.is_empty() || claim_lemmas.is_empty() {
            return ClaimVerification {
                claim: input.claim.clone(),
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
                    effective_score: Some(0.0),
                },
                invariant_findings: Vec::new(),
                verdict: Verdict::Unsupported {
                    best_evidence_id: None,
                    score: 0.0,
                    reason: "no public evidence spans available".to_string(),
                },
                accepted_under_threshold: false,
                d4_d5_vetoed: false,
            };
        }

        struct CandidateEval {
            evidence_id: String,
            best_sentence: String,
            full_text: String,
            scores: ScoreBreakdown,
            findings: Vec<InvariantFinding>,
            hard_vetoed: bool,
        }

        let inv_cfg = InvariantConfig {
            numeric_rel_tol: self.config.numeric_rel_tol,
            strict_binary_iec_bytes: self.config.strict_binary_iec_bytes,
            strict_ungrounded_numeric: self.config.strict_ungrounded_numeric,
            conflict_satisfiability_mode: false,
        };

        let mut evaluated: Vec<CandidateEval> = Vec::with_capacity(public_spans.len());

        for span in public_spans {
            let sentences = split_sentences_with_spans(&span.text);
            let mut doc_lemmas: HashSet<String> = content_lemmas(&span.title).into_iter().collect();

            // Coarse-to-fine candidate window selection:
            // 1. Score all sentences with fast BM25+ once while accumulating document lemmas.
            //    Slightly down-weight purely introductory OBJECTIVE/METHODS/MAIN OUTCOME headers
            //    so RESULTS/CONCLUSIONS rationales win alignment on structured abstracts.
            // 2. Keep only top-3 highest-BM25 sentences + top-2 composite + adjacent window (<= 5 windows).
            let mut windows: Vec<(String, String, Vec<String>)> = Vec::with_capacity(5);
            if sentences.is_empty() {
                let sl = content_lemmas(&span.text);
                for l in &sl {
                    doc_lemmas.insert(l.clone());
                }
                windows.push((span.text.clone(), span.text.clone(), sl));
            } else {
                let mut sent_lemmas: Vec<Vec<String>> = Vec::with_capacity(sentences.len());
                let mut sent_scores: Vec<(usize, f64)> = Vec::with_capacity(sentences.len());
                for (idx, (_, _, s)) in sentences.iter().enumerate() {
                    let sl = content_lemmas(s);
                    let mut sb = bm25_span_score(&claim_lemmas, &sl, &self.idf);
                    let s_low = s.trim_start().to_ascii_lowercase();
                    if s_low.starts_with("objective")
                        || s_low.starts_with("main outcome measures")
                        || s_low.starts_with("background")
                        || s_low.starts_with("design, setting")
                    {
                        sb *= 0.80;
                    }
                    for l in &sl {
                        doc_lemmas.insert(l.clone());
                    }
                    sent_lemmas.push(sl);
                    sent_scores.push((idx, sb));
                }
                sent_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

                let top_k = sent_scores.len().min(3);
                for &(idx, _) in &sent_scores[..top_k] {
                    let s = sentences[idx].2;
                    windows.push((s.to_string(), s.to_string(), sent_lemmas[idx].clone()));
                }
                if sent_scores.len() >= 2 {
                    let i0 = sent_scores[0].0;
                    let i1 = sent_scores[1].0;
                    let combined = format!("{} {}", sentences[i0].2, sentences[i1].2);
                    let mut comb_lemmas = sent_lemmas[i0].clone();
                    comb_lemmas.extend(sent_lemmas[i1].iter().cloned());
                    windows.push((combined, sentences[i0].2.to_string(), comb_lemmas));
                    if i0 + 1 < sentences.len() && i0 + 1 != i1 {
                        let adj = format!("{} {}", sentences[i0].2, sentences[i0 + 1].2);
                        let mut adj_lemmas = sent_lemmas[i0].clone();
                        adj_lemmas.extend(sent_lemmas[i0 + 1].iter().cloned());
                        windows.push((adj, sentences[i0].2.to_string(), adj_lemmas));
                    }
                }
            }

            let mut doc_total_w = 0.0f64;
            let mut doc_hit_w = 0.0f64;
            for t in &claim_lemmas {
                let w = self.idf.idf(t);
                doc_total_w += w;
                if doc_lemmas.contains(t) {
                    doc_hit_w += w;
                }
            }
            let doc_idf_recall = if doc_total_w > 1e-9 {
                (doc_hit_w / doc_total_w).clamp(0.0, 1.0)
            } else {
                0.0
            };

            let mut best_win: Option<(String, String, ScoreBreakdown)> = None;

            for (win_text, anchor_sentence, win_lemmas) in windows {
                let local_bm25 = bm25_span_score(&claim_lemmas, &win_lemmas, &self.idf);
                let bm25 = (0.60 * local_bm25 + 0.40 * doc_idf_recall).clamp(0.0, 1.0);
                let win_vec = embed_dense_256(&win_text);
                let cos = dense_cosine(&claim_vec, &win_vec).max(0.0);

                let span_ext_nli = input
                    .doc_nli
                    .and_then(|m| m.get(&span.doc_id).copied())
                    .or(input.external_nli);
                let (p_entail, p_contradict, p_neutral, margin) = if let Some(ext) = span_ext_nli {
                    let m = (ext.p_entail - ext.p_contradict).clamp(-1.0, 1.0);
                    (ext.p_entail, ext.p_contradict, ext.p_neutral, m)
                } else {
                    structural_nli_probs(
                        claim_text,
                        &claim_lemmas,
                        &win_text,
                        &win_lemmas,
                        &span.title,
                        bm25,
                        cos,
                        &self.idf,
                    )
                };

                // Spec §6.3 Eq. 2
                let hybrid = self.config.omega_lex * bm25
                    + self.config.omega_vec * cos
                    + self.config.omega_nli * margin;

                let breakdown = ScoreBreakdown {
                    bm25_span: round6(bm25),
                    dense_cosine: round6(cos),
                    entailment_margin: round6(margin),
                    p_entail: round6(p_entail),
                    p_contradict: round6(p_contradict),
                    p_neutral: round6(p_neutral),
                    hybrid_score: round6(hybrid),
                    effective_score: Some(round6(hybrid)),
                };

                if best_win.as_ref().map_or(true, |(_, _, prev)| {
                    breakdown.hybrid_score > prev.hybrid_score
                }) {
                    best_win = Some((win_text, anchor_sentence, breakdown));
                }
            }

            let (_, best_sentence, mut breakdown) = best_win.unwrap();

            let findings = if self.config.enable_d4_d5_veto {
                check_invariants(claim_text, &best_sentence, &span.text, &inv_cfg)
            } else {
                Vec::new()
            };
            let hard_vetoed = has_hard_veto(&findings);
            if hard_vetoed {
                breakdown.effective_score = None;
            }

            evaluated.push(CandidateEval {
                evidence_id: span.effective_id().to_string(),
                best_sentence,
                full_text: span.text.clone(),
                scores: breakdown,
                findings,
                hard_vetoed,
            });
        }

        // Choose the highest-relevance evidence span strictly independently of
        // `self.config.acceptance_threshold` (lambda) so that the invariant veto indicator
        // V(c, E) is lambda-invariant (Theorem 1 premise): if a non-vetoed span scores within
        // 0.05 of a vetoed top span and has non-negative score, prefer the clean supporting span;
        // otherwise keep the top span (triggering Contradicted when vetoed).
        evaluated.sort_by(|a, b| {
            b.scores
                .hybrid_score
                .total_cmp(&a.scores.hybrid_score)
                .then_with(|| a.evidence_id.cmp(&b.evidence_id))
        });

        let top_raw = evaluated[0].scores.hybrid_score;
        let chosen_idx = if evaluated[0].hard_vetoed {
            evaluated
                .iter()
                .position(|e| !e.hard_vetoed && e.scores.hybrid_score >= (top_raw - 0.05).max(0.0))
                .unwrap_or(0)
        } else {
            0
        };

        let chosen = evaluated.swap_remove(chosen_idx);
        let _ = chosen.full_text;

        if chosen.hard_vetoed {
            let only_ungrounded = chosen
                .findings
                .iter()
                .all(|f| f.kind == InvariantKind::UngroundedNumeric);
            let verdict = if only_ungrounded {
                Verdict::Unsupported {
                    best_evidence_id: Some(chosen.evidence_id.clone()),
                    score: chosen.scores.hybrid_score,
                    reason: chosen
                        .findings
                        .first()
                        .map(|f| f.detail.clone())
                        .unwrap_or_else(|| "ungrounded numeric claim".to_string()),
                }
            } else {
                Verdict::Contradicted {
                    evidence_id: chosen.evidence_id.clone(),
                    score: chosen.scores.hybrid_score,
                    veto_reasons: chosen.findings.clone(),
                }
            };
            return ClaimVerification {
                claim: input.claim.clone(),
                best_evidence_id: Some(chosen.evidence_id),
                best_evidence_sentence: Some(chosen.best_sentence),
                scores: chosen.scores,
                invariant_findings: chosen.findings,
                verdict,
                accepted_under_threshold: false,
                d4_d5_vetoed: true,
            };
        }

        // Strict inequality `>` matches Split-CRC right-continuity (Theorem 1 / crc.rs:accepts).
        let accepted = chosen.scores.hybrid_score > self.config.acceptance_threshold;
        let neural_contradicted = matches!(
            self.config.model_backend,
            crate::types::ModelBackend::OnnxNeural { .. }
        ) && chosen.scores.p_contradict > 0.5
            && chosen.scores.p_contradict > chosen.scores.p_entail;
        let verdict = if accepted {
            Verdict::Supported {
                evidence_id: chosen.evidence_id.clone(),
                score: chosen.scores.hybrid_score,
            }
        } else if neural_contradicted {
            Verdict::Contradicted {
                evidence_id: chosen.evidence_id.clone(),
                score: chosen.scores.hybrid_score,
                veto_reasons: Vec::new(),
            }
        } else {
            Verdict::Unsupported {
                best_evidence_id: Some(chosen.evidence_id.clone()),
                score: chosen.scores.hybrid_score,
                reason: format!(
                    "hybrid score {:.6} does not strictly exceed acceptance threshold {:.6}",
                    chosen.scores.hybrid_score, self.config.acceptance_threshold
                ),
            }
        };

        ClaimVerification {
            claim: input.claim.clone(),
            best_evidence_id: Some(chosen.evidence_id),
            best_evidence_sentence: Some(chosen.best_sentence),
            scores: chosen.scores,
            invariant_findings: chosen.findings,
            verdict,
            accepted_under_threshold: accepted,
            d4_d5_vetoed: false,
        }
    }
}
