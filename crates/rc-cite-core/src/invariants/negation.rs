//! Negation/modality scope detection and scientific antonym polarity inversion checks.

use std::collections::HashSet;

use crate::text::{content_lemmas, stem_lite, unicode_words};
use crate::types::{InvariantFinding, InvariantKind, VetoSeverity};

/// Curated antonym pairs `(positive_pole, negative_pole)` covering scientific, biomedical,
/// and systems verification claims.
const ANTONYM_PAIRS: &[(&str, &str)] = &[
    ("essential", "nonessential"),
    ("essential", "dispensable"),
    ("required", "dispensable"),
    ("required", "unnecessary"),
    ("necessary", "unnecessary"),
    ("sufficient", "insufficient"),
    ("present", "absent"),
    ("positive", "negative"),
    ("direct", "indirect"),
    ("safe", "unsafe"),
    ("effective", "ineffective"),
    ("sensitive", "resistant"),
    ("susceptible", "resistant"),
    ("active", "inactive"),
    ("soluble", "insoluble"),
    ("viable", "nonviable"),
    ("toxic", "nontoxic"),
    ("invasive", "noninvasive"),
    ("coding", "noncoding"),
    ("benign", "malignant"),
    ("acute", "chronic"),
    ("dominant", "recessive"),
    ("associated", "unassociated"),
    ("correlated", "uncorrelated"),
    ("significant", "insignificant"),
    ("consistent", "inconsistent"),
    ("dependent", "independent"),
    ("valid", "invalid"),
    ("true", "false"),
    ("always", "never"),
    ("all", "none"),
    ("supports", "refutes"),
    ("protects", "harms"),
    ("protective", "harmful"),
    ("causes", "prevents"),
    ("causes", "protects"),
    ("earlier", "later"),
    ("before", "after"),
    ("older", "younger"),
    ("male", "female"),
    ("mutant", "wildtype"),
    ("exogenous", "endogenous"),
    ("aerobic", "anaerobic"),
    ("reversible", "irreversible"),
    ("stable", "unstable"),
    ("deterministic", "nondeterministic"),
    ("exact", "approximate"),
    ("synchronous", "asynchronous"),
    ("public", "private"),
    ("authorized", "unauthorized"),
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NegationProfile {
    pub cues: Vec<String>,
    pub negated_predicate: bool,
}

fn is_negation_word(word: &str) -> bool {
    matches!(
        word,
        "not"
            | "never"
            | "no"
            | "none"
            | "neither"
            | "nor"
            | "without"
            | "cannot"
            | "lack"
            | "lacks"
            | "lacked"
            | "lacking"
            | "absent"
            | "absence"
            | "unable"
            | "incapable"
            | "fails"
            | "failed"
            | "fail"
            | "refutes"
            | "refuted"
            | "false"
            | "incorrect"
            | "untrue"
            | "unlikely"
            | "rarely"
            | "seldom"
    ) || word.ends_with("n't")
        || matches!(
            word,
            "dont"
                | "doesnt"
                | "didnt"
                | "wont"
                | "cant"
                | "couldnt"
                | "shouldnt"
                | "isnt"
                | "arent"
                | "wasnt"
                | "werent"
                | "hasnt"
                | "havent"
                | "hadnt"
        )
}

/// Extract active predicate-level negation cues from a sentence, filtering out
/// non-negating English idioms (`"not only"`, `"no more than"`, `"no less than"`, `"no doubt"`).
pub fn analyze_negation(text: &str) -> NegationProfile {
    // Also catch contracted negations before `unicode_words` strips apostrophes
    let raw_lower = text.to_ascii_lowercase();
    let words = unicode_words(text);
    let mut cues = Vec::new();

    for (i, w) in words.iter().enumerate() {
        let next = words.get(i + 1).map(String::as_str);
        let next2 = words.get(i + 2).map(String::as_str);

        // Skip non-negating idioms & comparator phrases
        if w == "not"
            && matches!(
                next,
                Some("only")
                    | Some("least")
                    | Some("more")
                    | Some("less")
                    | Some("over")
                    | Some("under")
                    | Some("above")
                    | Some("below")
            )
        {
            continue;
        }
        if w == "no"
            && matches!(
                next,
                Some("more") | Some("less") | Some("greater") | Some("fewer") | Some("doubt")
            )
        {
            continue;
        }
        // "no longer" counts as one single negation cue, not two
        if w == "no" && next == Some("longer") {
            cues.push("no longer".to_string());
            continue;
        }
        // "fails to" / "failed to" / "fail to"
        if matches!(w.as_str(), "fail" | "fails" | "failed") && next == Some("to") {
            cues.push(format!("{w} to"));
            continue;
        }
        // "not" followed by "t" artifact from contraction ("don't" -> ["don", "t"])
        if w == "t"
            && i > 0
            && matches!(
                words[i - 1].as_str(),
                "don"
                    | "doesn"
                    | "didn"
                    | "won"
                    | "can"
                    | "couldn"
                    | "shouldn"
                    | "isn"
                    | "aren"
                    | "wasn"
                    | "weren"
                    | "hasn"
                    | "haven"
                    | "hadn"
            )
        {
            cues.push(format!("{}'t", words[i - 1]));
            continue;
        }
        // "no" inside "no. 4" (number abbreviation) is not negation
        if w == "no" && next.is_some_and(|n| n.chars().all(|c| c.is_ascii_digit())) {
            continue;
        }
        // "without" followed by a verb/noun phrase is negation
        if is_negation_word(w) {
            // Avoid double-counting "neither ... nor" as even-parity double negation!
            if w == "nor" && cues.iter().any(|c| c == "neither") {
                continue;
            }
            // Avoid "no significant ..." if next2 is handled, still negation!
            let _ = next2;
            cues.push(w.clone());
        }
    }

    // Catch explicit `non-<word>` prefix negations (e.g., `non-essential`, `non-coding`, `non-toxic`)
    for token in raw_lower.split_whitespace() {
        let cleaned = token.trim_matches(|c: char| !c.is_alphanumeric() && c != '-');
        if let Some(rest) = cleaned.strip_prefix("non-") {
            if matches!(
                rest,
                "essential"
                    | "coding"
                    | "toxic"
                    | "invasive"
                    | "viable"
                    | "significant"
                    | "specific"
                    | "deterministic"
                    | "linear"
                    | "zero"
                    | "functional"
                    | "pathogenic"
            ) {
                cues.push(format!("non-{rest}"));
            }
        }
    }

    let negated_predicate = cues.len() % 2 == 1;
    NegationProfile {
        cues,
        negated_predicate,
    }
}

fn normalized_word_set(text: &str) -> HashSet<String> {
    let mut set = HashSet::new();
    for raw in text.split_whitespace() {
        let lower = raw
            .to_ascii_lowercase()
            .trim_matches(|c: char| !c.is_alphanumeric() && c != '-')
            .to_string();
        if lower.is_empty() {
            continue;
        }
        // Collapse hyphenated `non-essential` -> `nonessential`, `wild-type` -> `wildtype`
        let collapsed = lower.replace('-', "");
        set.insert(collapsed.clone());
        set.insert(stem_lite(&collapsed));
    }
    for w in unicode_words(text) {
        set.insert(w.clone());
        set.insert(stem_lite(&w));
    }
    set
}

fn has_local_negation_before_word(text: &str, target_word: &str) -> bool {
    let words = unicode_words(text);
    let target_stem = stem_lite(target_word);
    for (i, w) in words.iter().enumerate() {
        if w == target_word || stem_lite(w) == target_stem {
            let start = i.saturating_sub(3);
            for prev in &words[start..i] {
                if matches!(
                    prev.as_str(),
                    "not" | "never" | "no" | "cannot" | "without" | "t"
                ) {
                    return true;
                }
            }
        }
    }
    false
}

fn select_best_negation_clause<'a>(
    claim_topic: &HashSet<String>,
    evidence_sentence: &'a str,
) -> &'a str {
    if evidence_sentence.len() < 80 {
        return evidence_sentence;
    }
    let mut clauses: Vec<&str> = Vec::new();
    for part in evidence_sentence.split([';', ':']) {
        let lower = part.to_ascii_lowercase();
        let mut split_done = false;
        for sep in [
            ", whereas ",
            ", while ",
            ", although ",
            ", but ",
            ", however",
        ] {
            if let Some(pos) = lower.find(sep) {
                let left = part[..pos].trim();
                let right = part[pos + sep.len()..].trim();
                if left.split_whitespace().count() >= 4 && right.split_whitespace().count() >= 4 {
                    clauses.push(left);
                    clauses.push(right);
                    split_done = true;
                    break;
                }
            }
        }
        if !split_done {
            let trimmed = part.trim();
            if trimmed.split_whitespace().count() >= 4 {
                clauses.push(trimmed);
            }
        }
    }
    if clauses.len() <= 1 {
        return evidence_sentence;
    }
    clauses
        .into_iter()
        .max_by_key(|c| {
            let ls: HashSet<String> = content_lemmas(c).into_iter().collect();
            ls.intersection(claim_topic).count()
        })
        .unwrap_or(evidence_sentence)
}

fn negation_cue_near_shared_concept(text: &str, shared_lemmas: &HashSet<String>) -> bool {
    let words = unicode_words(text);
    for (i, w) in words.iter().enumerate() {
        let is_cue = is_negation_word(w)
            || (w == "t"
                && i > 0
                && matches!(
                    words[i - 1].as_str(),
                    "don"
                        | "doesn"
                        | "didn"
                        | "won"
                        | "can"
                        | "couldn"
                        | "shouldn"
                        | "isn"
                        | "aren"
                        | "wasn"
                        | "weren"
                        | "hasn"
                        | "haven"
                        | "hadn"
                ));
        if is_cue {
            let lo = i.saturating_sub(4);
            let hi = (i + 6).min(words.len());
            for neighbor in &words[lo..hi] {
                if shared_lemmas.contains(&stem_lite(neighbor)) {
                    return true;
                }
            }
        }
    }
    false
}

/// Check negation polarity and antonym inversions between an atomic claim
/// and its best-aligned evidence sentence.
pub fn check_negation_and_antonym_invariants(
    claim: &str,
    evidence_sentence: &str,
) -> Vec<InvariantFinding> {
    let cl_lemmas: HashSet<String> = content_lemmas(claim).into_iter().collect();
    let cl_topic_owned: HashSet<String> = cl_lemmas
        .iter()
        .filter(|w| !is_negation_word(w))
        .cloned()
        .collect();
    let ev_scope = select_best_negation_clause(&cl_topic_owned, evidence_sentence);
    let ev_lemmas: HashSet<String> = content_lemmas(ev_scope).into_iter().collect();
    let ev_topic: HashSet<String> = ev_lemmas
        .iter()
        .filter(|w| !is_negation_word(w))
        .cloned()
        .collect();

    let shared_set: HashSet<String> = cl_topic_owned.intersection(&ev_topic).cloned().collect();
    let shared_topic = shared_set.len();
    let topic_coverage = if cl_topic_owned.is_empty() {
        0.0
    } else {
        shared_topic as f64 / cl_topic_owned.len() as f64
    };

    // Guardrail: require real topical alignment between claim and aligned clause
    if shared_topic < 2 || topic_coverage < 0.30 {
        return Vec::new();
    }

    let mut findings = Vec::new();
    let cl_words = normalized_word_set(claim);
    let ev_words = normalized_word_set(ev_scope);

    // 1. Check explicit antonym polarity flips (accounting for local negation equivalence,
    // e.g., `"is not necessary"` == `"is unnecessary"`!).
    // Require strong alignment (`topic_coverage >= 0.45 && shared_topic >= 3`, or shorter claims
    // with `topic_coverage >= 0.50`) so cross-noun modifiers in long abstracts don't false-veto.
    let mut antonym_handled_negation = false;
    if topic_coverage >= 0.42 && (shared_topic >= 3 || cl_topic_owned.len() <= 4) {
        for &(pos, neg) in ANTONYM_PAIRS {
            let pos_stem = stem_lite(pos);
            let neg_stem = stem_lite(neg);

            let cl_has_pos = cl_words.contains(pos) || cl_words.contains(&pos_stem);
            let cl_has_neg = cl_words.contains(neg) || cl_words.contains(&neg_stem);
            let ev_has_pos = ev_words.contains(pos) || ev_words.contains(&pos_stem);
            let ev_has_neg = ev_words.contains(neg) || ev_words.contains(&neg_stem);

            if cl_has_pos && !cl_has_neg && ev_has_neg && !ev_has_pos {
                let cl_negated = has_local_negation_before_word(claim, pos);
                let ev_negated = has_local_negation_before_word(ev_scope, neg);
                if cl_negated != ev_negated {
                    antonym_handled_negation = true;
                } else {
                    findings.push(InvariantFinding {
                        kind: InvariantKind::NegationFlip,
                        severity: VetoSeverity::HardVeto,
                        claim_fragment: pos.to_string(),
                        evidence_fragment: neg.to_string(),
                        detail: format!(
                            "Antonym polarity flip: claim states '{pos}' while aligned evidence states '{neg}'"
                        ),
                    });
                    return findings;
                }
            } else if cl_has_neg && !cl_has_pos && ev_has_pos && !ev_has_neg {
                let cl_negated = has_local_negation_before_word(claim, neg);
                let ev_negated = has_local_negation_before_word(ev_scope, pos);
                if cl_negated != ev_negated {
                    antonym_handled_negation = true;
                } else {
                    findings.push(InvariantFinding {
                        kind: InvariantKind::NegationFlip,
                        severity: VetoSeverity::HardVeto,
                        claim_fragment: neg.to_string(),
                        evidence_fragment: pos.to_string(),
                        detail: format!(
                            "Antonym polarity flip: claim states '{neg}' while aligned evidence states '{pos}'"
                        ),
                    });
                    return findings;
                }
            }
        }
    }

    if antonym_handled_negation {
        return findings;
    }

    // 2. Check direct predicate negation polarity flip (`not`/`never`/`no`/`fails to`/`without`),
    // requiring strong topical alignment AND that a negation cue actually sits near a shared concept.
    let cl_neg = analyze_negation(claim);
    let ev_neg = analyze_negation(ev_scope);

    if cl_neg.negated_predicate != ev_neg.negated_predicate
        && topic_coverage >= 0.45
        && shared_topic >= 3
    {
        let neg_text = if cl_neg.negated_predicate {
            claim
        } else {
            ev_scope
        };
        if negation_cue_near_shared_concept(neg_text, &shared_set) {
            let cl_frag = if cl_neg.cues.is_empty() {
                "<affirmative>".to_string()
            } else {
                cl_neg.cues.join(", ")
            };
            let ev_frag = if ev_neg.cues.is_empty() {
                "<affirmative>".to_string()
            } else {
                ev_neg.cues.join(", ")
            };
            findings.push(InvariantFinding {
                kind: InvariantKind::NegationFlip,
                severity: VetoSeverity::HardVeto,
                claim_fragment: cl_frag.clone(),
                evidence_fragment: ev_frag.clone(),
                detail: format!(
                    "Negation scope inversion: claim polarity ({}) disagrees with evidence polarity ({})",
                    cl_frag, ev_frag
                ),
            });
        }
    }

    findings
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catches_direct_negation_and_antonym_flips() {
        let f1 = check_negation_and_antonym_invariants(
            "Aspirin prevents stroke in healthy elderly adults.",
            "Aspirin does not prevent stroke in healthy elderly adults.",
        );
        assert_eq!(f1.len(), 1);
        assert_eq!(f1[0].kind, InvariantKind::NegationFlip);

        let f2 = check_negation_and_antonym_invariants(
            "Gene X is essential for embryonic survival.",
            "Gene X is dispensable for embryonic survival.",
        );
        assert_eq!(f2.len(), 1);
        assert_eq!(f2[0].kind, InvariantKind::NegationFlip);
    }

    #[test]
    fn allows_double_negative_equivalence() {
        let f = check_negation_and_antonym_invariants(
            "Gene X is not necessary for cell division.",
            "Gene X is unnecessary for cell division.",
        );
        assert!(
            f.is_empty(),
            "expected double-negative equivalence to pass, got {f:?}"
        );
    }
}
