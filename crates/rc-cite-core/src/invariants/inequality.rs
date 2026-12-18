//! Comparator parsing (`>`, `>=`, `<`, `<=`, `at least`, `under`, `exceeds`)
//! and directional trend detection (`increased`/`decreased`/`inhibits`/`promotes`).

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::text::{content_lemmas, unicode_words};
use crate::types::{InvariantFinding, InvariantKind, VetoSeverity};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Comparator {
    Eq,
    Approx,
    Gt,
    Ge,
    Lt,
    Le,
}

impl Comparator {
    pub fn symbol(self) -> &'static str {
        match self {
            Self::Eq => "=",
            Self::Approx => "~",
            Self::Gt => ">",
            Self::Ge => ">=",
            Self::Lt => "<",
            Self::Le => "<=",
        }
    }
}

/// Detect comparator phrase immediately preceding a numeric expression.
pub fn parse_leading_comparator(prefix: &str) -> Option<Comparator> {
    let trimmed = prefix.trim_end();
    if trimmed.ends_with(">=") || trimmed.ends_with('≥') {
        return Some(Comparator::Ge);
    }
    if trimmed.ends_with("<=") || trimmed.ends_with('≤') {
        return Some(Comparator::Le);
    }
    if trimmed.ends_with('>') {
        return Some(Comparator::Gt);
    }
    if trimmed.ends_with('<') {
        return Some(Comparator::Lt);
    }
    if trimmed.ends_with('~') || trimmed.ends_with('≈') {
        return Some(Comparator::Approx);
    }
    if trimmed.ends_with('=') {
        return Some(Comparator::Eq);
    }

    let words = unicode_words(trimmed);
    let n = words.len();
    if n == 0 {
        return None;
    }

    let tail3 = if n >= 3 {
        format!("{} {} {}", words[n - 3], words[n - 2], words[n - 1])
    } else {
        String::new()
    };
    let tail2 = if n >= 2 {
        format!("{} {}", words[n - 2], words[n - 1])
    } else {
        String::new()
    };
    let tail1 = words[n - 1].as_str();

    match tail3.as_str() {
        "no less than" | "not less than" | "equal or greater" | "greater or equal" => {
            return Some(Comparator::Ge);
        }
        "no more than" | "not more than" | "no greater than" | "not greater than"
        | "less or equal" => {
            return Some(Comparator::Le);
        }
        "at least over" | "strictly greater than" | "strictly more than" => {
            return Some(Comparator::Gt);
        }
        "strictly less than" | "strictly under" | "strictly below" => {
            return Some(Comparator::Lt);
        }
        _ => {}
    }

    match tail2.as_str() {
        "at least" | "minimum of" | "min of" | "not under" | "not below" => {
            return Some(Comparator::Ge);
        }
        "at most" | "up to" | "maximum of" | "max of" | "not over" | "not above" => {
            return Some(Comparator::Le);
        }
        "greater than" | "more than" | "higher than" | "larger than" | "bigger than"
        | "longer than" | "faster than" | "older than" | "in excess" | "excess of" => {
            return Some(Comparator::Gt);
        }
        "less than" | "fewer than" | "lower than" | "smaller than" | "shorter than"
        | "slower than" | "younger than" => {
            return Some(Comparator::Lt);
        }
        "equal to" => return Some(Comparator::Eq),
        _ => {}
    }

    match tail1 {
        "exceeds" | "exceeded" | "exceeding" | "exceed" | "above" | "over" | "beyond"
        | "surpasses" | "surpassed" => Some(Comparator::Gt),
        "under" | "below" | "beneath" | "sub" => Some(Comparator::Lt),
        "minimum" => Some(Comparator::Ge),
        "maximum" => Some(Comparator::Le),
        "approximately" | "approx" | "about" | "around" | "roughly" | "nearly" | "circa" => {
            Some(Comparator::Approx)
        }
        "exactly" | "equals" => Some(Comparator::Eq),
        _ => None,
    }
}

/// Detect comparator phrase immediately following a numeric expression (e.g., `"50% or more"`).
pub fn parse_trailing_comparator(suffix: &str) -> Option<Comparator> {
    let words = unicode_words(suffix);
    if words.len() >= 2 {
        let head2 = format!("{} {}", words[0], words[1]);
        match head2.as_str() {
            "or more" | "or higher" | "or greater" | "or above" | "and above" | "and over" => {
                return Some(Comparator::Ge);
            }
            "or less" | "or lower" | "or fewer" | "or below" | "and below" | "and under" => {
                return Some(Comparator::Le);
            }
            _ => {}
        }
    }
    None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundCheck {
    Compatible,
    InequalityViolation,
    ValueMismatch,
}

/// Evaluate whether an evidence quantity (`ev_val`, optional `ev_high`, `ev_cmp`)
/// entails or contradicts a claim quantity (`cl_val`, optional `cl_high`, `cl_cmp`).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_numeric_bound(
    cl_val: f64,
    cl_high: Option<f64>,
    cl_cmp: Option<Comparator>,
    ev_val: f64,
    ev_high: Option<f64>,
    ev_cmp: Option<Comparator>,
    rel_tol: f64,
    abs_floor: f64,
) -> BoundCheck {
    let tol = (cl_val.abs().max(ev_val.abs()) * rel_tol).max(abs_floor);
    let approx_tol = (cl_val.abs().max(ev_val.abs()) * rel_tol.max(0.05)).max(abs_floor);

    // Claim range `[cl_val, cl_h]`
    if let Some(cl_h) = cl_high {
        let ev_lo = ev_val;
        let ev_hi = ev_high.unwrap_or(ev_val);
        // Evidence range or point overlaps claim range within tolerance
        if ev_hi + tol >= cl_val && ev_lo - tol <= cl_h {
            return BoundCheck::Compatible;
        }
        return BoundCheck::ValueMismatch;
    }

    // Evidence range `[ev_val, ev_h]` vs point or inequality claim
    if let Some(ev_h) = ev_high {
        return match cl_cmp {
            Some(Comparator::Gt) => {
                if ev_h > cl_val + tol {
                    BoundCheck::Compatible
                } else {
                    BoundCheck::InequalityViolation
                }
            }
            Some(Comparator::Ge) => {
                if ev_h + tol >= cl_val {
                    BoundCheck::Compatible
                } else {
                    BoundCheck::InequalityViolation
                }
            }
            Some(Comparator::Lt) => {
                if ev_val < cl_val - tol {
                    BoundCheck::Compatible
                } else {
                    BoundCheck::InequalityViolation
                }
            }
            Some(Comparator::Le) => {
                if ev_val <= cl_val + tol {
                    BoundCheck::Compatible
                } else {
                    BoundCheck::InequalityViolation
                }
            }
            Some(Comparator::Approx) => {
                if cl_val + approx_tol >= ev_val && cl_val - approx_tol <= ev_h {
                    BoundCheck::Compatible
                } else {
                    BoundCheck::ValueMismatch
                }
            }
            Some(Comparator::Eq) | None => {
                if cl_val + tol >= ev_val && cl_val - tol <= ev_h {
                    BoundCheck::Compatible
                } else {
                    BoundCheck::ValueMismatch
                }
            }
        };
    }

    // Both single values, possibly with comparators
    match (cl_cmp, ev_cmp) {
        // Claim asserts `x > c`
        (Some(Comparator::Gt), Some(Comparator::Lt | Comparator::Le)) => {
            if ev_val <= cl_val + tol {
                BoundCheck::InequalityViolation
            } else {
                BoundCheck::Compatible
            }
        }
        (Some(Comparator::Gt), Some(Comparator::Gt | Comparator::Ge)) => {
            if ev_val + tol >= cl_val {
                BoundCheck::Compatible
            } else {
                BoundCheck::InequalityViolation
            }
        }
        (Some(Comparator::Gt), _) => {
            if ev_val > cl_val {
                BoundCheck::Compatible
            } else {
                BoundCheck::InequalityViolation
            }
        }

        // Claim asserts `x >= c`
        (Some(Comparator::Ge), Some(Comparator::Lt)) => {
            if ev_val <= cl_val + tol {
                BoundCheck::InequalityViolation
            } else {
                BoundCheck::Compatible
            }
        }
        (Some(Comparator::Ge), Some(Comparator::Le)) => {
            if ev_val < cl_val - tol {
                BoundCheck::InequalityViolation
            } else {
                BoundCheck::Compatible
            }
        }
        (Some(Comparator::Ge), Some(Comparator::Gt | Comparator::Ge)) => {
            if ev_val + tol >= cl_val {
                BoundCheck::Compatible
            } else {
                BoundCheck::InequalityViolation
            }
        }
        (Some(Comparator::Ge), _) => {
            if ev_val + tol >= cl_val {
                BoundCheck::Compatible
            } else {
                BoundCheck::InequalityViolation
            }
        }

        // Claim asserts `x < c`
        (Some(Comparator::Lt), Some(Comparator::Gt | Comparator::Ge)) => {
            if ev_val + tol >= cl_val {
                BoundCheck::InequalityViolation
            } else {
                BoundCheck::Compatible
            }
        }
        (Some(Comparator::Lt), Some(Comparator::Lt | Comparator::Le)) => {
            if ev_val <= cl_val + tol {
                BoundCheck::Compatible
            } else {
                BoundCheck::InequalityViolation
            }
        }
        (Some(Comparator::Lt), _) => {
            if ev_val < cl_val {
                BoundCheck::Compatible
            } else {
                BoundCheck::InequalityViolation
            }
        }

        // Claim asserts `x <= c`
        (Some(Comparator::Le), Some(Comparator::Gt)) => {
            if ev_val + tol >= cl_val {
                BoundCheck::InequalityViolation
            } else {
                BoundCheck::Compatible
            }
        }
        (Some(Comparator::Le), Some(Comparator::Ge)) => {
            if ev_val > cl_val + tol {
                BoundCheck::InequalityViolation
            } else {
                BoundCheck::Compatible
            }
        }
        (Some(Comparator::Le), Some(Comparator::Lt | Comparator::Le)) => {
            if ev_val <= cl_val + tol {
                BoundCheck::Compatible
            } else {
                BoundCheck::InequalityViolation
            }
        }
        (Some(Comparator::Le), _) => {
            if ev_val <= cl_val + tol {
                BoundCheck::Compatible
            } else {
                BoundCheck::InequalityViolation
            }
        }

        // Evidence has inequality while claim asserts an exact point `cl_val`
        (Some(Comparator::Eq) | None, Some(Comparator::Gt)) => {
            if cl_val > ev_val - tol {
                BoundCheck::Compatible
            } else {
                BoundCheck::InequalityViolation
            }
        }
        (Some(Comparator::Eq) | None, Some(Comparator::Ge)) => {
            if cl_val + tol >= ev_val {
                BoundCheck::Compatible
            } else {
                BoundCheck::InequalityViolation
            }
        }
        (Some(Comparator::Eq) | None, Some(Comparator::Lt)) => {
            if cl_val < ev_val + tol {
                BoundCheck::Compatible
            } else {
                BoundCheck::InequalityViolation
            }
        }
        (Some(Comparator::Eq) | None, Some(Comparator::Le)) => {
            if cl_val <= ev_val + tol {
                BoundCheck::Compatible
            } else {
                BoundCheck::InequalityViolation
            }
        }

        // Approximate match
        (Some(Comparator::Approx), _) | (_, Some(Comparator::Approx)) => {
            if (cl_val - ev_val).abs() <= approx_tol {
                BoundCheck::Compatible
            } else {
                BoundCheck::ValueMismatch
            }
        }

        // Exact comparison within tolerance
        (Some(Comparator::Eq) | None, Some(Comparator::Eq) | None) => {
            if (cl_val - ev_val).abs() <= tol {
                BoundCheck::Compatible
            } else {
                BoundCheck::ValueMismatch
            }
        }
    }
}

/// Evaluate whether two numeric assertions (`a` and `b`) are mutually **consistent**
/// (jointly satisfiable) for cross-document conflict detection. Unlike one-sided entailment
/// (`evaluate_numeric_bound`), same-direction inequalities such as `x > 50` and `x > 60`
/// (or `x < 50` and `x < 60`) are jointly satisfiable and MUST NOT trigger a false conflict.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_numeric_consistency(
    a_val: f64,
    a_high: Option<f64>,
    a_cmp: Option<Comparator>,
    b_val: f64,
    b_high: Option<f64>,
    b_cmp: Option<Comparator>,
    rel_tol: f64,
    abs_floor: f64,
) -> BoundCheck {
    if a_high.is_none() && b_high.is_none() {
        match (a_cmp, b_cmp) {
            (Some(Comparator::Gt | Comparator::Ge), Some(Comparator::Gt | Comparator::Ge))
            | (Some(Comparator::Lt | Comparator::Le), Some(Comparator::Lt | Comparator::Le)) => {
                return BoundCheck::Compatible;
            }
            _ => {}
        }
    }
    evaluate_numeric_bound(
        a_val, a_high, a_cmp, b_val, b_high, b_cmp, rel_tol, abs_floor,
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Direction {
    Up,
    Down,
    Unchanged,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirectionalMention {
    pub cue: String,
    pub direction: Direction,
    pub negated: bool,
    pub token_index: usize,
}

impl DirectionalMention {
    /// Effective signed polarity: `+1` for Up, `-1` for Down, `0` for Unchanged or negated direction.
    pub fn contradicts(&self, other: &Self) -> bool {
        match (self.negated, other.negated) {
            (false, false) => self.direction != other.direction,
            // "does not increase" vs "increases" -> direct contradiction!
            (true, false) | (false, true) => {
                self.direction == other.direction && self.direction != Direction::Unchanged
            }
            // "does not increase" vs "does not decrease" -> both compatible with unchanged
            (true, true) => false,
        }
    }
}

fn classify_direction_word(word: &str) -> Option<Direction> {
    match word {
        "increase" | "increases" | "increased" | "increasing" | "rise" | "rises" | "rose"
        | "rising" | "elevate" | "elevates" | "elevated" | "elevating" | "elevation"
        | "enhance" | "enhances" | "enhanced" | "enhancing" | "promote" | "promotes"
        | "promoted" | "promoting" | "activate" | "activates" | "activated" | "activating"
        | "activation" | "stimulate" | "stimulates" | "stimulated" | "stimulating"
        | "upregulate" | "upregulates" | "upregulated" | "upregulating" | "upregulation"
        | "boost" | "boosts" | "boosted" | "accelerate" | "accelerates" | "accelerated"
        | "grow" | "grows" | "grew" | "growing" | "expand" | "expands" | "expanded" | "amplify"
        | "amplifies" | "amplified" | "worsen" | "worsens" | "worsened" | "prolong"
        | "prolongs" | "prolonged" | "augment" | "augments" | "augmented" | "higher"
        | "greater" | "faster" | "longer" | "larger" => Some(Direction::Up),

        "decrease" | "decreases" | "decreased" | "decreasing" | "reduce" | "reduces"
        | "reduced" | "reducing" | "reduction" | "decline" | "declines" | "declined" | "drop"
        | "drops" | "dropped" | "fall" | "falls" | "fell" | "inhibit" | "inhibits"
        | "inhibited" | "inhibiting" | "inhibition" | "suppress" | "suppresses" | "suppressed"
        | "suppressing" | "suppression" | "block" | "blocks" | "blocked" | "blocking"
        | "attenuate" | "attenuates" | "attenuated" | "downregulate" | "downregulates"
        | "downregulated" | "downregulating" | "downregulation" | "diminish" | "diminishes"
        | "diminished" | "impair" | "impairs" | "impaired" | "shrink" | "shrinks" | "shrank"
        | "shorten" | "shortens" | "shortened" | "slow" | "slows" | "slowed" | "prevent"
        | "prevents" | "prevented" | "mitigate" | "mitigates" | "mitigated" | "deplete"
        | "depletes" | "depleted" | "abolish" | "abolishes" | "abolished" | "repress"
        | "represses" | "repressed" | "antagonize" | "antagonizes" | "antagonized" | "lower"
        | "lowers" | "lowered" | "fewer" | "slower" | "shorter" | "smaller" => {
            Some(Direction::Down)
        }

        "unchanged" | "unaffected" | "constant" | "invariant" => Some(Direction::Unchanged),
        _ => None,
    }
}

fn is_local_negator_before(words: &[String], idx: usize) -> bool {
    let start = idx.saturating_sub(3);
    for (j, w) in words[start..idx].iter().enumerate() {
        let pos = start + j;
        if matches!(
            w.as_str(),
            "not"
                | "never"
                | "cannot"
                | "without"
                | "neither"
                | "nor"
                | "fail"
                | "fails"
                | "failed"
                | "unable"
                | "no"
        ) || w.ends_with("n't")
        {
            // Exclude "not only" or "no more than"
            let next = words.get(pos + 1).map(String::as_str);
            if w == "not" && next == Some("only") {
                continue;
            }
            if w == "no" && matches!(next, Some("more") | Some("less") | Some("doubt")) {
                continue;
            }
            return true;
        }
    }
    false
}

/// Extract directional trend mentions from a sentence, tracking local negation scope.
pub fn extract_directions(text: &str) -> Vec<DirectionalMention> {
    let words = unicode_words(text);
    let mut mentions = Vec::new();

    // Check explicit multi-word "no effect" / "no change" / "no significant difference"
    for i in 0..words.len() {
        if words[i] == "no" {
            let next = words.get(i + 1).map(String::as_str);
            let next2 = words.get(i + 2).map(String::as_str);
            if matches!(
                (next, next2),
                (Some("effect"), _)
                    | (Some("change"), _)
                    | (Some("impact"), _)
                    | (Some("difference"), _)
                    | (
                        Some("significant"),
                        Some("effect" | "change" | "difference" | "increase" | "decrease")
                    )
            ) {
                mentions.push(DirectionalMention {
                    cue: format!("no {}", next.unwrap_or("")),
                    direction: Direction::Unchanged,
                    negated: false,
                    token_index: i,
                });
                continue;
            }
        }

        if let Some(dir) = classify_direction_word(&words[i]) {
            // Avoid treating "higher than" / "lower than" / "greater than" when followed by a number
            // because the numeric/inequality engine handles exact numeric comparators!
            if matches!(
                words[i].as_str(),
                "higher" | "lower" | "greater" | "fewer" | "larger" | "smaller"
            ) && words.get(i + 1).map(String::as_str) == Some("than")
                && words
                    .get(i + 2)
                    .is_some_and(|w| w.chars().next().is_some_and(|c| c.is_ascii_digit()))
            {
                continue;
            }

            let negated = is_local_negator_before(&words, i);
            mentions.push(DirectionalMention {
                cue: words[i].clone(),
                direction: dir,
                negated,
                token_index: i,
            });
        }
    }

    mentions
}

/// Select the best-matching clause inside a complex multi-clause sentence so subordinate
/// contrast clauses ("Although X had no effect on A, X inhibited B") do not invert polarity.
fn select_aligned_clause<'a>(claim: &str, evidence_sentence: &'a str) -> &'a str {
    let cl_lemmas: HashSet<String> = content_lemmas(claim).into_iter().collect();
    if cl_lemmas.is_empty() || evidence_sentence.len() < 80 {
        return evidence_sentence;
    }

    let mut clauses: Vec<&str> = Vec::new();
    for part in evidence_sentence.split([';', ':']) {
        let mut start = 0usize;
        let lower = part.to_ascii_lowercase();
        for sep in [
            ", whereas ",
            ", while ",
            ", although ",
            ", but ",
            ", however",
        ] {
            if let Some(pos) = lower.find(sep) {
                if sep == ", but " && lower[pos + sep.len()..].starts_with("not ") {
                    continue;
                }
                let left = part[start..pos].trim();
                let right = part[pos + sep.len()..].trim();
                if left.split_whitespace().count() >= 4 && right.split_whitespace().count() >= 4 {
                    clauses.push(left);
                    clauses.push(right);
                    start = part.len();
                    break;
                }
            }
        }
        if start < part.len() {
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
            ls.intersection(&cl_lemmas).count()
        })
        .unwrap_or(evidence_sentence)
}

/// Extract local non-stopword context lemmas within ±5 tokens of `token_index`.
fn local_direction_anchors(text: &str, token_index: usize) -> HashSet<String> {
    let words = unicode_words(text);
    let lo = token_index.saturating_sub(5);
    let hi = (token_index + 6).min(words.len());
    words[lo..hi]
        .iter()
        .filter(|w| {
            !crate::text::is_stopword(w) && w.len() >= 2 && classify_direction_word(w).is_none()
        })
        .map(|w| crate::text::stem_lite(w))
        .collect()
}

/// Detect double-negative causal constructions like `"Interruption of X attenuates Y"`
/// or `"Inhibiting X impairs Y"` where two `Down` cues invert each other into positive regulation.
fn has_double_down_causal_inversion(ev_dirs: &[DirectionalMention], ev_text: &str) -> bool {
    let down_count = ev_dirs
        .iter()
        .filter(|d| !d.negated && d.direction == Direction::Down)
        .count();
    if down_count >= 2 {
        return true;
    }
    let lower = ev_text.to_ascii_lowercase();
    down_count >= 1
        && (lower.contains("interruption of")
            || lower.contains("disruption of")
            || lower.contains("ablation of")
            || lower.contains("loss of")
            || lower.contains("knockout of")
            || lower.contains("deletion of")
            || lower.contains("depletion of")
            || lower.contains("blockade of"))
}

/// Compare directional trends between an atomic claim and an aligned evidence sentence.
/// Implements Predicate/Entity-Scoped Binding (H5a): requires overlapping content anchors
/// around the directional predicates and guards against double-negative causal inversions.
pub fn check_directional_invariants(claim: &str, evidence_sentence: &str) -> Vec<InvariantFinding> {
    let ev_scope = select_aligned_clause(claim, evidence_sentence);
    let claim_dirs = extract_directions(claim);
    let ev_dirs = extract_directions(ev_scope);
    if claim_dirs.is_empty() || ev_dirs.is_empty() {
        return Vec::new();
    }

    // Ignore participle subject modifiers at token_index == 0 when followed by a main verb
    // (e.g., "Activated Cdk5 regulates ..." -> "Activated" modifies Cdk5, not a directional claim!).
    let claim_words = unicode_words(claim);
    let active_claim_dirs: Vec<&DirectionalMention> = claim_dirs
        .iter()
        .filter(|d| {
            !(d.token_index == 0
                && matches!(
                    d.cue.as_str(),
                    "activated" | "elevated" | "reduced" | "increased" | "decreased" | "inhibited"
                )
                && claim_words.len() >= 4)
        })
        .collect();
    if active_claim_dirs.is_empty() {
        return Vec::new();
    }

    // Require shared non-directional content anchors
    let cl_lemmas: HashSet<String> = content_lemmas(claim).into_iter().collect();
    let ev_lemmas: HashSet<String> = content_lemmas(ev_scope).into_iter().collect();
    let shared = cl_lemmas.intersection(&ev_lemmas).count();
    let topic_cov = if cl_lemmas.is_empty() {
        0.0
    } else {
        shared as f64 / cl_lemmas.len() as f64
    };
    if shared < 2 || (cl_lemmas.len() >= 4 && topic_cov < 0.30) {
        return Vec::new();
    }

    // Guard against double-negative causal inversions ("Interruption of X attenuates Y")
    if has_double_down_causal_inversion(&ev_dirs, ev_scope) {
        return Vec::new();
    }

    // Causal-chain precision guard: if ANY active claim direction agrees with an evidence
    // direction, do not falsely veto on a secondary subject-modifier direction.
    let any_compatible = active_claim_dirs
        .iter()
        .any(|cd| ev_dirs.iter().any(|ed| !cd.contradicts(ed)));
    if any_compatible {
        return Vec::new();
    }

    let mut findings = Vec::new();
    for cd in &active_claim_dirs {
        let cl_anchors = local_direction_anchors(claim, cd.token_index);
        if let Some(conflict) = ev_dirs.iter().find(|ed| {
            if !cd.contradicts(ed) {
                return false;
            }
            // Predicate/entity anchor binding: require at least 1 shared content noun/entity
            // in the local ±5-token neighborhood of both directional cues!
            let ev_anchors = local_direction_anchors(ev_scope, ed.token_index);
            cl_anchors.intersection(&ev_anchors).next().is_some()
        }) {
            let cl_frag = if cd.negated {
                format!("not {}", cd.cue)
            } else {
                cd.cue.clone()
            };
            let ev_frag = if conflict.negated {
                format!("not {}", conflict.cue)
            } else {
                conflict.cue.clone()
            };
            findings.push(InvariantFinding {
                kind: InvariantKind::DirectionFlip,
                severity: VetoSeverity::HardVeto,
                claim_fragment: cl_frag.clone(),
                evidence_fragment: ev_frag.clone(),
                detail: format!(
                    "Directional polarity flip: claim asserts '{cl_frag}' ({:?}) while evidence states '{ev_frag}' ({:?})",
                    cd.direction, conflict.direction
                ),
            });
            break;
        }
    }

    findings
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inequality_bound_entailment_and_violation() {
        // 60 > 50 -> compatible
        assert_eq!(
            evaluate_numeric_bound(
                50.0,
                None,
                Some(Comparator::Gt),
                60.0,
                None,
                None,
                0.01,
                1e-9
            ),
            BoundCheck::Compatible
        );
        // 42 > 50 -> violation
        assert_eq!(
            evaluate_numeric_bound(
                50.0,
                None,
                Some(Comparator::Gt),
                42.0,
                None,
                None,
                0.01,
                1e-9
            ),
            BoundCheck::InequalityViolation
        );
        // claim > 50 vs evidence < 50 -> violation
        assert_eq!(
            evaluate_numeric_bound(
                50.0,
                None,
                Some(Comparator::Gt),
                50.0,
                None,
                Some(Comparator::Lt),
                0.01,
                1e-9
            ),
            BoundCheck::InequalityViolation
        );
    }

    #[test]
    fn catches_increased_vs_decreased_direction_flip() {
        let findings = check_directional_invariants(
            "Drug X increased mortality by 12%",
            "Drug X decreased mortality by 12%",
        );
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].kind, InvariantKind::DirectionFlip);
        assert_eq!(findings[0].severity, VetoSeverity::HardVeto);
    }

    #[test]
    fn catches_negated_direction_contradiction() {
        let findings = check_directional_invariants(
            "Drug X inhibits tumor growth in mice",
            "Drug X does not inhibit tumor growth in mice",
        );
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].kind, InvariantKind::DirectionFlip);
    }
}
