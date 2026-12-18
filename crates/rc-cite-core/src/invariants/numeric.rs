//! Structured numeric quantity extraction and tolerance/unit/inequality verification.
//! Handles integers, decimals, comma-grouped numbers, scientific notation (`1.5e-4`, `2.5 x 10^6`),
//! magnitude suffixes (`K/M/B/T`, `thousand`/`million`/`billion`/`trillion`), `%`, `pp`,
//! currencies, SI/IEC units, ranges (`10-20%`, `between 10 and 20 ms`), and written fractions.

use std::collections::HashSet;

use crate::invariants::inequality::{
    evaluate_numeric_bound, evaluate_numeric_consistency, parse_leading_comparator,
    parse_trailing_comparator, BoundCheck, Comparator,
};
use crate::invariants::units::{
    is_binary_decimal_byte_mismatch, parse_currency_prefix, parse_unit_token, Dimension, UnitSpec,
};
use crate::text::content_lemmas;
use crate::types::{InvariantFinding, InvariantKind, VetoSeverity};

#[derive(Debug, Clone, PartialEq)]
pub struct NumericQuantity {
    pub raw: String,
    pub raw_value: f64,
    pub canonical_value: f64,
    pub canonical_high: Option<f64>,
    pub unit: Option<UnitSpec>,
    pub dimension: Dimension,
    pub comparator: Option<Comparator>,
    pub is_year: bool,
    pub context_lemmas: HashSet<String>,
    pub byte_start: usize,
    pub byte_end: usize,
}

fn parse_magnitude_word(word: &str) -> Option<f64> {
    match word.to_ascii_lowercase().as_str() {
        "hundred" => Some(1e2),
        "thousand" => Some(1e3),
        "million" => Some(1e6),
        "billion" => Some(1e9),
        "trillion" => Some(1e12),
        _ => None,
    }
}

fn is_numeric_start_allowed(text: &str, idx: usize) -> bool {
    if idx == 0 {
        return true;
    }
    let prev = text[..idx].chars().next_back().unwrap_or(' ');
    // Reject numbers embedded inside alphanumeric identifiers like `p95`, `CD4`, `BRCA1`, `INT4`, `H1`.
    if prev.is_alphanumeric() || prev == '_' {
        return false;
    }
    // Reject hyphenated identifiers like `IL-6`, `COVID-19`, `CVE-2024` and gene slashes like `OCT3/4`.
    if prev == '-' || prev == '/' {
        let before_sep = text[..idx - prev.len_utf8()]
            .chars()
            .next_back()
            .unwrap_or(' ');
        if before_sep.is_alphanumeric() {
            return false;
        }
    }
    true
}

/// Extract context lemmas around `[start..end]` inside `text`.
fn extract_context_window(text: &str, start: usize, end: usize) -> HashSet<String> {
    let left_slice = &text[..start];
    let right_slice = &text[end..];
    let mut ctx = HashSet::new();
    for lemma in content_lemmas(left_slice).into_iter().rev().take(4) {
        if !lemma.chars().all(|c| c.is_ascii_digit()) {
            ctx.insert(lemma);
        }
    }
    for lemma in content_lemmas(right_slice).into_iter().take(4) {
        if !lemma.chars().all(|c| c.is_ascii_digit()) {
            ctx.insert(lemma);
        }
    }
    ctx
}

fn parse_number_at(s: &str) -> Option<(f64, usize)> {
    let bytes = s.as_bytes();
    let len = bytes.len();
    if len == 0 {
        return None;
    }
    let mut i = 0usize;
    if matches!(bytes[i], b'+' | b'-') {
        i += 1;
    }
    let mut saw_digit = false;
    let mut saw_dot = false;
    while i < len {
        // Support British/medical middle-dot decimals like `11·9 million` (`U+00B7`, UTF-8 `[0xC2, 0xB7]`)
        if !saw_dot
            && saw_digit
            && i + 2 < len
            && bytes[i] == 0xC2
            && bytes[i + 1] == 0xB7
            && bytes[i + 2].is_ascii_digit()
        {
            saw_dot = true;
            i += 2;
            continue;
        }
        match bytes[i] {
            b'0'..=b'9' => {
                saw_digit = true;
                i += 1;
            }
            b',' if saw_digit
                && !saw_dot
                && i + 3 < len
                && bytes[i + 1].is_ascii_digit()
                && bytes[i + 2].is_ascii_digit()
                && bytes[i + 3].is_ascii_digit() =>
            {
                i += 1;
            }
            b'.' if !saw_dot && i + 1 < len && bytes[i + 1].is_ascii_digit() => {
                saw_dot = true;
                i += 1;
            }
            _ => break,
        }
    }
    if !saw_digit {
        return None;
    }

    // Scientific notation `1.5e-4`, `3e6`, `2E+5` — guard against uppercase antibody/gene codes
    // like `10E8` or `2E4` by requiring lowercase `e`, a decimal point, or an explicit `+/-` exponent sign.
    let save_i = i;
    if i < len && matches!(bytes[i], b'e' | b'E') {
        let mut j = i + 1;
        let has_sign = j < len && matches!(bytes[j], b'+' | b'-');
        if has_sign {
            j += 1;
        }
        let exp_start = j;
        while j < len && bytes[j].is_ascii_digit() {
            j += 1;
        }
        let valid_sci = j > exp_start && (bytes[i] == b'e' || saw_dot || has_sign);
        if valid_sci {
            i = j;
        } else {
            i = save_i;
        }
    }

    let cleaned: String = s[..i]
        .replace('·', ".")
        .chars()
        .filter(|&c| c != ',')
        .collect();
    let mut val: f64 = cleaned.parse().ok()?;

    // Also handle `2.5 x 10^6` / `2.5 × 10^-3`
    let rest = &s[i..];
    let trimmed_rest = rest.trim_start();
    let ws_skip = rest.len() - trimmed_rest.len();
    for mult_sym in ["x 10^", "× 10^", "x10^", "×10^", "* 10^", "*10^"] {
        if let Some(after_pow) = trimmed_rest.strip_prefix(mult_sym) {
            let mut k = 0usize;
            let ab = after_pow.as_bytes();
            if k < ab.len() && matches!(ab[k], b'+' | b'-') {
                k += 1;
            }
            let d_start = k;
            while k < ab.len() && ab[k].is_ascii_digit() {
                k += 1;
            }
            if k > d_start {
                if let Ok(exp) = after_pow[..k].parse::<i32>() {
                    val *= 10f64.powi(exp);
                    i += ws_skip + mult_sym.len() + k;
                }
            }
            break;
        }
    }

    Some((val, i))
}

fn next_token_slice(s: &str) -> Option<(&str, usize)> {
    let trimmed = s.trim_start();
    let ws = s.len() - trimmed.len();
    if trimmed.is_empty() {
        return None;
    }
    let mut end = 0usize;
    for (idx, ch) in trimmed.char_indices() {
        if ch.is_whitespace() || matches!(ch, ',' | ';' | ')' | ']' | '(' | '[' | '"' | '\'') {
            break;
        }
        end = idx + ch.len_utf8();
    }
    if end == 0 {
        return None;
    }
    let tok = trimmed[..end].trim_end_matches('.');
    if tok.is_empty() {
        return None;
    }
    Some((tok, ws + tok.len()))
}

/// Extract all structured numeric quantities from `text`.
pub fn extract_quantities(text: &str) -> Vec<NumericQuantity> {
    let mut quantities = Vec::new();
    let len = text.len();
    let mut i = 0usize;

    while i < len {
        let ch = text[i..].chars().next().unwrap_or(' ');
        let starts_num = ch.is_ascii_digit()
            || (ch == '.'
                && text[i + 1..]
                    .chars()
                    .next()
                    .is_some_and(|n| n.is_ascii_digit()))
            || (ch == '-'
                && text[i + 1..]
                    .chars()
                    .next()
                    .is_some_and(|n| n.is_ascii_digit()));

        if !starts_num || !is_numeric_start_allowed(text, i) {
            i += ch.len_utf8();
            continue;
        }

        let Some((mut base_val, num_len)) = parse_number_at(&text[i..]) else {
            i += ch.len_utf8();
            continue;
        };

        let num_end = i + num_len;
        let mut span_start = i;
        let mut span_end = num_end;

        // Check leading currency symbol directly attached or immediately preceding (`$120`, `€50`, `USD 120`, `₹500`)
        let prefix_before = text[..i].trim_end();
        let mut unit: Option<UnitSpec> = None;
        let mut comparator_prefix = prefix_before;

        for sym in ["US$", "CA$", "A$", "Rs.", "$", "€", "£", "₹", "¥"] {
            if let Some(before_sym) = prefix_before.strip_suffix(sym) {
                if let Some(u) = parse_currency_prefix(sym) {
                    unit = Some(u);
                    span_start = before_sym.len();
                    comparator_prefix = before_sym;
                    break;
                }
            }
        }
        if unit.is_none() {
            if let Some(last_word) = prefix_before.split_whitespace().next_back() {
                if let Some(u) = parse_currency_prefix(last_word) {
                    unit = Some(u);
                    let pos = prefix_before.len() - last_word.len();
                    span_start = pos;
                    comparator_prefix = &prefix_before[..pos];
                }
            }
        }

        // Check leading comparator (`>=`, `at least`, `under`, `exceeds`, etc.)
        let mut comparator = parse_leading_comparator(comparator_prefix);

        // Check attached magnitude suffix (`10K`, `2.5M`, `1.2B`, `3T`) ONLY when followed by a
        // non-alphanumeric boundary (so cell lines like `3T3` or antibodies like `10E8`/`10EB` are NEVER misparsed!).
        let after_num = &text[span_end..];
        let mut scale_mult = 1.0f64;
        if let Some(first_c) = after_num.chars().next() {
            let second_c = after_num[first_c.len_utf8()..].chars().next();
            let boundary_after = second_c.map_or(true, |c| !c.is_alphanumeric());
            if boundary_after {
                match first_c {
                    'K' | 'k' => {
                        // Only treat uppercase `K` as Kelvin if preceded by space and no currency;
                        // attached `10K` / `$10K` / `50k` is thousands.
                        if unit.as_ref().is_some_and(|u| u.dimension.is_currency())
                            || first_c == 'k'
                            || (first_c == 'K' && base_val < 10_000.0)
                        {
                            // Wait: check if next word is "kelvin" or context is temperature!
                            let prefix_lower = comparator_prefix.to_ascii_lowercase();
                            if first_c == 'K'
                                && (prefix_lower.ends_with("temp")
                                    || prefix_lower.ends_with("temperature")
                                    || prefix_lower.ends_with("at"))
                            {
                                // leave for Kelvin parser below
                            } else {
                                scale_mult = 1e3;
                                span_end += 1;
                            }
                        }
                    }
                    'M' => {
                        // Attached `10M` or `$10M` -> million (note: `10 M` with space handled below)
                        scale_mult = 1e6;
                        span_end += 1;
                    }
                    'B' => {
                        // `$1.2B` or `2B` with currency -> billion; standalone `512B` -> bytes!
                        if unit.as_ref().is_some_and(|u| u.dimension.is_currency()) {
                            scale_mult = 1e9;
                            span_end += 1;
                        }
                    }
                    'T' if unit.as_ref().is_some_and(|u| u.dimension.is_currency())
                        || base_val < 1000.0 =>
                    {
                        scale_mult = 1e12;
                        span_end += 1;
                    }
                    _ => {}
                }
            }
        }

        // Check word magnitude (`10 million`, `2.5 billion`, `50 thousand`)
        if scale_mult == 1.0 {
            if let Some((tok, consumed)) = next_token_slice(&text[span_end..]) {
                if let Some(mult) = parse_magnitude_word(tok) {
                    scale_mult = mult;
                    span_end += consumed;
                }
            }
        }
        base_val *= scale_mult;

        // Check prevalence/ratio expressions: `"1 in 5 million"`, `"1 in 2,000"`, `"1/2000"`
        if unit.is_none() {
            let rest = &text[span_end..];
            let ratio_rhs = if let Some(after_slash) = rest.strip_prefix('/') {
                parse_number_at(after_slash).map(|(d, dlen)| (1usize, d, dlen, after_slash))
            } else if let Some(after_in) = rest.strip_prefix(" in ") {
                parse_number_at(after_in).map(|(d, dlen)| (4usize, d, dlen, after_in))
            } else {
                None
            };
            if let Some((sep_len, mut denom, dlen, after_sep)) = ratio_rhs {
                let mut denom_end = span_end + sep_len + dlen;
                if let Some((tok, consumed)) = next_token_slice(&after_sep[dlen..]) {
                    if let Some(mult) = parse_magnitude_word(tok) {
                        denom *= mult;
                        denom_end += consumed;
                    }
                }
                if denom >= 10.0 && base_val > 0.0 && base_val < denom {
                    let ratio_val = base_val / denom;
                    let raw_text = text[span_start..denom_end].trim().to_string();
                    quantities.push(NumericQuantity {
                        raw: raw_text,
                        raw_value: ratio_val,
                        canonical_value: ratio_val,
                        canonical_high: None,
                        unit: parse_unit_token("x"),
                        dimension: Dimension::Ratio,
                        comparator,
                        is_year: false,
                        context_lemmas: extract_context_window(text, span_start, denom_end),
                        byte_start: span_start,
                        byte_end: denom_end,
                    });
                    i = denom_end.max(i + 1);
                    continue;
                }
            }
        }

        // Check range: `10-20%`, `10–20 ms`, `10 to 20 mg`, `between 10 and 20 ms`
        let mut range_high_raw: Option<f64> = None;
        {
            let rest = &text[span_end..];
            let range_sep = if let Some(r) = rest.strip_prefix('-') {
                Some((1usize, r))
            } else if let Some(r) = rest.strip_prefix('–') {
                Some(('–'.len_utf8(), r))
            } else if let Some(r) = rest.strip_prefix(" to ") {
                Some((4usize, r))
            } else if comparator_prefix.to_ascii_lowercase().ends_with("between") {
                rest.strip_prefix(" and ").map(|r| (5usize, r))
            } else {
                None
            };

            if let Some((sep_len, after_sep)) = range_sep {
                if let Some((mut hi_val, hi_len)) = parse_number_at(after_sep) {
                    let mut hi_end = span_end + sep_len + hi_len;
                    if let Some((tok, consumed)) = next_token_slice(&text[hi_end..]) {
                        if let Some(mult) = parse_magnitude_word(tok) {
                            hi_val *= mult;
                            hi_end += consumed;
                        }
                    } else if scale_mult > 1.0 && hi_val < base_val {
                        // e.g. `10-20 million`
                    }
                    // Guard against years like `2020-2024` still being valid ranges, and require hi >= base
                    if hi_val >= base_val {
                        range_high_raw = Some(hi_val);
                        span_end = hi_end;
                    }
                }
            }
        }

        // Check trailing unit (`%`, `pp`, `percentage points`, `ms`, `MiB`, `°C`, `USD`, `-fold`, `x`)
        if unit.is_none() {
            let rest = &text[span_end..];
            if let Some(after_pct) = rest.strip_prefix('%') {
                let _ = after_pct;
                unit = parse_unit_token("%");
                span_end += 1;
            } else if rest.starts_with("°C") || rest.starts_with("°F") {
                let sym = &rest[..'°'.len_utf8() + 1];
                unit = parse_unit_token(sym);
                span_end += sym.len();
            } else if rest.starts_with("-fold") {
                unit = parse_unit_token("-fold");
                span_end += 5;
            } else if rest.starts_with('×') {
                unit = parse_unit_token("×");
                span_end += '×'.len_utf8();
            } else if let Some(r) = rest.strip_prefix('x') {
                if r.chars().next().map_or(true, |c| !c.is_alphanumeric()) {
                    unit = parse_unit_token("x");
                    span_end += 1;
                }
            } else if let Some((tok, consumed)) = next_token_slice(rest) {
                // Check two-word unit `"percentage points"` / `"percentage point"`
                let after_first = &rest[consumed..];
                if tok.eq_ignore_ascii_case("percentage") {
                    if let Some((tok2, consumed2)) = next_token_slice(after_first) {
                        if tok2.eq_ignore_ascii_case("point") || tok2.eq_ignore_ascii_case("points")
                        {
                            unit = parse_unit_token("percentage points");
                            span_end += consumed + consumed2;
                        }
                    }
                }
                // Check `"degrees Celsius"` / `"degrees Fahrenheit"`
                if unit.is_none()
                    && (tok.eq_ignore_ascii_case("degree") || tok.eq_ignore_ascii_case("degrees"))
                {
                    if let Some((tok2, consumed2)) = next_token_slice(after_first) {
                        if let Some(u) = parse_unit_token(tok2) {
                            if u.dimension == Dimension::Temperature {
                                unit = Some(u);
                                span_end += consumed + consumed2;
                            }
                        }
                    }
                }
                if unit.is_none() {
                    // Also handle compound dosage/rate units like `40mg/day`, `2mg/kg`, `5mM/L`
                    let base_tok = tok.split('/').next().unwrap_or(tok);
                    let is_bare_single_temp = matches!(base_tok, "c" | "C" | "f" | "F");
                    if !is_bare_single_temp {
                        if let Some(u) = parse_unit_token(base_tok) {
                            unit = Some(u);
                            span_end += consumed;
                        }
                    }
                }
            }
        }

        // Reject alphanumeric biomedical identifiers like `3T3`, `10E8`, `10EB`, `4EBP1`
        // where letters/digits are directly glued to the number without being a recognized unit or suffix.
        if unit.is_none() && scale_mult == 1.0 && range_high_raw.is_none() {
            if let Some(glued_ch) = text[span_end..].chars().next() {
                if glued_ch.is_alphanumeric() {
                    let mut skip_end = span_end;
                    for (off, c) in text[span_end..].char_indices() {
                        if !c.is_alphanumeric() {
                            break;
                        }
                        skip_end = span_end + off + c.len_utf8();
                    }
                    i = skip_end.max(i + 1);
                    continue;
                }
            }
        }

        // Check trailing comparator (`"50% or more"`, `"100 ms or less"`)
        if comparator.is_none() {
            comparator = parse_trailing_comparator(&text[span_end..]);
        }

        let (canonical_value, canonical_high, dimension) = match &unit {
            Some(u) => (
                u.to_canonical(base_val),
                range_high_raw.map(|h| u.to_canonical(h)),
                u.dimension,
            ),
            None => (base_val, range_high_raw, Dimension::Dimensionless),
        };

        let raw_text = text[span_start..span_end].trim().to_string();

        // Skip statistical metadata & categorical ordinal labels that are not measurements:
        // (a) p-values (`p = 0.016`, `p < 0.05`, `P <= 0.001`)
        // (b) confidence interval labels (`95% CI`, `99% confidence interval`)
        // (c) categorical disease/study labels (`Type 1 diabetes`, `Type 2`, `Phase 3`, `Stage 2`, `Figure 1`, `Table 2`)
        let prefix_words = crate::text::unicode_words(comparator_prefix);
        let prev_word = prefix_words.last().map(String::as_str);
        let is_p_value =
            unit.is_none() && (0.0..=1.0).contains(&base_val) && prev_word == Some("p");
        let is_categorical_ordinal = unit.is_none()
            && scale_mult == 1.0
            && range_high_raw.is_none()
            && matches!(
                prev_word,
                Some(
                    "type"
                        | "phase"
                        | "stage"
                        | "grade"
                        | "class"
                        | "group"
                        | "tier"
                        | "figure"
                        | "fig"
                        | "table"
                        | "trial"
                        | "experiment"
                        | "cohort"
                        | "chromosome"
                        | "exon"
                        | "intron"
                        | "subunit"
                        | "factor"
                )
            );
        let after_ci = next_token_slice(&text[span_end..])
            .map(|(t, _)| t.eq_ignore_ascii_case("ci") || t.eq_ignore_ascii_case("confidence"))
            .unwrap_or(false);
        let is_ci_label = dimension == Dimension::Percent && after_ci;
        if is_p_value || is_ci_label || is_categorical_ordinal {
            i = span_end.max(i + 1);
            continue;
        }

        let is_year = unit.is_none()
            && scale_mult == 1.0
            && range_high_raw.is_none()
            && !text[i..num_end].contains('.')
            && !text[i..num_end].contains(',')
            && (1800.0..=2100.0).contains(&base_val)
            && (base_val - base_val.round()).abs() < f64::EPSILON;

        quantities.push(NumericQuantity {
            raw: raw_text,
            raw_value: base_val,
            canonical_value,
            canonical_high,
            unit,
            dimension,
            comparator,
            is_year,
            context_lemmas: extract_context_window(text, span_start, span_end),
            byte_start: span_start,
            byte_end: span_end,
        });

        i = span_end.max(i + 1);
    }

    // Also capture written quantitative multipliers & fractions (`twice`/`double`, `half`, `majority`, `two-thirds`)
    extract_written_proportions(text, &mut quantities);

    quantities
}

fn extract_written_proportions(text: &str, out: &mut Vec<NumericQuantity>) {
    let lower = text.to_ascii_lowercase();
    let patterns: &[(&str, f64, Option<Comparator>, Dimension, &str)] = &[
        ("two-thirds", 66.6667, None, Dimension::Percent, "%"),
        ("two thirds", 66.6667, None, Dimension::Percent, "%"),
        ("one-third", 33.3333, None, Dimension::Percent, "%"),
        ("one third", 33.3333, None, Dimension::Percent, "%"),
        ("three-quarters", 75.0, None, Dimension::Percent, "%"),
        ("three quarters", 75.0, None, Dimension::Percent, "%"),
        ("one-quarter", 25.0, None, Dimension::Percent, "%"),
        ("a quarter of", 25.0, None, Dimension::Percent, "%"),
        ("half of", 50.0, None, Dimension::Percent, "%"),
        (
            "a majority of",
            50.0,
            Some(Comparator::Gt),
            Dimension::Percent,
            "%",
        ),
        (
            "the majority of",
            50.0,
            Some(Comparator::Gt),
            Dimension::Percent,
            "%",
        ),
        ("twice as", 2.0, None, Dimension::Ratio, "x"),
        ("doubled", 2.0, None, Dimension::Ratio, "x"),
        ("tripled", 3.0, None, Dimension::Ratio, "x"),
    ];

    for &(pat, val, cmp, dim, unit_sym) in patterns {
        if let Some(pos) = lower.find(pat) {
            let end = pos + pat.len();
            // Avoid overlapping an already-parsed digit quantity
            let overlaps = out
                .iter()
                .any(|q| !(end <= q.byte_start || pos >= q.byte_end));
            if !overlaps {
                out.push(NumericQuantity {
                    raw: text[pos..end].to_string(),
                    raw_value: val,
                    canonical_value: val,
                    canonical_high: None,
                    unit: parse_unit_token(unit_sym),
                    dimension: dim,
                    comparator: cmp,
                    is_year: false,
                    context_lemmas: extract_context_window(text, pos, end),
                    byte_start: pos,
                    byte_end: end,
                });
            }
        }
    }
}

fn context_overlap(a: &NumericQuantity, b: &NumericQuantity) -> usize {
    a.context_lemmas.intersection(&b.context_lemmas).count()
}

fn abs_tolerance_floor(dim: Dimension, _unit: Option<&UnitSpec>) -> f64 {
    match dim {
        Dimension::Temperature => 0.5,
        _ => 1e-9,
    }
}

/// Compare extracted quantities in `claim` against `evidence_sentence` (and optionally
/// fallback quantities in `full_evidence` to avoid false vetoes when a valid number
/// appears in an adjacent rationale sentence).
pub fn check_numeric_and_unit_invariants(
    claim: &str,
    evidence_sentence: &str,
    full_evidence: &str,
    rel_tol: f64,
    strict_binary_iec_bytes: bool,
    strict_ungrounded_numeric: bool,
) -> Vec<InvariantFinding> {
    check_numeric_and_unit_invariants_with_mode(
        claim,
        evidence_sentence,
        full_evidence,
        rel_tol,
        strict_binary_iec_bytes,
        strict_ungrounded_numeric,
        false,
    )
}

/// Same as `check_numeric_and_unit_invariants`, with optional `conflict_satisfiability_mode`
/// (used by cross-document conflict detection so jointly satisfiable bounds like `x > 50` and
/// `x > 60` do not trigger false conflicts).
pub fn check_numeric_and_unit_invariants_with_mode(
    claim: &str,
    evidence_sentence: &str,
    full_evidence: &str,
    rel_tol: f64,
    strict_binary_iec_bytes: bool,
    strict_ungrounded_numeric: bool,
    conflict_satisfiability_mode: bool,
) -> Vec<InvariantFinding> {
    let claim_qs = extract_quantities(claim);
    if claim_qs.is_empty() {
        return Vec::new();
    }

    let sent_qs = extract_quantities(evidence_sentence);
    let full_qs = if full_evidence == evidence_sentence {
        sent_qs.clone()
    } else {
        extract_quantities(full_evidence)
    };

    let mut findings = Vec::new();

    for cq in &claim_qs {
        // 1. Check if ANY quantity in the evidence matches this claim quantity cleanly
        // (same dimension, compatible bound/tolerance, and no strict binary/decimal byte mismatch).
        let exact_match_exists = full_qs.iter().any(|eq| {
            if cq.dimension != eq.dimension {
                return false;
            }
            if cq.is_year != eq.is_year {
                return false;
            }
            if strict_binary_iec_bytes {
                if let (Some(cu), Some(eu)) = (&cq.unit, &eq.unit) {
                    if is_binary_decimal_byte_mismatch(cu, eu)
                        && (cq.raw_value - eq.raw_value).abs() <= cq.raw_value.abs() * 0.005 + 1e-9
                    {
                        return false;
                    }
                }
            }
            let effective_tol = if cq.is_year {
                0.0
            } else {
                // Scientific significant-figure rounding tolerance (NIST/ISO): when a claim states
                // a rounded integer (e.g. "32%" or "20%") while evidence reports a decimal ("31.8%"),
                // allow half-ULP rounding up to 5% relative error, while keeping strict `rel_tol` (1%)
                // for exact decimal claims and catching all >=10% numeric hallucinations.
                let claim_is_rounded_int = (cq.raw_value - cq.raw_value.round()).abs() < 1e-9
                    && !cq.raw.contains('.')
                    && cq.raw_value.abs() >= 10.0;
                let ev_has_decimal = (eq.raw_value - eq.raw_value.round()).abs() > 1e-6;
                if claim_is_rounded_int && ev_has_decimal {
                    rel_tol.max((0.5 / cq.raw_value.abs()).min(0.05))
                } else {
                    rel_tol
                }
            };
            let floor = abs_tolerance_floor(cq.dimension, cq.unit.as_ref());
            let check_res = if conflict_satisfiability_mode {
                evaluate_numeric_consistency(
                    cq.canonical_value,
                    cq.canonical_high,
                    cq.comparator,
                    eq.canonical_value,
                    eq.canonical_high,
                    eq.comparator,
                    effective_tol,
                    floor,
                )
            } else {
                evaluate_numeric_bound(
                    cq.canonical_value,
                    cq.canonical_high,
                    cq.comparator,
                    eq.canonical_value,
                    eq.canonical_high,
                    eq.comparator,
                    effective_tol,
                    floor,
                )
            };
            check_res == BoundCheck::Compatible
        });

        if exact_match_exists {
            continue;
        }

        // Prioritize candidates from the best-aligned evidence sentence; fall back to full evidence.
        let pool = if !sent_qs.is_empty() {
            &sent_qs
        } else {
            &full_qs
        };

        if pool.is_empty() {
            if strict_ungrounded_numeric && !cq.is_year {
                findings.push(InvariantFinding {
                    kind: InvariantKind::UngroundedNumeric,
                    severity: VetoSeverity::HardVeto,
                    claim_fragment: cq.raw.clone(),
                    evidence_fragment: "<no numeric quantity in evidence>".to_string(),
                    detail: format!(
                        "Ungrounded numeric claim '{}': evidence contains no numeric values",
                        cq.raw
                    ),
                });
            }
            continue;
        }

        // 2. Check for explicit UNIT MISMATCH (currency mismatch, % vs pp, binary MiB vs MB,
        // or raw-number-copied-with-wrong-unit such as `160 s` vs `160 ms`, `25 °F` vs `25 °C`, `5 kg` vs `5 g`).
        let mut unit_mismatch_found = false;
        let mut best_unit_rival: Option<(&NumericQuantity, usize)> = None;

        for eq in pool {
            let ov = context_overlap(cq, eq);
            let same_raw = (cq.raw_value - eq.raw_value).abs()
                <= cq.raw_value.abs().max(eq.raw_value.abs()) * 0.02 + 1e-9;

            // (a) Distinct currency mismatch (`100 USD` vs `100 EUR`)
            let currency_clash = cq.dimension.is_currency()
                && eq.dimension.is_currency()
                && cq.dimension != eq.dimension;

            // (b) `%` vs `pp` mismatch
            let pct_pp_clash = matches!(
                (cq.dimension, eq.dimension),
                (Dimension::Percent, Dimension::PercentagePoints)
                    | (Dimension::PercentagePoints, Dimension::Percent)
            );

            // (c) Strict IEC binary vs SI decimal bytes mismatch (`234.69 MiB` vs `234.69 MB`)
            let iec_clash = strict_binary_iec_bytes
                && cq
                    .unit
                    .as_ref()
                    .zip(eq.unit.as_ref())
                    .is_some_and(|(cu, eu)| is_binary_decimal_byte_mismatch(cu, eu));

            // (d) Same raw numeral with different scale/unit (`160 ms` vs `160 s`, `5 mg` vs `5 g`, `25 °C` vs `25 °F`, `100 KB` vs `100 MB`)
            let same_raw_diff_unit = same_raw
                && cq.unit.is_some()
                && eq.unit.is_some()
                && ((cq.dimension != eq.dimension)
                    || (cq.dimension == eq.dimension
                        && (cq.canonical_value - eq.canonical_value).abs()
                            > cq.canonical_value.abs().max(eq.canonical_value.abs()) * rel_tol
                                + abs_tolerance_floor(cq.dimension, cq.unit.as_ref())));

            if (currency_clash || pct_pp_clash || iec_clash || same_raw_diff_unit)
                && (ov > 0 || pool.len() == 1 || same_raw)
                && best_unit_rival.map_or(true, |(_, best_ov)| ov > best_ov)
            {
                best_unit_rival = Some((eq, ov));
            }
        }

        if let Some((eq, _)) = best_unit_rival {
            findings.push(InvariantFinding {
                kind: InvariantKind::UnitMismatch,
                severity: VetoSeverity::HardVeto,
                claim_fragment: cq.raw.clone(),
                evidence_fragment: eq.raw.clone(),
                detail: format!(
                    "Unit/dimension mismatch: claim states '{}' ({}) vs evidence '{}' ({})",
                    cq.raw,
                    cq.dimension.label(),
                    eq.raw,
                    eq.dimension.label()
                ),
            });
            unit_mismatch_found = true;
        }
        if unit_mismatch_found {
            continue;
        }

        // 3. Check same-dimension numeric or inequality mismatch!
        let same_dim_candidates: Vec<&NumericQuantity> = pool
            .iter()
            .filter(|eq| eq.dimension == cq.dimension && eq.is_year == cq.is_year)
            .collect();

        if same_dim_candidates.is_empty() {
            // Check if claim has a unit while evidence has a dimensionless number with strong anchor overlap
            continue;
        }

        // Pick the closest-aligned evidence quantity in the same dimension (prioritizing context overlap, then value proximity)
        let best_eq = same_dim_candidates
            .iter()
            .copied()
            .max_by(|a, b| {
                let oa = context_overlap(cq, a);
                let ob = context_overlap(cq, b);
                oa.cmp(&ob).then_with(|| {
                    let da = (cq.canonical_value - a.canonical_value).abs();
                    let db = (cq.canonical_value - b.canonical_value).abs();
                    db.total_cmp(&da)
                })
            })
            .unwrap();

        let ov = context_overlap(cq, best_eq);
        // Entity/Predicate-Scoped Numeric Binding (H5a):
        // On long multi-sentence abstracts (`full_evidence.len() > 240`), require overlapping
        // measurement-noun / entity context anchors (`ov >= 1`) so incidental sample sizes,
        // other-drug doses (e.g. 500 mg vitamin C vs 400 mg vitamin E), or subgroup stats do
        // not falsely veto paraphrased claims. On concise single-claim spans (Track S & short
        // rationales), unambiguous same-dimension alignment also holds cleanly.
        let is_long_passage = full_evidence.len() > 240;
        let strong_alignment = if is_long_passage {
            let non_generic_ov = cq
                .context_lemmas
                .intersection(&best_eq.context_lemmas)
                .filter(|w| {
                    !matches!(
                        w.as_str(),
                        "patient"
                            | "cell"
                            | "studi"
                            | "group"
                            | "year"
                            | "level"
                            | "rate"
                            | "risk"
                            | "case"
                            | "result"
                            | "data"
                            | "human"
                            | "mice"
                            | "mous"
                            | "associ"
                            | "increas"
                            | "decreas"
                            | "show"
                            | "report"
                            | "observ"
                            | "found"
                            | "control"
                            | "treatment"
                    )
                })
                .count();
            (ov >= 2 && non_generic_ov >= 1)
                || (cq.is_year && same_dim_candidates.len() == 1 && sent_qs.len() <= 2 && ov >= 1)
        } else {
            ov >= 1
                || (cq.is_year && same_dim_candidates.len() == 1)
                || (cq.dimension != Dimension::Dimensionless
                    && same_dim_candidates.len() == 1
                    && sent_qs.len() <= 2)
                || (same_dim_candidates.len() == 1 && claim_qs.len() == 1 && sent_qs.len() == 1)
        };

        if !strong_alignment {
            continue;
        }

        let effective_tol = if cq.is_year {
            0.0
        } else {
            // Scientific significant-figure rounding tolerance (NIST/ISO): when a claim states
            // a rounded integer (e.g. "32%" or "20%") while evidence reports a decimal ("31.8%"),
            // allow half-ULP rounding up to 5% relative error, while keeping strict `rel_tol` (1%)
            // for exact decimal claims and catching all >=10% numeric hallucinations.
            let claim_is_rounded_int = (cq.raw_value - cq.raw_value.round()).abs() < 1e-9
                && !cq.raw.contains('.')
                && cq.raw_value.abs() >= 10.0;
            let ev_has_decimal = (best_eq.raw_value - best_eq.raw_value.round()).abs() > 1e-6;
            if claim_is_rounded_int && ev_has_decimal {
                rel_tol.max((0.5 / cq.raw_value.abs()).min(0.05))
            } else {
                rel_tol
            }
        };
        let floor = abs_tolerance_floor(cq.dimension, cq.unit.as_ref());
        let bound_result = if conflict_satisfiability_mode {
            evaluate_numeric_consistency(
                cq.canonical_value,
                cq.canonical_high,
                cq.comparator,
                best_eq.canonical_value,
                best_eq.canonical_high,
                best_eq.comparator,
                effective_tol,
                floor,
            )
        } else {
            evaluate_numeric_bound(
                cq.canonical_value,
                cq.canonical_high,
                cq.comparator,
                best_eq.canonical_value,
                best_eq.canonical_high,
                best_eq.comparator,
                effective_tol,
                floor,
            )
        };
        match bound_result {
            BoundCheck::Compatible => {}
            BoundCheck::InequalityViolation => {
                findings.push(InvariantFinding {
                    kind: InvariantKind::InequalityViolation,
                    severity: VetoSeverity::HardVeto,
                    claim_fragment: format!(
                        "{}{}",
                        cq.comparator
                            .map(|c| format!("{} ", c.symbol()))
                            .unwrap_or_default(),
                        cq.raw
                    ),
                    evidence_fragment: format!(
                        "{}{}",
                        best_eq
                            .comparator
                            .map(|c| format!("{} ", c.symbol()))
                            .unwrap_or_default(),
                        best_eq.raw
                    ),
                    detail: format!(
                        "Inequality violation: claim requires {:?} {:.4} but evidence states {:?} {:.4} ({})",
                        cq.comparator,
                        cq.canonical_value,
                        best_eq.comparator,
                        best_eq.canonical_value,
                        cq.dimension.label()
                    ),
                });
            }
            BoundCheck::ValueMismatch => {
                findings.push(InvariantFinding {
                    kind: InvariantKind::NumericMismatch,
                    severity: VetoSeverity::HardVeto,
                    claim_fragment: cq.raw.clone(),
                    evidence_fragment: best_eq.raw.clone(),
                    detail: format!(
                        "Numeric mismatch: claim asserts '{}' (canonical {:.4}) vs evidence '{}' (canonical {:.4}, rel_tol={:.2}%)",
                        cq.raw,
                        cq.canonical_value,
                        best_eq.raw,
                        best_eq.canonical_value,
                        effective_tol * 100.0
                    ),
                });
            }
        }
    }

    findings
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_equivalent_units_without_false_veto() {
        let f = check_numeric_and_unit_invariants(
            "Median latency is 0.16 s.",
            "Median latency is 160 ms.",
            "Median latency is 160 ms.",
            0.01,
            true,
            false,
        );
        assert!(
            f.is_empty(),
            "expected equivalent time units to pass, got {f:?}"
        );

        let f_temp = check_numeric_and_unit_invariants(
            "Incubation temperature was 77 °F.",
            "Incubation temperature was 25 °C.",
            "Incubation temperature was 25 °C.",
            0.01,
            true,
            false,
        );
        assert!(
            f_temp.is_empty(),
            "expected 77°F == 25°C to pass, got {f_temp:?}"
        );
    }

    #[test]
    fn vetoes_binary_decimal_bytes_currency_and_numeric_drift() {
        let f_iec = check_numeric_and_unit_invariants(
            "Index footprint is 234.69 MB.",
            "Index footprint is 234.69 MiB.",
            "Index footprint is 234.69 MiB.",
            0.01,
            true,
            false,
        );
        assert_eq!(f_iec.len(), 1);
        assert_eq!(f_iec[0].kind, InvariantKind::UnitMismatch);

        let f_cur = check_numeric_and_unit_invariants(
            "Annual revenue reached €120M.",
            "Annual revenue reached $120M.",
            "Annual revenue reached $120M.",
            0.01,
            true,
            false,
        );
        assert_eq!(f_cur.len(), 1);
        assert_eq!(f_cur[0].kind, InvariantKind::UnitMismatch);

        let f_num = check_numeric_and_unit_invariants(
            "p95 latency was 120 ms.",
            "p95 latency was 230 ms.",
            "p95 latency was 230 ms.",
            0.01,
            true,
            false,
        );
        assert_eq!(f_num.len(), 1);
        assert_eq!(f_num[0].kind, InvariantKind::NumericMismatch);
    }

    #[test]
    fn parses_scientific_notation_and_ranges() {
        let qs = extract_quantities("Binding affinity was 1.5e-4 mM with latency 10-20 ms.");
        assert_eq!(qs.len(), 2);
        assert!((qs[0].raw_value - 1.5e-4).abs() < 1e-12);
        assert_eq!(qs[0].dimension, Dimension::Concentration);
        assert_eq!(qs[1].dimension, Dimension::Time);
        assert!((qs[1].canonical_value - 0.010).abs() < 1e-9);
        assert!((qs[1].canonical_high.unwrap() - 0.020).abs() < 1e-9);
    }
}
