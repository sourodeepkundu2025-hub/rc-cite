use sha2::{Digest, Sha256};

/// Exact Rust equivalent of `evidence-gate-lab/src/gate.mjs`:
/// `text.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? []`
pub fn unicode_words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                current.push(lc);
            }
        } else if !current.is_empty() {
            out.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

/// Exact Rust equivalent of `evidence-gate-lab/src/gate.mjs` `normalize(text)`.
pub fn normalize_tokens(text: &str) -> String {
    unicode_words(text).join(" ")
}

/// Compact English stopword set that explicitly preserves negation cues
/// (`not`, `no`, `never`, `without`, `neither`, `nor`, `none`) and comparators
/// (`more`, `less`, `under`, `over`, `above`, `below`, `at`, `least`, `most`).
pub fn is_stopword(word: &str) -> bool {
    matches!(
        word,
        "a" | "an"
            | "the"
            | "and"
            | "or"
            | "of"
            | "to"
            | "in"
            | "on"
            | "for"
            | "with"
            | "by"
            | "from"
            | "as"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "been"
            | "being"
            | "have"
            | "has"
            | "had"
            | "do"
            | "does"
            | "did"
            | "will"
            | "would"
            | "could"
            | "should"
            | "may"
            | "might"
            | "shall"
            | "can"
            | "this"
            | "that"
            | "these"
            | "those"
            | "it"
            | "its"
            | "they"
            | "them"
            | "their"
            | "we"
            | "our"
            | "us"
            | "you"
            | "your"
            | "he"
            | "she"
            | "his"
            | "her"
            | "which"
            | "who"
            | "whom"
            | "whose"
            | "what"
            | "when"
            | "where"
            | "while"
            | "whereas"
            | "if"
            | "then"
            | "than"
            | "so"
            | "such"
            | "into"
            | "onto"
            | "upon"
            | "about"
            | "through"
            | "during"
            | "between"
            | "among"
            | "also"
            | "both"
            | "each"
            | "some"
            | "any"
            | "many"
            | "much"
            | "very"
            | "just"
            | "only"
            | "own"
            | "same"
            | "other"
            | "another"
            | "there"
            | "here"
            | "but"
            | "however"
            | "although"
            | "though"
            | "because"
            | "since"
            | "whether"
            | "via"
            | "per"
            | "et"
            | "al"
    )
}

/// Deterministic lightweight suffix stemmer tailored to scientific/technical English.
pub fn stem_lite(word: &str) -> String {
    let w = word.to_ascii_lowercase();
    let len = w.len();
    if len <= 3 || w.chars().any(|c| c.is_ascii_digit()) {
        return w;
    }
    let suffixes: &[(&str, &str)] = &[
        ("izations", "iz"),
        ("isation", "is"),
        ("ization", "iz"),
        ("ational", "at"),
        ("fulness", "ful"),
        ("iveness", "iv"),
        ("ements", ""),
        ("ations", "at"),
        ("itions", "it"),
        ("ating", "at"),
        ("ation", "at"),
        ("ition", "it"),
        ("ement", ""),
        ("ments", ""),
        ("ingly", ""),
        ("edly", ""),
        ("ness", ""),
        ("ment", ""),
        ("ities", "it"),
        ("ally", "al"),
        ("ings", ""),
        ("ated", "at"),
        ("ised", "is"),
        ("ized", "iz"),
        ("ing", ""),
        ("ied", "y"),
        ("ies", "y"),
        ("ion", ""),
        ("ity", ""),
        ("ive", ""),
        ("ous", ""),
        ("ful", ""),
        ("ble", ""),
        ("ed", ""),
        ("es", ""),
        ("ly", ""),
        ("er", ""),
        ("s", ""),
    ];
    for &(suf, rep) in suffixes {
        if let Some(stem) = w.strip_suffix(suf) {
            if stem.len() >= 3 {
                // Avoid stripping double-s words like "mass", "less", "loss", "process", "status"
                if suf == "s" && (stem.ends_with('s') || stem.ends_with('u') || stem.ends_with('i'))
                {
                    continue;
                }
                let mut out = String::with_capacity(stem.len() + rep.len());
                out.push_str(stem);
                out.push_str(rep);
                // Collapse trailing doubled consonant after -ing/-ed (e.g. "stopped" -> "stop")
                let bytes = out.as_bytes();
                if bytes.len() >= 4
                    && bytes[bytes.len() - 1] == bytes[bytes.len() - 2]
                    && !matches!(bytes[bytes.len() - 1], b'l' | b's' | b'z' | b'e')
                {
                    out.pop();
                }
                return out;
            }
        }
    }
    w
}

/// Extract content-bearing stemmed tokens (excluding generic stopwords).
pub fn content_lemmas(text: &str) -> Vec<String> {
    unicode_words(text)
        .into_iter()
        .filter(|w| !is_stopword(w) && (w.len() >= 2 || w.chars().all(|c| c.is_ascii_digit())))
        .map(|w| stem_lite(&w))
        .collect()
}

/// Extract raw content words (lowercased, unstemmed) excluding stopwords.
pub fn content_words(text: &str) -> Vec<String> {
    unicode_words(text)
        .into_iter()
        .filter(|w| !is_stopword(w) && (w.len() >= 2 || w.chars().all(|c| c.is_ascii_digit())))
        .collect()
}

/// Extract salient entity/identifier tokens (uppercase acronyms, camelCase, hyphenated
/// codes like `CD4+`, `IL-6`, `BRCA1`, `CVE-2024-3094`, capitalized proper nouns mid-sentence).
pub fn extract_salient_tokens(text: &str) -> Vec<String> {
    let mut salient = Vec::new();
    let mut is_first = true;
    for raw in text.split_whitespace() {
        let trimmed = raw.trim_matches(|c: char| {
            matches!(
                c,
                '.' | ',' | ';' | ':' | '!' | '?' | '(' | ')' | '[' | ']' | '"' | '\''
            )
        });
        if trimmed.is_empty() {
            continue;
        }
        let has_upper = trimmed.chars().any(|c| c.is_uppercase());
        let has_digit = trimmed.chars().any(|c| c.is_ascii_digit());
        let upper_count = trimmed.chars().filter(|c| c.is_uppercase()).count();
        let lower = trimmed.to_ascii_lowercase();
        let is_acronym_or_code = upper_count >= 2 || (has_upper && has_digit);
        let is_mid_proper = !is_first && trimmed.chars().next().is_some_and(|c| c.is_uppercase());
        let is_rare_technical = trimmed.len() >= 8 && !is_stopword(&lower);
        if (is_acronym_or_code || is_mid_proper || is_rare_technical) && !is_stopword(&lower) {
            for w in unicode_words(trimmed) {
                if !is_stopword(&w) && w.len() >= 2 {
                    salient.push(stem_lite(&w));
                }
            }
        }
        is_first = false;
    }
    salient.sort();
    salient.dedup();
    salient
}

fn is_abbreviation_ending(prefix: &str) -> bool {
    let trimmed = prefix.trim_end();
    let last_token = trimmed
        .rsplit(|c: char| c.is_whitespace() || c == '(' || c == '[')
        .next()
        .unwrap_or("");
    let lower = last_token.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "dr."
            | "mr."
            | "mrs."
            | "ms."
            | "prof."
            | "fig."
            | "figs."
            | "eq."
            | "eqs."
            | "ref."
            | "al."
            | "e.g."
            | "i.e."
            | "vs."
            | "no."
            | "nos."
            | "inc."
            | "ltd."
            | "corp."
            | "st."
            | "mt."
            | "u.s."
            | "u.k."
            | "approx."
            | "vol."
            | "p."
            | "pp."
            | "ca."
            | "jan."
            | "feb."
            | "mar."
            | "apr."
            | "jun."
            | "jul."
            | "aug."
            | "sep."
            | "sept."
            | "oct."
            | "nov."
            | "dec."
    )
}

/// Split text into sentences returning exact `(byte_start, byte_end, slice)` spans.
pub fn split_sentences_with_spans(text: &str) -> Vec<(usize, usize, &str)> {
    let mut sentences = Vec::new();
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut start = 0usize;
    let mut bracket_depth: usize = 0;

    let mut i = 0usize;
    while i < len {
        let b = bytes[i];
        match b {
            b'[' | b'(' => bracket_depth = bracket_depth.saturating_add(1),
            b']' | b')' => bracket_depth = bracket_depth.saturating_sub(1),
            b'\n' if bracket_depth == 0 => {
                push_trimmed_span(text, start, i, &mut sentences);
                start = i + 1;
            }
            b'.' | b'!' | b'?' if bracket_depth == 0 => {
                // Skip decimals like `3.14` or `.05`
                if b == b'.' {
                    let prev_digit = i > 0 && bytes[i - 1].is_ascii_digit();
                    let next_digit = i + 1 < len && bytes[i + 1].is_ascii_digit();
                    if (prev_digit && next_digit) || next_digit {
                        i += 1;
                        continue;
                    }
                    // Check abbreviations
                    if is_abbreviation_ending(&text[start..=i]) {
                        i += 1;
                        continue;
                    }
                }
                // Consume consecutive punctuation or closing quotes
                let mut end = i + 1;
                while end < len && matches!(bytes[end], b'.' | b'!' | b'?' | b'"' | b'\'' | b')') {
                    end += 1;
                }
                // Attach trailing inline citations directly following sentence punctuation:
                // e.g., `...by 12%. [1][2]`
                let mut probe = end;
                while probe < len && bytes[probe] == b' ' {
                    probe += 1;
                }
                while probe < len && bytes[probe] == b'[' {
                    if let Some(rel_close) = text[probe..].find(']') {
                        let inner = &text[probe + 1..probe + rel_close];
                        if !inner.is_empty() && inner.len() <= 48 && !inner.contains('\n') {
                            end = probe + rel_close + 1;
                            probe = end;
                            while probe < len && bytes[probe] == b' ' {
                                probe += 1;
                            }
                            continue;
                        }
                    }
                    break;
                }
                // Split only if at end of string or followed by whitespace/newline
                if end >= len || bytes[end].is_ascii_whitespace() {
                    push_trimmed_span(text, start, end, &mut sentences);
                    start = end;
                    i = end;
                    continue;
                }
            }
            _ => {}
        }
        i += 1;
    }

    if start < len {
        push_trimmed_span(text, start, len, &mut sentences);
    }

    sentences
}

pub fn push_trimmed_span<'a>(
    text: &'a str,
    mut start: usize,
    mut end: usize,
    out: &mut Vec<(usize, usize, &'a str)>,
) {
    while start < end {
        let ch = text[start..end].chars().next().unwrap_or(' ');
        if ch.is_whitespace() {
            start += ch.len_utf8();
        } else {
            break;
        }
    }
    while end > start {
        let ch = text[start..end].chars().next_back().unwrap_or(' ');
        if ch.is_whitespace() {
            end -= ch.len_utf8();
        } else {
            break;
        }
    }
    if start < end {
        out.push((start, end, &text[start..end]));
    }
}

/// Lowercase hexadecimal SHA-256 digest.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

/// Deterministic 6-decimal rounding normalizing `-0.0` to `0.0` for canonical hashing.
pub fn round6(x: f64) -> f64 {
    if !x.is_finite() {
        return 0.0;
    }
    let r = (x * 1_000_000.0).round() / 1_000_000.0;
    if r == 0.0 {
        0.0
    } else {
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unicode_words_matches_js_gate_behavior() {
        assert_eq!(
            unicode_words("Latency p95 is 160ms, not 230ms!"),
            vec!["latency", "p95", "is", "160ms", "not", "230ms"]
        );
    }

    #[test]
    fn sentence_splitter_preserves_decimals_and_abbreviations() {
        let text = "Dr. Smith observed a 3.14% gain [1]. Latency dropped to 0.16 s [2].";
        let spans = split_sentences_with_spans(text);
        assert_eq!(spans.len(), 2);
        assert_eq!(&text[spans[0].0..spans[0].1], spans[0].2);
        assert_eq!(&text[spans[1].0..spans[1].1], spans[1].2);
        assert_eq!(spans[0].2, "Dr. Smith observed a 3.14% gain [1].");
    }
}
