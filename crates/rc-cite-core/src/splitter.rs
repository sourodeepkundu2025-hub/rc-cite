use crate::text::{push_trimmed_span, split_sentences_with_spans, unicode_words};
use crate::types::{AtomicClaim, CitationBinding};

/// Extract inline citation markers (`[1]`, `[1, 2]`, `[doc_id]`, `[src-a]`) with
/// exact UTF-8 byte offsets relative to `base_offset` inside the original draft.
pub fn extract_inline_citations(
    segment: &str,
    base_offset: usize,
) -> (String, Vec<CitationBinding>) {
    let mut bindings = Vec::new();
    let mut clean = String::with_capacity(segment.len());
    let bytes = segment.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        if bytes[i] == b'[' {
            if let Some(rel_close) = segment[i + 1..].find(']') {
                let close = i + 1 + rel_close;
                let inner = &segment[i + 1..close];
                if is_citation_marker_inner(inner) {
                    let raw_marker = segment[i..=close].to_string();
                    let parts: Vec<&str> = inner
                        .split([',', ';'])
                        .map(str::trim)
                        .filter(|p| !p.is_empty())
                        .collect();
                    for part in parts {
                        bindings.push(CitationBinding {
                            raw_marker: raw_marker.clone(),
                            target_id: part.to_string(),
                            byte_start: base_offset + i,
                            byte_end: base_offset + close + 1,
                        });
                    }
                    i = close + 1;
                    continue;
                }
            }
        }
        let ch = segment[i..].chars().next().unwrap_or(' ');
        clean.push(ch);
        i += ch.len_utf8();
    }

    let collapsed = collapse_whitespace_and_punct(&clean);
    (collapsed, bindings)
}

fn is_citation_marker_inner(inner: &str) -> bool {
    let trimmed = inner.trim();
    if trimmed.is_empty() || trimmed.len() > 64 {
        return false;
    }
    // Reject obvious mathematical intervals like `[0, 1]` with decimal points/spaces
    // only when starting with `0.` or containing `<`/`>`/`=`.
    if trimmed.contains('<') || trimmed.contains('>') || trimmed.contains('=') {
        return false;
    }
    // Every comma/semicolon-separated entry should look like a numeric index or doc identifier.
    trimmed.split([',', ';']).all(|part| {
        let p = part.trim();
        !p.is_empty()
            && !p.contains(' ')
            && p.chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | ':' | '#' | '.'))
            && p.chars().any(|c| c.is_ascii_alphanumeric())
    })
}

fn collapse_whitespace_and_punct(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut prev_space = true;
    for ch in input.chars() {
        if ch.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            if matches!(ch, '.' | ',' | ';' | ':' | '!' | '?') && out.ends_with(' ') {
                out.pop();
            }
            out.push(ch);
            prev_space = false;
        }
    }
    out.trim().to_string()
}

/// Split a sentence into atomic clauses when compound boundaries (`; `, `, whereas `,
/// `, while `, `, although `, `, but `, `, however, `, or ` and ` with independent predicate)
/// separate distinct verifiable claims. Preserves exact UTF-8 byte spans in `draft`.
fn split_sentence_into_clauses(
    draft: &str,
    sent_start: usize,
    sent_end: usize,
) -> Vec<(usize, usize, &str)> {
    let sentence = &draft[sent_start..sent_end];
    // Keep short sentences atomic
    if unicode_words(sentence).len() < 7 {
        return vec![(sent_start, sent_end, sentence)];
    }

    // Delimiters ordered from strongest to softest clause splitters.
    let explicit_delims: &[&str] = &[
        "; ",
        ", whereas ",
        ", while ",
        ", although ",
        ", however, ",
        ", but ",
    ];

    let mut cut_points: Vec<(usize, usize)> = Vec::new();
    let lower = sentence.to_ascii_lowercase();

    for delim in explicit_delims {
        let mut search_from = 0usize;
        while let Some(rel) = lower[search_from..].find(delim) {
            let pos = search_from + rel;
            let delim_end = pos + delim.len();
            if !inside_brackets(sentence, pos) {
                let left = &sentence[..pos];
                let right = &sentence[delim_end..];
                if has_minimum_clause_mass(left) && has_minimum_clause_mass(right) {
                    cut_points.push((pos, delim_end));
                }
            }
            search_from = delim_end;
        }
    }

    // Also split on ` and ` ONLY when the left side ends with an inline citation marker `]`
    // (classic multi-claim Sonar pattern: `"X does A [1] and Y does B [2]."`).
    let mut search_from = 0usize;
    while let Some(rel) = lower[search_from..].find(" and ") {
        let pos = search_from + rel;
        let delim_end = pos + 5;
        if !inside_brackets(sentence, pos) {
            let left = sentence[..pos].trim_end();
            let right = sentence[delim_end..].trim_start();
            let left_has_citation = left.ends_with(']');
            let right_is_clause = has_minimum_clause_mass(right) && has_predicate_hint(right);
            if left_has_citation && has_minimum_clause_mass(left) && right_is_clause {
                cut_points.push((pos, delim_end));
            }
        }
        search_from = delim_end;
    }

    if cut_points.is_empty() {
        return vec![(sent_start, sent_end, sentence)];
    }

    cut_points.sort_by_key(|&(s, _)| s);
    // Deduplicate overlapping cut points
    let mut filtered: Vec<(usize, usize)> = Vec::new();
    for (s, e) in cut_points {
        if filtered.last().map_or(true, |&(_, prev_e)| s >= prev_e) {
            filtered.push((s, e));
        }
    }

    let mut out = Vec::new();
    let mut cursor = sent_start;
    for (rel_s, rel_e) in filtered {
        let abs_s = sent_start + rel_s;
        let abs_e = sent_start + rel_e;
        push_trimmed_span(draft, cursor, abs_s, &mut out);
        cursor = abs_e;
    }
    push_trimmed_span(draft, cursor, sent_end, &mut out);

    if out.is_empty() {
        vec![(sent_start, sent_end, sentence)]
    } else {
        out
    }
}

fn inside_brackets(text: &str, byte_idx: usize) -> bool {
    let mut depth = 0i32;
    for (idx, b) in text.bytes().enumerate() {
        if idx >= byte_idx {
            break;
        }
        match b {
            b'[' | b'(' => depth += 1,
            b']' | b')' => depth = (depth - 1).max(0),
            _ => {}
        }
    }
    depth > 0
}

fn has_minimum_clause_mass(text: &str) -> bool {
    unicode_words(text).len() >= 3
}

fn has_predicate_hint(text: &str) -> bool {
    let words = unicode_words(text);
    words.iter().any(|w| {
        matches!(
            w.as_str(),
            "is" | "are"
                | "was"
                | "were"
                | "has"
                | "have"
                | "had"
                | "can"
                | "cannot"
                | "does"
                | "did"
                | "will"
                | "increases"
                | "increased"
                | "decreases"
                | "decreased"
                | "reduces"
                | "reduced"
                | "inhibits"
                | "inhibited"
                | "promotes"
                | "promoted"
                | "causes"
                | "caused"
                | "achieves"
                | "achieved"
                | "reaches"
                | "reached"
                | "exceeds"
                | "contains"
                | "requires"
                | "shows"
                | "showed"
                | "uses"
                | "used"
                | "cuts"
                | "improves"
                | "prevents"
                | "blocks"
                | "activates"
                | "suppresses"
        ) || w.ends_with("ed")
            || w.ends_with("es")
    })
}

/// Deterministic atomic claim decomposer (`FActScore`-style) preserving exact
/// UTF-8 byte spans into `draft` and propagating sentence-level inline citations
/// (`[1]`, `[doc_id]`) cleanly to decomposed sibling clauses.
pub fn split_atomic_claims(draft: &str) -> Vec<AtomicClaim> {
    let sentences = split_sentences_with_spans(draft);
    let mut claims = Vec::new();
    let mut counter = 0usize;

    for (s_start, s_end, _) in sentences {
        let clauses = split_sentence_into_clauses(draft, s_start, s_end);
        let mut clause_records: Vec<(usize, usize, String, String, Vec<CitationBinding>)> =
            Vec::with_capacity(clauses.len());

        for (c_start, c_end, raw_slice) in clauses {
            let (clean_text, citations) = extract_inline_citations(raw_slice, c_start);
            if clean_text.is_empty() {
                continue;
            }
            clause_records.push((c_start, c_end, raw_slice.to_string(), clean_text, citations));
        }

        // Propagate trailing sentence citations to earlier uncited clauses of the same sentence:
        // e.g., "Latency is 160 ms; memory is 1.2 GiB [1]." -> both clauses inherit `[1]`.
        let fallback_citations: Vec<CitationBinding> = clause_records
            .last()
            .map(|r| r.4.clone())
            .unwrap_or_default();

        for (c_start, c_end, text, clean_text, mut citations) in clause_records {
            if citations.is_empty() && !fallback_citations.is_empty() {
                citations = fallback_citations.clone();
            }
            counter += 1;
            claims.push(AtomicClaim {
                claim_id: format!("c{counter}"),
                text,
                clean_text,
                byte_start: c_start,
                byte_end: c_end,
                citations,
            });
        }
    }

    claims
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_compound_cited_response_with_exact_utf8_spans() {
        let draft = "Drug X decreased mortality by 12% [doc_1], whereas Drug Y increased risk by 5% [doc_2]. Latency stayed at 160 ms [1][3].";
        let claims = split_atomic_claims(draft);
        assert_eq!(claims.len(), 3);
        for c in &claims {
            assert_eq!(&draft[c.byte_start..c.byte_end], c.text);
        }
        assert_eq!(claims[0].citations[0].target_id, "doc_1");
        assert_eq!(claims[1].citations[0].target_id, "doc_2");
        assert_eq!(claims[2].citations.len(), 2);
        assert_eq!(claims[2].citations[0].target_id, "1");
        assert_eq!(claims[2].citations[1].target_id, "3");
    }

    #[test]
    fn propagates_trailing_sentence_citation_across_semicolon() {
        let draft = "Latency is 160 ms; throughput exceeds 4,000 QPS [photon].";
        let claims = split_atomic_claims(draft);
        assert_eq!(claims.len(), 2);
        assert_eq!(claims[0].citations[0].target_id, "photon");
        assert_eq!(claims[1].citations[0].target_id, "photon");
    }

    #[test]
    fn handles_unicode_multibyte_spans_safely() {
        let draft = "Temperature reached 25 °C [1]; storage was 234.69 MiB [2].";
        let claims = split_atomic_claims(draft);
        assert_eq!(claims.len(), 2);
        assert_eq!(
            &draft[claims[0].byte_start..claims[0].byte_end],
            claims[0].text
        );
        assert_eq!(
            &draft[claims[1].byte_start..claims[1].byte_end],
            claims[1].text
        );
    }
}
