use rc_cite_core::{
    detect_evidence_conflicts, evaluate_draft, verify_single_claim, EvidenceSpan, GateConfig,
    Verdict,
};

#[test]
fn detects_dual_source_numeric_conflict_and_abstains() {
    let claim = "Photon p95 search latency is 160 ms under production traffic.";
    let evidence = vec![
        EvidenceSpan::new(
            "report_a",
            "Benchmark A",
            "Benchmark A reports Photon p95 search latency is 160 ms under production traffic.",
        ),
        EvidenceSpan::new(
            "report_b",
            "Benchmark B",
            "Benchmark B reports Photon p95 search latency is 340 ms under production traffic.",
        ),
    ];

    let res = verify_single_claim(claim, &evidence, GateConfig::default());
    assert!(
        !res.accepted_under_threshold,
        "conflict must force abstention"
    );
    assert!(res.scores.effective_score.is_none());
    match res.verdict {
        Verdict::Conflict {
            span_a,
            span_b,
            conflict_reason,
        } => {
            assert_eq!(span_a, "report_a#0");
            assert_eq!(span_b, "report_b#0");
            assert!(conflict_reason.to_ascii_lowercase().contains("numeric"));
        }
        other => panic!("expected Verdict::Conflict, got {other:?}"),
    }
}

#[test]
fn detects_dual_source_directional_and_currency_conflicts() {
    let evidence_dir = vec![
        EvidenceSpan::new(
            "study_1",
            "Trial 1",
            "Trial 1 found Metformin decreased vascular inflammation by 22% in adults.",
        ),
        EvidenceSpan::new(
            "study_2",
            "Trial 2",
            "Trial 2 found Metformin increased vascular inflammation by 22% in adults.",
        ),
    ];
    let conflicts_dir = detect_evidence_conflicts(&evidence_dir, None, &GateConfig::default());
    assert_eq!(conflicts_dir.len(), 1);
    assert_eq!(conflicts_dir[0].doc_a, "study_1");
    assert_eq!(conflicts_dir[0].doc_b, "study_2");

    let draft = "Cloud revenue reached USD 120 million in Q4 [filing_a][filing_b].";
    let evidence_cur = vec![
        EvidenceSpan::new(
            "filing_a",
            "Filing A",
            "Press release states cloud revenue reached USD 120 million in Q4.",
        ),
        EvidenceSpan::new(
            "filing_b",
            "Filing B",
            "Audited report states cloud revenue reached EUR 120 million in Q4.",
        ),
    ];
    let receipt = evaluate_draft(draft, &evidence_cur, GateConfig::default()).unwrap();
    assert_eq!(receipt.summary.conflict, 1);
    assert_eq!(receipt.summary.supported, 0);
    assert!(receipt.claims[0].verdict.is_conflict());
}

#[test]
fn compatible_multi_source_evidence_produces_zero_false_conflicts() {
    let claim = "Photon achieves 160 ms median search latency in Rust.";
    let evidence = vec![
        EvidenceSpan::new(
            "src_1",
            "Engineering Blog",
            "Perplexity Photon achieves 160 ms median search latency in Rust.",
        ),
        EvidenceSpan::new(
            "src_2",
            "Independent Audit",
            "Independent evaluation confirmed Photon achieves 0.16 s median search latency in Rust.",
        ),
    ];

    let res = verify_single_claim(claim, &evidence, GateConfig::default());
    assert!(
        res.verdict.is_supported(),
        "equivalent 160 ms and 0.16 s across two sources must NOT conflict: {res:?}"
    );
}
