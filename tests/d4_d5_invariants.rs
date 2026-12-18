use rc_cite_core::verifier::{dense_cosine, embed_dense_256};
use rc_cite_core::{
    evaluate_draft, verify_single_claim, EvidenceSpan, GateConfig, InvariantKind, Verdict,
};

#[test]
fn hard_veto_overrides_high_cosine_direction_flip() {
    let claim = "In a randomized double-blind clinical trial across fourteen hospitals, Drug X increased cardiovascular mortality by 12% in adult patients.";
    let evidence = EvidenceSpan::new(
        "trial_1",
        "Drug X Outcomes",
        "In a randomized double-blind clinical trial across fourteen hospitals, Drug X decreased cardiovascular mortality by 12% in adult patients.",
    );

    // Explicitly verify that dense cosine similarity is > 0.90 yet D4/D5 hard veto STILL blocks!
    let cos = dense_cosine(&embed_dense_256(claim), &embed_dense_256(&evidence.text));
    assert!(
        cos > 0.90,
        "expected >0.90 cosine overlap on direction flip, got {cos:.4}"
    );

    let res = verify_single_claim(claim, &[evidence], GateConfig::default());
    assert!(res.d4_d5_vetoed, "D4/D5 veto must fire on direction flip");
    assert!(!res.accepted_under_threshold);
    assert!(res.scores.effective_score.is_none());
    assert!(matches!(res.verdict, Verdict::Contradicted { .. }));
    assert!(res
        .invariant_findings
        .iter()
        .any(|f| f.kind == InvariantKind::DirectionFlip));
}

#[test]
fn hard_veto_overrides_high_cosine_numeric_drift() {
    let claim = "Under sustained production web traffic on NVMe clusters, Perplexity Photon achieves 85 ms median search latency in Rust.";
    let evidence = EvidenceSpan::new(
        "photon_1",
        "Photon Latency",
        "Under sustained production web traffic on NVMe clusters, Perplexity Photon achieves 160 ms median search latency in Rust.",
    );

    let cos = dense_cosine(&embed_dense_256(claim), &embed_dense_256(&evidence.text));
    assert!(
        cos > 0.90,
        "expected >0.90 cosine overlap on numeric drift, got {cos:.4}"
    );

    let res = verify_single_claim(claim, &[evidence], GateConfig::default());
    assert!(res.d4_d5_vetoed);
    assert!(matches!(res.verdict, Verdict::Contradicted { .. }));
    assert!(res
        .invariant_findings
        .iter()
        .any(|f| f.kind == InvariantKind::NumericMismatch));
}

#[test]
fn unit_normalization_allows_valid_conversions_and_vetoes_swaps() {
    // 1. Valid time conversion: 160 ms == 0.16 s
    let ev_time = EvidenceSpan::new(
        "t1",
        "Latency",
        "Search engine latency is 160 ms at median load.",
    );
    let ok_time = verify_single_claim(
        "Search engine latency is 0.16 s at median load.",
        std::slice::from_ref(&ev_time),
        GateConfig::default(),
    );
    assert!(
        !ok_time.d4_d5_vetoed,
        "0.16 s == 160 ms must pass: {ok_time:?}"
    );
    assert!(ok_time.verdict.is_supported());

    // 2. Invalid time scale copy: 160 s != 160 ms
    let bad_time = verify_single_claim(
        "Search engine latency is 160 s at median load.",
        &[ev_time],
        GateConfig::default(),
    );
    assert!(bad_time.d4_d5_vetoed);
    assert!(bad_time
        .invariant_findings
        .iter()
        .any(|f| f.kind == InvariantKind::UnitMismatch));

    // 3. Valid binary IEC conversion: 2048 KiB == 2 MiB
    let ev_mem = EvidenceSpan::new(
        "m1",
        "RAM",
        "Quantized HNSW graph consumes 2048 KiB in memory.",
    );
    let ok_mem = verify_single_claim(
        "Quantized HNSW graph consumes 2 MiB in memory.",
        &[ev_mem],
        GateConfig::default(),
    );
    assert!(!ok_mem.d4_d5_vetoed);
    assert!(ok_mem.verdict.is_supported());

    // 4. Strict IEC vs SI bytes mismatch: 234.69 MiB vs 234.69 MB
    let ev_iec = EvidenceSpan::new(
        "m2",
        "Index Size",
        "Compressed posting index occupies 234.69 MiB on disk.",
    );
    let bad_iec = verify_single_claim(
        "Compressed posting index occupies 234.69 MB on disk.",
        &[ev_iec],
        GateConfig::default(),
    );
    assert!(bad_iec.d4_d5_vetoed);
    assert!(bad_iec
        .invariant_findings
        .iter()
        .any(|f| f.kind == InvariantKind::UnitMismatch));

    // 5. Currency mismatch: USD vs EUR / INR / GBP
    let ev_cur = EvidenceSpan::new(
        "c1",
        "Revenue",
        "Cloud division reported USD 120 million in annual revenue.",
    );
    for bad_c in ["EUR", "GBP", "INR"] {
        let claim = format!("Cloud division reported {bad_c} 120 million in annual revenue.");
        let res = verify_single_claim(&claim, std::slice::from_ref(&ev_cur), GateConfig::default());
        assert!(res.d4_d5_vetoed, "{bad_c} vs USD must veto");
        assert!(res
            .invariant_findings
            .iter()
            .any(|f| f.kind == InvariantKind::UnitMismatch));
    }

    // 6. Percent vs percentage points mismatch
    let ev_pp = EvidenceSpan::new(
        "p1",
        "Prevention",
        "D4/D5 invariant veto raised prevention rate by 42 pp over baseline.",
    );
    let bad_pp = verify_single_claim(
        "D4/D5 invariant veto raised prevention rate by 42% over baseline.",
        &[ev_pp],
        GateConfig::default(),
    );
    assert!(bad_pp.d4_d5_vetoed);
    assert!(bad_pp
        .invariant_findings
        .iter()
        .any(|f| f.kind == InvariantKind::UnitMismatch));

    // 7. Temperature equivalence: 25 °C == 77 °F vs invalid 25 °F
    let ev_temp = EvidenceSpan::new(
        "temp1",
        "Assay",
        "Reagent samples were incubated at 25 °C for 2 hours.",
    );
    let ok_temp = verify_single_claim(
        "Reagent samples were incubated at 77 °F for 120 min.",
        std::slice::from_ref(&ev_temp),
        GateConfig::default(),
    );
    assert!(
        !ok_temp.d4_d5_vetoed,
        "77 °F == 25 °C and 120 min == 2 hr must pass: {ok_temp:?}"
    );

    let bad_temp = verify_single_claim(
        "Reagent samples were incubated at 25 °F for 2 hours.",
        &[ev_temp],
        GateConfig::default(),
    );
    assert!(bad_temp.d4_d5_vetoed);
}

#[test]
fn inequality_entailment_and_violation_checks() {
    let ev = EvidenceSpan::new(
        "iq1",
        "SLA",
        "Measured coverage reached 62% under the calibrated risk threshold.",
    );

    // Entailed inequality: 62% > 50% -> Supported
    let ok = verify_single_claim(
        "Measured coverage exceeded 50% under the calibrated risk threshold.",
        std::slice::from_ref(&ev),
        GateConfig::default(),
    );
    assert!(!ok.d4_d5_vetoed, "62% entails >50%: {ok:?}");
    assert!(ok.verdict.is_supported());

    // Violated inequality: 62% is NOT under 50% -> Contradicted
    let bad = verify_single_claim(
        "Measured coverage remained under 50% under the calibrated risk threshold.",
        &[ev],
        GateConfig::default(),
    );
    assert!(bad.d4_d5_vetoed);
    assert!(bad
        .invariant_findings
        .iter()
        .any(|f| f.kind == InvariantKind::InequalityViolation));
}

#[test]
fn negation_scope_antonyms_and_prevalence_ratios() {
    // Direct negation flip
    let ev_neg = EvidenceSpan::new(
        "n1",
        "Clinical Finding",
        "Daily aspirin does not prevent primary stroke in healthy elderly adults.",
    );
    let bad_neg = verify_single_claim(
        "Daily aspirin prevents primary stroke in healthy elderly adults.",
        &[ev_neg],
        GateConfig::default(),
    );
    assert!(bad_neg.d4_d5_vetoed);
    assert!(matches!(bad_neg.verdict, Verdict::Contradicted { .. }));

    // Scientific antonym flip
    let ev_ant = EvidenceSpan::new(
        "n2",
        "Genetics",
        "Protein X is dispensable for embryonic stem cell self-renewal.",
    );
    let bad_ant = verify_single_claim(
        "Protein X is essential for embryonic stem cell self-renewal.",
        &[ev_ant],
        GateConfig::default(),
    );
    assert!(bad_ant.d4_d5_vetoed);
    assert!(bad_ant
        .invariant_findings
        .iter()
        .any(|f| f.kind == InvariantKind::NegationFlip));

    // Real SciFact prevalence ratio contradiction: 1 in 5 million vs 1/2000
    let ev_ratio = EvidenceSpan::new(
        "sf_13734012",
        "PrP Positivity",
        "Prevalence of abnormal PrP positivity in UK appendix samples was 1 in 2,000.",
    );
    let ok_ratio = verify_single_claim(
        "1/2000 in UK have abnormal PrP positivity.",
        std::slice::from_ref(&ev_ratio),
        GateConfig::default(),
    );
    assert!(
        !ok_ratio.d4_d5_vetoed,
        "1/2000 == 1 in 2,000 must pass: {ok_ratio:?}"
    );

    let bad_ratio = verify_single_claim(
        "1 in 5 million in UK have abnormal PrP positivity.",
        &[ev_ratio],
        GateConfig::default(),
    );
    assert!(
        bad_ratio.d4_d5_vetoed,
        "1 in 5 million vs 1 in 2,000 must veto"
    );
}

#[test]
fn end_to_end_draft_splits_claims_and_binds_citations() {
    let draft = "Photon achieves 0.16 s median latency [d1], whereas Drug X increased mortality by 12% [d2].";
    let evidence = vec![
        EvidenceSpan::new(
            "d1",
            "Photon",
            "Photon achieves 160 ms median latency in Rust.",
        ),
        EvidenceSpan::new(
            "d2",
            "Drug X",
            "Drug X decreased mortality by 12% in clinical trials.",
        ),
    ];

    let receipt = evaluate_draft(draft, &evidence, GateConfig::default()).unwrap();
    assert_eq!(receipt.claims.len(), 2);
    assert!(receipt.claims[0].verdict.is_supported());
    assert!(receipt.claims[1].verdict.is_contradicted());
    assert_eq!(receipt.summary.supported, 1);
    assert_eq!(receipt.summary.contradicted, 1);
    assert_eq!(receipt.logical_hash.len(), 64);
}

#[test]
fn causal_chains_and_year_month_equivalence_avoid_false_veto() {
    let ev_causal = EvidenceSpan::new(
        "bio_1",
        "Tumor Suppressor",
        "Loss of PTEN expression promotes tumor proliferation in epithelial tissue.",
    );
    let ok_causal = verify_single_claim(
        "Reduced PTEN expression increases tumor proliferation in epithelial tissue.",
        &[ev_causal],
        GateConfig::default(),
    );
    assert!(
        !ok_causal.d4_d5_vetoed,
        "mixed causal chain should not falsely veto: {ok_causal:?}"
    );

    let ev_yr = EvidenceSpan::new(
        "time_1",
        "Cohort Follow-Up",
        "Patients were monitored for 60 months after surgical resection.",
    );
    let ok_yr = verify_single_claim(
        "Patients were monitored for 5 years after surgical resection.",
        &[ev_yr],
        GateConfig::default(),
    );
    assert!(
        !ok_yr.d4_d5_vetoed,
        "5 years == 60 months should pass cleanly: {ok_yr:?}"
    );
}
