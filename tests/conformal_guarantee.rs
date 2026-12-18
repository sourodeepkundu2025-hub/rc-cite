use std::collections::HashMap;

use rc_cite_conformal::{
    calibrate_crc, compute_risk_coverage, evaluate_crc_on_split, holm_bonferroni_adjust,
    mcnemar_exact_test, monte_carlo_exchangeability_audit, run_shift_audit_slice,
    CalibrationSample, SplitMix64,
};
use rc_cite_core::{AtomicClaim, EvidenceSpan, ExternalNliProbs, GateConfig, GateEngine, Verdict};

fn generate_exchangeable_pool(n: usize, seed: u64) -> Vec<CalibrationSample> {
    let mut rng = SplitMix64::new(seed);
    let mut samples = Vec::with_capacity(n);
    for i in 0..n {
        let is_supported = rng.next_f64() < 0.45;
        let base = if is_supported {
            0.55 + 0.45 * rng.next_f64()
        } else {
            0.10 + 0.65 * rng.next_f64()
        };
        // Simulate 30% of non-supported claims caught deterministically by D4/D5 veto
        let vetoed = !is_supported && rng.next_f64() < 0.30;
        samples.push(CalibrationSample {
            id: format!("s_{i:04}"),
            score: base,
            is_supported,
            vetoed,
            conflict: false,
        });
    }
    samples
}

#[test]
fn crc_finite_sample_guarantee_holds_across_200_exchangeable_splits() {
    let pool = generate_exchangeable_pool(1_000, 42);
    let alphas = [0.02, 0.05, 0.10];

    let report = monte_carlo_exchangeability_audit(&pool, &alphas, 200, 400, 42);
    assert_eq!(report.results.len(), 3);

    for res in &report.results {
        // Theorem 1 (Angelopoulos et al. ICLR 2024): E[L_test(lambda_hat(alpha))] <= alpha
        assert!(
            res.mean_empirical_test_risk <= res.alpha + 0.006,
            "CRC guarantee violated at alpha={}: mean empirical risk={:.5}",
            res.alpha,
            res.mean_empirical_test_risk
        );
        assert!(
            res.mean_coverage > 0.0,
            "expected positive coverage at alpha={}",
            res.alpha
        );
    }

    // Verify threshold monotonicity: stricter alpha => higher or equal threshold
    let l02 = report.results[0].mean_lambda_hat.unwrap();
    let l05 = report.results[1].mean_lambda_hat.unwrap();
    let l10 = report.results[2].mean_lambda_hat.unwrap();
    assert!(l02 >= l05 - 1e-6 && l05 >= l10 - 1e-6);
}

#[test]
fn crc_abstains_safely_when_calibration_set_is_too_small_for_alpha() {
    let tiny = generate_exchangeable_pool(15, 7);
    // 1 / (15 + 1) = 0.0625 > 0.02 => infeasible => must abstain completely (lambda_hat = None)
    let cal = calibrate_crc(&tiny, 0.02);
    assert!(!cal.feasible);
    assert!(cal.lambda_hat.is_none());

    let test = generate_exchangeable_pool(50, 99);
    let eval = evaluate_crc_on_split(&test, &cal);
    assert_eq!(eval.accepted_count, 0);
    assert_eq!(eval.empirical_test_risk, 0.0);
}

#[test]
fn aurc_and_e_aurc_are_exact_and_tie_invariant() {
    // Perfect ranking => E-AURC == 0.0
    let perfect = vec![
        CalibrationSample {
            id: "a".into(),
            score: 0.9,
            is_supported: true,
            vetoed: false,
            conflict: false,
        },
        CalibrationSample {
            id: "b".into(),
            score: 0.8,
            is_supported: true,
            vetoed: false,
            conflict: false,
        },
        CalibrationSample {
            id: "c".into(),
            score: 0.2,
            is_supported: false,
            vetoed: false,
            conflict: false,
        },
        CalibrationSample {
            id: "d".into(),
            score: 0.1,
            is_supported: false,
            vetoed: true,
            conflict: false,
        },
    ];
    let rc_perfect = compute_risk_coverage(&perfect, &[0.05, 0.10]);
    assert!(
        rc_perfect.e_aurc.abs() < 1e-9,
        "perfect ranking must yield E-AURC=0, got {}",
        rc_perfect.e_aurc
    );

    // Tied scores reversed IDs must yield identical AURC
    let tied_a = vec![
        CalibrationSample {
            id: "a1".into(),
            score: 0.5,
            is_supported: true,
            vetoed: false,
            conflict: false,
        },
        CalibrationSample {
            id: "a2".into(),
            score: 0.5,
            is_supported: false,
            vetoed: false,
            conflict: false,
        },
        CalibrationSample {
            id: "a3".into(),
            score: 0.5,
            is_supported: false,
            vetoed: false,
            conflict: false,
        },
    ];
    let tied_b = vec![
        CalibrationSample {
            id: "z9".into(),
            score: 0.5,
            is_supported: false,
            vetoed: false,
            conflict: false,
        },
        CalibrationSample {
            id: "a0".into(),
            score: 0.5,
            is_supported: true,
            vetoed: false,
            conflict: false,
        },
        CalibrationSample {
            id: "m5".into(),
            score: 0.5,
            is_supported: false,
            vetoed: false,
            conflict: false,
        },
    ];
    let rca = compute_risk_coverage(&tied_a, &[0.05]);
    let rcb = compute_risk_coverage(&tied_b, &[0.05]);
    assert!((rca.aurc - rcb.aurc).abs() < 1e-9);
}

#[test]
fn shift_audit_transparently_flags_exchangeability_violation() {
    let source_cal = generate_exchangeable_pool(400, 11);
    // Deliberate severe target shift: high scores assigned to false citations!
    let shifted_target: Vec<CalibrationSample> = (0..200)
        .map(|i| CalibrationSample {
            id: format!("shift_{i}"),
            score: 0.92,
            is_supported: i < 20, // 90% false citations scoring 0.92!
            vetoed: false,
            conflict: false,
        })
        .collect();

    let slice = run_shift_audit_slice(
        "synthetic_severe_shift",
        "source_clean",
        "target_shifted",
        "synthetic_stress",
        "unit_test_shift",
        false,
        &source_cal,
        &shifted_target,
        &[0.02, 0.05, 0.10],
    );

    assert!(
        slice.any_risk_violation,
        "shift audit MUST flag risk violation under severe uncalibrated shift"
    );
    assert!(slice
        .per_alpha
        .iter()
        .any(|a| a.guarantee_violated && a.risk_excess > 0.0));
}

#[test]
fn crc_exact_f64_holds_strictly_on_rational_five_sixths_and_1e12_plateaus() {
    // Gate 6 Oracle 1 regression: unrounded rational score plateau 5/6 = 0.8333333333333334.
    // Previously `round6(5/6) = 0.833333 < 5/6` flipped strict `>` into `>=` and caused a 12x
    // violation (0.594 vs alpha = 0.05)!
    let mut cal_56 = Vec::new();
    for i in 0..400 {
        let is_sup = i < 160; // 40% supported at 1.0, 60% unsupported at 5/6
        cal_56.push(CalibrationSample {
            id: format!("r_{i}"),
            score: if is_sup { 1.0 } else { 5.0 / 6.0 },
            is_supported: is_sup,
            vetoed: false,
            conflict: false,
        });
    }
    let cal = calibrate_crc(&cal_56, 0.05);
    let eval_self = evaluate_crc_on_split(&cal_56, &cal);
    assert_eq!(
        eval_self.false_citation_count, 0,
        "exact f64 lambda_hat MUST reject the entire 5/6 false plateau: cal={cal:?}, eval={eval_self:?}"
    );
    assert_eq!(eval_self.accepted_count, 160);
    assert!(eval_self.empirical_test_risk <= 0.05);

    // Repeat across 200 exchangeable Monte Carlo draws with the exact Oracle 1 distribution
    let mut rng = SplitMix64::new(1337);
    let pool_56: Vec<CalibrationSample> = (0..1_000)
        .map(|i| {
            let sup = rng.next_f64() < 0.40;
            CalibrationSample {
                id: format!("m_{i}"),
                score: if sup { 1.0 } else { 5.0 / 6.0 },
                is_supported: sup,
                vetoed: false,
                conflict: false,
            }
        })
        .collect();
    let mc = monte_carlo_exchangeability_audit(&pool_56, &[0.05], 200, 400, 42);
    assert!(
        mc.results[0].mean_empirical_test_risk <= 0.05,
        "Oracle 1 rational 5/6 plateau MC risk must be <= 0.05, got {:?}",
        mc.results[0]
    );
    assert_eq!(mc.results[0].max_empirical_test_risk, 0.0);

    // Gate 6 Oracle 4 regression: two false samples separated by 8e-13 (0.5 and 0.5 + 8e-13)
    // alongside 18 supported samples at 0.9 with n=20, alpha=0.05.
    // Exact plateau grouping must drop BOTH false samples and return lambda_hat = 0.5 + 8e-13.
    let mut cluster = vec![
        CalibrationSample {
            id: "f0".into(),
            score: 0.5,
            is_supported: false,
            vetoed: false,
            conflict: false,
        },
        CalibrationSample {
            id: "f1".into(),
            score: 0.5 + 8e-13,
            is_supported: false,
            vetoed: false,
            conflict: false,
        },
    ];
    for i in 0..18 {
        cluster.push(CalibrationSample {
            id: format!("s{i}"),
            score: 0.9,
            is_supported: true,
            vetoed: false,
            conflict: false,
        });
    }
    let cal_c = calibrate_crc(&cluster, 0.05);
    assert_eq!(cal_c.lambda_hat, Some(0.5 + 8e-13));
    let eval_c = evaluate_crc_on_split(&cluster, &cal_c);
    assert_eq!(eval_c.false_citation_count, 0);
    assert_eq!(eval_c.accepted_count, 18);
    assert!(((eval_c.false_citation_count + 1) as f64 / 21.0) <= 0.05);
}

#[test]
fn gate_engine_satisfies_theorem1_strict_gt_and_lambda_invariant_veto() {
    // Gate 6 Oracle 2 & Oracle 3 regression:
    // 1. Live GateEngine must use strict `>` matching crc.rs:accepts on exact score ties.
    // 2. V(c, E) (d4_d5_vetoed) and chosen evidence must be 100% invariant to `acceptance_threshold`,
    //    guaranteeing monotone non-increasing acceptance `accepted(lambda_2) <= accepted(lambda_1)`
    //    for all `lambda_2 > lambda_1`.
    let claim_text = "Drug X achieves 160 ms median response latency in human trials.";
    let atomic = AtomicClaim {
        claim_id: "c_mono".into(),
        text: claim_text.into(),
        clean_text: claim_text.into(),
        byte_start: 0,
        byte_end: claim_text.len(),
        citations: Vec::new(),
    };
    let evidence_veto_plus_backup = vec![
        EvidenceSpan::new(
            "d_veto",
            "Trial Veto",
            "Drug X achieves 320 ms median response latency in human trials.",
        ),
        EvidenceSpan::new(
            "d_clean",
            "Trial Clean",
            "Human trials evaluated response behavior of Drug X with neutral results.",
        ),
    ];

    let mut doc_nli = HashMap::new();
    doc_nli.insert(
        "d_veto".to_string(),
        ExternalNliProbs {
            p_entail: 0.52,
            p_contradict: 0.40,
            p_neutral: 0.08,
        },
    );
    doc_nli.insert(
        "d_clean".to_string(),
        ExternalNliProbs {
            p_entail: 0.48,
            p_contradict: 0.42,
            p_neutral: 0.10,
        },
    );

    let mut cfg_hi = GateConfig::onnx_neural_default("test-nli");
    cfg_hi.enable_conflict_detection = false;
    cfg_hi.acceptance_threshold = 0.25;
    let (v_hi, _) = GateEngine::new(cfg_hi).verify_claim_with_doc_nli(
        &atomic,
        &evidence_veto_plus_backup,
        None,
        Some(&doc_nli),
    );

    // Lower threshold to 0.05 (simulating calibrated Split-CRC lambda_hat < 0.25):
    // V(c, E) and best_evidence_id MUST NOT flip!
    let mut cfg_lo = GateConfig::onnx_neural_default("test-nli");
    cfg_lo.enable_conflict_detection = false;
    cfg_lo.acceptance_threshold = 0.05;
    let (v_lo, _) = GateEngine::new(cfg_lo).verify_claim_with_doc_nli(
        &atomic,
        &evidence_veto_plus_backup,
        None,
        Some(&doc_nli),
    );

    assert_eq!(
        v_hi.d4_d5_vetoed, v_lo.d4_d5_vetoed,
        "V(c, E) MUST be strictly invariant to acceptance_threshold lambda"
    );
    assert_eq!(
        v_hi.best_evidence_id, v_lo.best_evidence_id,
        "chosen evidence span MUST be strictly invariant to acceptance_threshold lambda"
    );

    // Strict `>` check on exact score tie inside live GateEngine (Oracle 2)
    let clean_ev = vec![EvidenceSpan::new(
        "d_ok",
        "Benchmark",
        "Drug X achieves 160 ms median response latency in human trials.",
    )];
    let cfg_probe = GateConfig {
        acceptance_threshold: 0.0,
        ..Default::default()
    };
    let (probe, _) = GateEngine::new(cfg_probe).verify_claim(&atomic, &clean_ev, None);
    let exact_score = probe.scores.hybrid_score;
    assert!(probe.accepted_under_threshold);

    let cfg_tie = GateConfig {
        acceptance_threshold: exact_score,
        ..Default::default()
    };
    let (at_tie, _) = GateEngine::new(cfg_tie).verify_claim(&atomic, &clean_ev, None);
    assert!(
        !at_tie.accepted_under_threshold && !at_tie.verdict.is_supported(),
        "live GateEngine MUST reject exact score tie (strict > matching crc.rs): score={exact_score}, at_tie={at_tie:?}"
    );

    // End-to-end parity between calibrate_crc / evaluate_crc_on_split and live GateEngine
    let thresholds = [-0.5, 0.0, 0.1, 0.2, 0.4, exact_score, 0.99, 1.5];
    let mut prev_acc = true;
    for lam in thresholds {
        let cfg_t = GateConfig {
            acceptance_threshold: lam,
            ..Default::default()
        };
        let (res, _) = GateEngine::new(cfg_t).verify_claim(&atomic, &clean_ev, None);
        if !prev_acc {
            assert!(
                !res.accepted_under_threshold,
                "Theorem 1 monotonicity violated at lambda={lam}"
            );
        }
        prev_acc = res.accepted_under_threshold;
    }

    // Native neural Verdict::Contradicted emitted directly by GateEngine (P0-3 single-engine parity)
    let mut contra_nli = HashMap::new();
    contra_nli.insert(
        "d_ok".to_string(),
        ExternalNliProbs {
            p_entail: 0.04,
            p_contradict: 0.91,
            p_neutral: 0.05,
        },
    );
    let cfg_nli = GateConfig::onnx_neural_default("test-nli");
    let (v_contra, _) = GateEngine::new(cfg_nli).verify_claim_with_doc_nli(
        &atomic,
        &clean_ev,
        None,
        Some(&contra_nli),
    );
    assert!(
        matches!(v_contra.verdict, Verdict::Contradicted { .. }),
        "GateEngine must natively emit Verdict::Contradicted on high neural p_contradict: {v_contra:?}"
    );
    assert!(
        !v_contra.d4_d5_vetoed,
        "neural contradiction must keep d4_d5_vetoed = false"
    );
}

#[test]
fn mcnemar_exact_and_holm_bonferroni_match_analytic_values() {
    // Analytic two-sided exact binomial test for b=10, c=0: p = 2 * 2^(-10) = 2/1024 = 0.001953125
    let cand = vec![true; 10];
    let base = vec![false; 10];
    let res = mcnemar_exact_test("demo", &cand, &base);
    assert_eq!(res.b_cand_only, 10);
    assert_eq!(res.c_base_only, 0);
    assert!(
        (res.p_value_exact_two_sided - 0.001953).abs() < 1e-6,
        "expected 0.001953, got {}",
        res.p_value_exact_two_sided
    );

    // Analytic Holm-Bonferroni on [0.001, 0.02, 0.04, 0.20]:
    // rank 0: 0.001 * 4 = 0.004
    // rank 1: max(0.004, 0.02 * 3) = 0.060
    // rank 2: max(0.060, 0.04 * 2) = 0.080
    // rank 3: max(0.080, 0.20 * 1) = 0.200
    let hb = holm_bonferroni_adjust(&[("t2", 0.04), ("t0", 0.001), ("t3", 0.20), ("t1", 0.02)]);
    assert!((hb[0].p_value_holm_bonferroni - 0.08).abs() < 1e-6);
    assert!((hb[1].p_value_holm_bonferroni - 0.004).abs() < 1e-6);
    assert!(hb[1].significant_at_005);
    assert!(!hb[3].significant_at_005);
    assert!((hb[3].p_value_holm_bonferroni - 0.06).abs() < 1e-6);
    assert!((hb[2].p_value_holm_bonferroni - 0.20).abs() < 1e-6);
}
