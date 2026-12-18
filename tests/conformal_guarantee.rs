use rc_cite_conformal::{
    calibrate_crc, compute_risk_coverage, evaluate_crc_on_split, monte_carlo_exchangeability_audit,
    run_shift_audit_slice, CalibrationSample, SplitMix64,
};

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
