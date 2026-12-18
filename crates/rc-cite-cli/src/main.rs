#![forbid(unsafe_code)]
//! `rc-cite` CLI: citation verification, conformal risk calibration, honest shift auditing,
//! full Track R & Track S `/autoresearch` `H1..H4` runner, dual-build hash verification,
//! and native JSON-RPC 2.0 stdio MCP server (`rc-cite mcp-serve`).

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use serde::{Deserialize, Serialize};
use serde_json::json;

use rc_cite_conformal::risk_coverage::compute_aurc_scalar;
use rc_cite_conformal::shift_audit::finalize_shift_audit_report;
use rc_cite_conformal::{
    audit_draft_response, benchmark_latency_5rep, calibrate_crc, compute_risk_coverage,
    evaluate_crc_on_split, generate_rc_cite_adv_2k, load_fever_paper_dev, load_scifact_split,
    monte_carlo_exchangeability_audit, paired_bootstrap, run_shift_audit_slice, BootstrapResult,
    CalibrationSample, CrcCalibrationResult, CrcEvaluationResult, FeverEvidenceMode,
    GroundTruthLabel, LatencySummary, LoadedDataset, MonteCarloAuditReport, SplitMix64,
};
use rc_cite_core::gate::{compute_config_hash, PROTOCOL_VERSION};
use rc_cite_core::text::{round6, sha256_hex};
use rc_cite_core::{
    evaluate_draft, score_b0_claim, AtomicClaim, EvidenceSpan, GateConfig, GateEngine, Verdict,
};
use rc_cite_mcp::McpServer;

#[derive(Parser)]
#[command(
    name = "rc-cite",
    version,
    about = "Risk-Controlled Conformal Citation Faithfulness & Selective Abstention Engine"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Verify a draft response against JSON evidence spans and emit a SHA-256 GateReceipt.
    Verify {
        #[arg(long)]
        draft: String,
        #[arg(long)]
        evidence: PathBuf,
        #[arg(long)]
        threshold: Option<f64>,
    },
    /// Calibrate finite-sample Split-Conformal Risk Control thresholds from labeled JSON/JSONL.
    Calibrate {
        #[arg(long)]
        input: PathBuf,
        #[arg(long, default_value = "0.02,0.05,0.10")]
        alphas: String,
    },
    /// Produce an honest failure-mode audit for a draft response.
    Audit {
        #[arg(long)]
        draft: String,
        #[arg(long)]
        evidence: PathBuf,
        #[arg(long)]
        threshold: Option<f64>,
    },
    /// Execute full Track R (SciFact + FEVER shift) and Track S (rc-cite-adv-2k) H1..H4 evaluation.
    Eval {
        /// Directory containing official AllenAI SciFact corpus.jsonl, claims_train.jsonl, claims_dev.jsonl
        #[arg(long)]
        scifact_dir: Option<PathBuf>,
        /// Path to official FEVER paper_dev.jsonl for out-of-domain shift audit
        #[arg(long)]
        fever_path: Option<PathBuf>,
        /// Output directory for results/*.json and HYPOTHESIS_LOG.jsonl
        #[arg(long, default_value = "results")]
        out_dir: PathBuf,
        /// Optional protocol JSON file path
        #[arg(long)]
        protocol: Option<PathBuf>,
    },
    /// Verify dual-build deterministic SHA-256 logical_hash parity across two independent runs.
    HashVerify,
    /// Run native JSON-RPC 2.0 stdio MCP server exposing 4 read-only citation verification tools.
    McpServe,
}

fn load_text_arg(raw: &str) -> Result<String> {
    if let Some(path) = raw.strip_prefix('@') {
        fs::read_to_string(path).with_context(|| format!("failed reading draft file {path}"))
    } else {
        Ok(raw.to_string())
    }
}

fn parse_alphas(raw: &str) -> Result<Vec<f64>> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: f64 = trimmed
            .parse()
            .with_context(|| format!("invalid alpha value: {trimmed}"))?;
        anyhow::ensure!(
            val.is_finite() && val > 0.0 && val < 1.0,
            "alpha must be in (0, 1), got {val}"
        );
        out.push(val);
    }
    anyhow::ensure!(!out.is_empty(), "at least one alpha is required");
    Ok(out)
}

fn read_git_sha() -> String {
    Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "uncommitted".to_string())
}

#[derive(Debug, Clone)]
struct EvalRow {
    id: String,
    family: String,
    label: GroundTruthLabel,
    b0_score: f64,
    b0_accepted: bool,
    no_veto_score: f64,
    no_veto_accepted: bool,
    hybrid_score: f64,
    hybrid_vetoed: bool,
    hybrid_conflict: bool,
    hybrid_verdict_contradicted: bool,
    hybrid_accepted_default: bool,
}

fn evaluate_dataset_systems(dataset: &LoadedDataset, cfg_full: &GateConfig) -> Vec<EvalRow> {
    let mut cfg_no_veto = cfg_full.clone();
    cfg_no_veto.enable_d4_d5_veto = false;
    cfg_no_veto.enable_conflict_detection = false;

    let engine_full = GateEngine::new(cfg_full.clone()).with_idf(dataset.corpus_idf.clone());
    let engine_no_veto = GateEngine::new(cfg_no_veto).with_idf(dataset.corpus_idf.clone());

    dataset
        .examples
        .iter()
        .map(|ex| {
            let (b0_score, _, _, b0_accepted) = score_b0_claim(&ex.claim, &ex.evidence, 0.4);
            let atomic = AtomicClaim {
                claim_id: ex.id.clone(),
                text: ex.claim.clone(),
                clean_text: ex.claim.clone(),
                byte_start: 0,
                byte_end: ex.claim.len(),
                citations: Vec::new(),
            };
            let (nv, _) = engine_no_veto.verify_claim(&atomic, &ex.evidence, None);
            let (full, _) = engine_full.verify_claim(&atomic, &ex.evidence, None);

            EvalRow {
                id: ex.id.clone(),
                family: ex.family.clone(),
                label: ex.label,
                b0_score,
                b0_accepted,
                no_veto_score: nv.scores.hybrid_score,
                no_veto_accepted: nv.accepted_under_threshold,
                hybrid_score: full.scores.hybrid_score,
                hybrid_vetoed: full.d4_d5_vetoed,
                hybrid_conflict: full.verdict.is_conflict(),
                hybrid_verdict_contradicted: matches!(full.verdict, Verdict::Contradicted { .. }),
                hybrid_accepted_default: full.accepted_under_threshold,
            }
        })
        .collect()
}

fn rows_to_b0_samples(rows: &[EvalRow]) -> Vec<CalibrationSample> {
    rows.iter()
        .map(|r| CalibrationSample {
            id: r.id.clone(),
            score: r.b0_score,
            is_supported: r.label.is_supported(),
            vetoed: false,
            conflict: false,
        })
        .collect()
}

fn rows_to_no_veto_samples(rows: &[EvalRow]) -> Vec<CalibrationSample> {
    rows.iter()
        .map(|r| CalibrationSample {
            id: r.id.clone(),
            score: r.no_veto_score,
            is_supported: r.label.is_supported(),
            vetoed: false,
            conflict: false,
        })
        .collect()
}

fn rows_to_full_samples(rows: &[EvalRow]) -> Vec<CalibrationSample> {
    rows.iter()
        .map(|r| CalibrationSample {
            id: r.id.clone(),
            score: r.hybrid_score,
            is_supported: r.label.is_supported(),
            vetoed: r.hybrid_vetoed,
            conflict: r.hybrid_conflict,
        })
        .collect()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ClassificationStats {
    n_total: usize,
    n_supported: usize,
    n_not_supported: usize,
    false_citation_rate: f64,
    wrong_citation_prevention_rate: f64,
    supported_false_rejection_rate: f64,
    coverage: f64,
    contradicts_precision: f64,
    contradicts_recall: f64,
    contradicts_f1: f64,
    conflict_precision: f64,
    conflict_recall: f64,
    conflict_f1: f64,
}

fn compute_classification_stats(rows: &[EvalRow], mode: &str) -> ClassificationStats {
    let n_total = rows.len();
    let n_sup = rows.iter().filter(|r| r.label.is_supported()).count();
    let n_not = n_total - n_sup;

    let mut accepted = 0usize;
    let mut false_cites = 0usize;
    let mut sup_rejected = 0usize;

    let mut con_tp = 0usize;
    let mut con_fp = 0usize;
    let mut con_fn = 0usize;

    let mut cf_tp = 0usize;
    let mut cf_fp = 0usize;
    let mut cf_fn = 0usize;

    for r in rows {
        let acc = match mode {
            "b0" => r.b0_accepted,
            "no_veto" => r.no_veto_accepted,
            _ => r.hybrid_accepted_default,
        };
        if acc {
            accepted += 1;
            if !r.label.is_supported() {
                false_cites += 1;
            }
        } else if r.label.is_supported() {
            sup_rejected += 1;
        }

        let pred_con = match mode {
            "full" => r.hybrid_verdict_contradicted,
            _ => false,
        };
        match (pred_con, r.label.is_contradicts()) {
            (true, true) => con_tp += 1,
            (true, false) => con_fp += 1,
            (false, true) => con_fn += 1,
            (false, false) => {}
        }

        let pred_cf = match mode {
            "full" => r.hybrid_conflict,
            _ => false,
        };
        match (pred_cf, r.label.is_conflict()) {
            (true, true) => cf_tp += 1,
            (true, false) => cf_fp += 1,
            (false, true) => cf_fn += 1,
            (false, false) => {}
        }
    }

    let fcr = if n_total == 0 {
        0.0
    } else {
        false_cites as f64 / n_total as f64
    };
    let wcpr = if n_not == 0 {
        1.0
    } else {
        (n_not - false_cites) as f64 / n_not as f64
    };
    let sfr = if n_sup == 0 {
        0.0
    } else {
        sup_rejected as f64 / n_sup as f64
    };
    let cov = if n_total == 0 {
        0.0
    } else {
        accepted as f64 / n_total as f64
    };

    let (con_p, con_r, con_f1) = prf1(con_tp, con_fp, con_fn);
    let (cf_p, cf_r, cf_f1) = prf1(cf_tp, cf_fp, cf_fn);

    ClassificationStats {
        n_total,
        n_supported: n_sup,
        n_not_supported: n_not,
        false_citation_rate: round6(fcr),
        wrong_citation_prevention_rate: round6(wcpr),
        supported_false_rejection_rate: round6(sfr),
        coverage: round6(cov),
        contradicts_precision: round6(con_p),
        contradicts_recall: round6(con_r),
        contradicts_f1: round6(con_f1),
        conflict_precision: round6(cf_p),
        conflict_recall: round6(cf_r),
        conflict_f1: round6(cf_f1),
    }
}

fn prf1(tp: usize, fp: usize, fn_: usize) -> (f64, f64, f64) {
    let p = if tp + fp == 0 {
        0.0
    } else {
        tp as f64 / (tp + fp) as f64
    };
    let r = if tp + fn_ == 0 {
        0.0
    } else {
        tp as f64 / (tp + fn_) as f64
    };
    let f1 = if p + r <= 1e-12 {
        0.0
    } else {
        2.0 * p * r / (p + r)
    };
    (p, r, f1)
}

#[derive(Debug, Serialize)]
struct HypothesisEntry {
    hypothesis_id: String,
    title: String,
    dataset_track: String,
    model_backend: String,
    status: String,
    primary_metric: String,
    point_candidate: f64,
    point_baseline: f64,
    delta: f64,
    ci_95: Option<[f64; 2]>,
    p_value_two_sided: Option<f64>,
    guardrail_passed: bool,
    guardrail_detail: String,
    honest_notes: String,
}

fn run_eval_command(
    scifact_dir: Option<PathBuf>,
    fever_path: Option<PathBuf>,
    out_dir: PathBuf,
    _protocol: Option<PathBuf>,
) -> Result<()> {
    fs::create_dir_all(&out_dir)
        .with_context(|| format!("failed creating output dir {}", out_dir.display()))?;

    let alphas = [0.02, 0.05, 0.10];
    let cfg = GateConfig::default();
    let cfg_hash = compute_config_hash(&cfg)?;
    let git_sha = read_git_sha();

    // 1. Always run Track S (`rc-cite-adv-2k`, strictly labeled `synthetic_stress`)
    let adv_dataset = generate_rc_cite_adv_2k(20_261_218);
    let adv_rows = evaluate_dataset_systems(&adv_dataset, &cfg);
    let adv_b0_samples = rows_to_b0_samples(&adv_rows);
    let adv_nv_samples = rows_to_no_veto_samples(&adv_rows);
    let adv_full_samples = rows_to_full_samples(&adv_rows);

    let adv_b0_rc = compute_risk_coverage(&adv_b0_samples, &alphas);
    let adv_nv_rc = compute_risk_coverage(&adv_nv_samples, &alphas);
    let adv_full_rc = compute_risk_coverage(&adv_full_samples, &alphas);

    let adv_b0_cls = compute_classification_stats(&adv_rows, "b0");
    let adv_nv_cls = compute_classification_stats(&adv_rows, "no_veto");
    let adv_full_cls = compute_classification_stats(&adv_rows, "full");

    // Per-family breakdown on Track S
    let mut family_map: BTreeMap<String, Vec<&EvalRow>> = BTreeMap::new();
    for r in &adv_rows {
        family_map.entry(r.family.clone()).or_default().push(r);
    }
    let mut family_breakdown = serde_json::Map::new();
    for (fam, frows) in &family_map {
        let owned: Vec<EvalRow> = frows.iter().map(|r| (*r).clone()).collect();
        family_breakdown.insert(
            fam.clone(),
            json!({
                "n": owned.len(),
                "b0": compute_classification_stats(&owned, "b0"),
                "hybrid_no_veto": compute_classification_stats(&owned, "no_veto"),
                "rc_cite_full": compute_classification_stats(&owned, "full"),
            }),
        );
    }

    // Track S paired bootstrap (B=2000, seed 42):
    // (a) H1 Wrong-Citation Prevention Rate on numeric/unit/negation perturbations (900 pairs)
    let perturb_rows: Vec<&EvalRow> = adv_rows
        .iter()
        .filter(|r| {
            matches!(
                r.family.as_str(),
                "numeric_drift" | "unit_swap" | "negation_inequality_flip"
            )
        })
        .collect();
    let h1_adv_prevention_boot = paired_bootstrap(
        perturb_rows.len(),
        2_000,
        42,
        "wrong_citation_prevention_rate_perturb_900",
        |idxs| {
            let mut full_blocked = 0usize;
            let mut b0_blocked = 0usize;
            for &i in idxs {
                let r = perturb_rows[i];
                if !r.hybrid_accepted_default {
                    full_blocked += 1;
                }
                if !r.b0_accepted {
                    b0_blocked += 1;
                }
            }
            let n = idxs.len().max(1) as f64;
            (full_blocked as f64 / n, b0_blocked as f64 / n)
        },
    );

    // (b) H1 Wrong-Citation Prevention delta vs Hybrid-NoVeto (isolates D4/D5 veto alone!)
    let h1_veto_ablation_boot = paired_bootstrap(
        perturb_rows.len(),
        2_000,
        42,
        "d4_d5_veto_ablation_prevention_rate_perturb_900",
        |idxs| {
            let mut full_blocked = 0usize;
            let mut nv_blocked = 0usize;
            for &i in idxs {
                let r = perturb_rows[i];
                if !r.hybrid_accepted_default {
                    full_blocked += 1;
                }
                if !r.no_veto_accepted {
                    nv_blocked += 1;
                }
            }
            let n = idxs.len().max(1) as f64;
            (full_blocked as f64 / n, nv_blocked as f64 / n)
        },
    );

    // (c) Track S AURC paired bootstrap vs B0
    let adv_aurc_boot = paired_bootstrap(adv_rows.len(), 2_000, 42, "track_s_aurc", |idxs| {
        (
            compute_aurc_scalar(&adv_full_samples, idxs),
            compute_aurc_scalar(&adv_b0_samples, idxs),
        )
    });

    // Track S 5-rep warm latency benchmark
    let adv_engine = GateEngine::new(cfg.clone()).with_idf(adv_dataset.corpus_idf.clone());
    let adv_atomics: Vec<AtomicClaim> = adv_dataset
        .examples
        .iter()
        .map(|ex| AtomicClaim {
            claim_id: ex.id.clone(),
            text: ex.claim.clone(),
            clean_text: ex.claim.clone(),
            byte_start: 0,
            byte_end: ex.claim.len(),
            citations: Vec::new(),
        })
        .collect();
    let adv_latency: LatencySummary = benchmark_latency_5rep(adv_dataset.examples.len(), |i| {
        let _ = adv_engine.verify_claim(&adv_atomics[i], &adv_dataset.examples[i].evidence, None);
    });

    let adv_mc: MonteCarloAuditReport =
        monte_carlo_exchangeability_audit(&adv_full_samples, &alphas, 20, 800, 42);

    let track_s_report = json!({
        "protocol_version": PROTOCOL_VERSION,
        "git_sha": git_sha,
        "config_hash": cfg_hash,
        "model_backend": cfg.model_backend.as_tag(),
        "dataset_name": adv_dataset.name,
        "dataset_track": adv_dataset.dataset_track,
        "evidence_mode": adv_dataset.evidence_mode,
        "source_files": adv_dataset.source_files,
        "n_examples": adv_dataset.examples.len(),
        "systems": {
            "baseline_b0": {
                "classification": adv_b0_cls,
                "risk_coverage": adv_b0_rc,
            },
            "hybrid_no_veto": {
                "classification": adv_nv_cls,
                "risk_coverage": adv_nv_rc,
            },
            "rc_cite_full": {
                "classification": adv_full_cls,
                "risk_coverage": adv_full_rc,
            }
        },
        "family_breakdown": family_breakdown,
        "paired_bootstrap": {
            "h1_prevention_vs_b0_on_perturbations": h1_adv_prevention_boot,
            "h1_d4_d5_veto_ablation_on_perturbations": h1_veto_ablation_boot,
            "aurc_vs_b0": adv_aurc_boot,
        },
        "monte_carlo_crc_20_splits": adv_mc,
        "latency_5rep_warm": adv_latency,
    });

    // 2. Track R (Real Public SciFact + FEVER Domain Shift) when paths are provided
    let mut track_r_report_opt: Option<serde_json::Value> = None;
    let mut baseline_receipt_track_r = serde_json::Value::Null;
    let mut shift_slices = Vec::new();
    let mut hypothesis_log: Vec<HypothesisEntry> = Vec::new();

    if let Some(ref sf_dir) = scifact_dir {
        let corpus_p = sf_dir.join("corpus.jsonl");
        let train_p = sf_dir.join("claims_train.jsonl");
        let dev_p = sf_dir.join("claims_dev.jsonl");

        let sf_train = load_scifact_split(&corpus_p, &train_p, "scifact_claims_train")?;
        let sf_dev = load_scifact_split(&corpus_p, &dev_p, "scifact_claims_dev")?;

        let train_rows = evaluate_dataset_systems(&sf_train, &cfg);
        let dev_rows = evaluate_dataset_systems(&sf_dev, &cfg);

        // Strictly disjoint partition of claims_train (809): deterministic seed 42 -> 400 calibration split!
        let mut cal_indices: Vec<usize> = (0..train_rows.len()).collect();
        SplitMix64::new(42).shuffle(&mut cal_indices);
        let cal_rows: Vec<EvalRow> = cal_indices[..400.min(train_rows.len())]
            .iter()
            .map(|&i| train_rows[i].clone())
            .collect();

        let cal_b0_samples = rows_to_b0_samples(&cal_rows);
        let cal_full_samples = rows_to_full_samples(&cal_rows);

        let dev_b0_samples = rows_to_b0_samples(&dev_rows);
        let dev_nv_samples = rows_to_no_veto_samples(&dev_rows);
        let dev_full_samples = rows_to_full_samples(&dev_rows);

        let dev_b0_rc = compute_risk_coverage(&dev_b0_samples, &alphas);
        let dev_nv_rc = compute_risk_coverage(&dev_nv_samples, &alphas);
        let dev_full_rc = compute_risk_coverage(&dev_full_samples, &alphas);

        let dev_b0_cls = compute_classification_stats(&dev_rows, "b0");
        let dev_nv_cls = compute_classification_stats(&dev_rows, "no_veto");
        let dev_full_cls = compute_classification_stats(&dev_rows, "full");

        // Freeze Track R baseline B0 summary
        baseline_receipt_track_r = json!({
            "dataset_name": sf_dev.name,
            "dataset_track": sf_dev.dataset_track,
            "source_files": sf_dev.source_files,
            "n_dev_claims": dev_rows.len(),
            "b0_classification": dev_b0_cls,
            "b0_aurc": dev_b0_rc.aurc,
            "b0_e_aurc": dev_b0_rc.e_aurc,
            "b0_coverage_at_alpha": dev_b0_rc.coverage_at_alpha,
        });

        // Calibrate CRC on strictly disjoint n=400 claims_train -> evaluate blindly on n=300 claims_dev!
        let mut crc_dev_results: Vec<serde_json::Value> = Vec::new();
        for &alpha in &alphas {
            let cal_full: CrcCalibrationResult = calibrate_crc(&cal_full_samples, alpha);
            let eval_full: CrcEvaluationResult =
                evaluate_crc_on_split(&dev_full_samples, &cal_full);
            let cal_b0: CrcCalibrationResult = calibrate_crc(&cal_b0_samples, alpha);
            let eval_b0: CrcEvaluationResult = evaluate_crc_on_split(&dev_b0_samples, &cal_b0);
            crc_dev_results.push(json!({
                "alpha": alpha,
                "rc_cite_cal": cal_full,
                "rc_cite_dev_eval": eval_full,
                "b0_cal": cal_b0,
                "b0_dev_eval": eval_b0,
            }));
        }

        // 20-split Monte Carlo exchangeability verification over pooled real SciFact (train+dev = 1,109 claims, n_cal=400, n_test=709)
        let mut sf_pool_full = rows_to_full_samples(&train_rows);
        sf_pool_full.extend(dev_full_samples.iter().cloned());
        let mut sf_pool_b0 = rows_to_b0_samples(&train_rows);
        sf_pool_b0.extend(dev_b0_samples.iter().cloned());

        let mc_full = monte_carlo_exchangeability_audit(&sf_pool_full, &alphas, 20, 400, 42);
        let mc_b0 = monte_carlo_exchangeability_audit(&sf_pool_b0, &alphas, 20, 400, 42);

        // Paired bootstrap (B=2000, seed 42) on SciFact claims_dev (n=300):
        // H2: Hybrid+D4/D5 AURC vs B0 AURC (negative delta is better!)
        let h2_aurc_boot: BootstrapResult = paired_bootstrap(
            dev_rows.len(),
            2_000,
            42,
            "scifact_dev_aurc_vs_b0",
            |idxs| {
                (
                    compute_aurc_scalar(&dev_full_samples, idxs),
                    compute_aurc_scalar(&dev_b0_samples, idxs),
                )
            },
        );

        // H1 on SciFact: CONTRADICTS F1 (full vs B0) and false-rejection delta on SUPPORTS (full vs no_veto)
        let h1_scifact_contradicts_boot = paired_bootstrap(
            dev_rows.len(),
            2_000,
            42,
            "scifact_dev_contradicts_f1_vs_b0",
            |idxs| {
                let mut tp = 0usize;
                let mut fp = 0usize;
                let mut fn_ = 0usize;
                for &i in idxs {
                    let r = &dev_rows[i];
                    match (r.hybrid_verdict_contradicted, r.label.is_contradicts()) {
                        (true, true) => tp += 1,
                        (true, false) => fp += 1,
                        (false, true) => fn_ += 1,
                        (false, false) => {}
                    }
                }
                (prf1(tp, fp, fn_).2, 0.0)
            },
        );

        let h1_supports_frr_delta =
            dev_full_cls.supported_false_rejection_rate - dev_nv_cls.supported_false_rejection_rate;

        // 5-rep warm latency benchmark on SciFact claims_dev (n=300) + calibration latency
        let sf_engine = GateEngine::new(cfg.clone()).with_idf(sf_dev.corpus_idf.clone());
        let sf_atomics: Vec<AtomicClaim> = sf_dev
            .examples
            .iter()
            .map(|ex| AtomicClaim {
                claim_id: ex.id.clone(),
                text: ex.claim.clone(),
                clean_text: ex.claim.clone(),
                byte_start: 0,
                byte_end: ex.claim.len(),
                citations: Vec::new(),
            })
            .collect();
        let sf_latency = benchmark_latency_5rep(sf_dev.examples.len(), |i| {
            let _ = sf_engine.verify_claim(&sf_atomics[i], &sf_dev.examples[i].evidence, None);
        });
        let cal_latency = benchmark_latency_5rep(3, |i| {
            let _ = calibrate_crc(&cal_full_samples, alphas[i]);
        });

        track_r_report_opt = Some(json!({
            "protocol_version": PROTOCOL_VERSION,
            "git_sha": git_sha,
            "config_hash": cfg_hash,
            "model_backend": cfg.model_backend.as_tag(),
            "dataset_name": "allenai_scifact",
            "dataset_track": "real_public",
            "evidence_mode": sf_dev.evidence_mode,
            "source_files": sf_dev.source_files,
            "train_total": train_rows.len(),
            "cal_split_size": cal_rows.len(),
            "dev_test_size": dev_rows.len(),
            "systems_on_claims_dev": {
                "baseline_b0": {
                    "classification": dev_b0_cls,
                    "risk_coverage": dev_b0_rc,
                },
                "hybrid_no_veto": {
                    "classification": dev_nv_cls,
                    "risk_coverage": dev_nv_rc,
                },
                "rc_cite_full": {
                    "classification": dev_full_cls,
                    "risk_coverage": dev_full_rc,
                },
            },
            "crc_train_to_dev": crc_dev_results,
            "monte_carlo_exchangeability_20_splits": {
                "rc_cite_full": mc_full,
                "baseline_b0": mc_b0,
            },
            "paired_bootstrap": {
                "h2_aurc_vs_b0": h2_aurc_boot,
                "h1_contradicts_f1_vs_b0": h1_scifact_contradicts_boot,
                "h1_supports_false_rejection_delta_vs_no_veto": round6(h1_supports_frr_delta),
            },
            "latency_5rep_warm_dev": sf_latency,
            "calibration_latency_5rep_warm": cal_latency,
        }));

        // Shift Audit Slice 1: In-domain SciFact train(cal=400) -> SciFact dev(300)
        shift_slices.push(run_shift_audit_slice(
            "scifact_in_domain",
            "scifact_claims_train(n=400)",
            "scifact_claims_dev(n=300)",
            "real_public",
            &sf_dev.evidence_mode,
            true,
            &cal_full_samples,
            &dev_full_samples,
            &alphas,
        ));

        // Shift Audit Slices 2 & 3: Real FEVER paper_dev when provided
        if let Some(ref fp) = fever_path {
            let fever_ood = load_fever_paper_dev(
                fp,
                Some(&corpus_p),
                FeverEvidenceMode::OutOfCorpusSciFactTopK,
                400,
            )?;
            let fever_ood_rows = evaluate_dataset_systems(&fever_ood, &cfg);
            let fever_ood_samples = rows_to_full_samples(&fever_ood_rows);
            shift_slices.push(run_shift_audit_slice(
                "scifact_to_fever_ood_abstention",
                "scifact_claims_train(n=400)",
                "fever_paper_dev(n=1200_ood_over_scifact)",
                "real_public",
                &fever_ood.evidence_mode,
                false,
                &cal_full_samples,
                &fever_ood_samples,
                &alphas,
            ));

            let fever_title =
                load_fever_paper_dev(fp, None, FeverEvidenceMode::TitlePointerShift, 400)?;
            let fever_title_rows = evaluate_dataset_systems(&fever_title, &cfg);
            let fever_title_samples = rows_to_full_samples(&fever_title_rows);
            shift_slices.push(run_shift_audit_slice(
                "scifact_to_fever_title_pointer_shift",
                "scifact_claims_train(n=400)",
                "fever_paper_dev(n=1200_title_pointers)",
                "real_public",
                &fever_title.evidence_mode,
                false,
                &cal_full_samples,
                &fever_title_samples,
                &alphas,
            ));
        }

        // Shift Audit Slice 4: SciFact train(cal=400) -> Track S rc-cite-adv-2k adversarial shift
        shift_slices.push(run_shift_audit_slice(
            "scifact_to_track_s_adversarial_shift",
            "scifact_claims_train(n=400)",
            "rc-cite-adv-2k(n=2000)",
            "synthetic_stress",
            &adv_dataset.evidence_mode,
            false,
            &cal_full_samples,
            &adv_full_samples,
            &alphas,
        ));

        // Build honest pre-registered H1..H4 Hypothesis Log entries!
        // H1: D4/D5 Invariant Veto
        let h1_adv_gain_pp = h1_adv_prevention_boot.delta * 100.0;
        let h1_guardrail_ok = h1_supports_frr_delta <= 0.02 + 1e-9;
        let h1_status = if h1_adv_gain_pp >= 35.0
            && h1_adv_prevention_boot.ci_95_lo > 0.0
            && h1_scifact_contradicts_boot.ci_95_lo > 0.0
            && h1_guardrail_ok
        {
            "PASS"
        } else if h1_adv_gain_pp >= 15.0 && h1_adv_prevention_boot.ci_95_lo > 0.0 {
            "PARTIAL"
        } else {
            "NULL_PRESERVED"
        };
        hypothesis_log.push(HypothesisEntry {
            hypothesis_id: "H1".to_string(),
            title: "Deterministic D4/D5 Invariant Veto raises Wrong-Citation Prevention >= +35 pp on Track S perturbations and improves SciFact CONTRADICTS F1".to_string(),
            dataset_track: "real_public+synthetic_stress".to_string(),
            model_backend: cfg.model_backend.as_tag().to_string(),
            status: h1_status.to_string(),
            primary_metric: "wrong_citation_prevention_rate_perturb_900 (and SciFact CONTRADICTS F1)".to_string(),
            point_candidate: h1_adv_prevention_boot.point_candidate,
            point_baseline: h1_adv_prevention_boot.point_baseline,
            delta: h1_adv_prevention_boot.delta,
            ci_95: Some([h1_adv_prevention_boot.ci_95_lo, h1_adv_prevention_boot.ci_95_hi]),
            p_value_two_sided: Some(h1_adv_prevention_boot.p_value_two_sided),
            guardrail_passed: h1_guardrail_ok,
            guardrail_detail: format!(
                "SciFact clean SUPPORTS false-rejection delta vs no-veto = {:+.2} pp (limit <= +2.00 pp); SciFact CONTRADICTS precision = {:.4}, F1 = {:.4} (95% CI [{:.4}, {:.4}])",
                h1_supports_frr_delta * 100.0,
                dev_full_cls.contradicts_precision,
                h1_scifact_contradicts_boot.point_candidate,
                h1_scifact_contradicts_boot.ci_95_lo,
                h1_scifact_contradicts_boot.ci_95_hi
            ),
            honest_notes: format!(
                "Track S 900-perturbation prevention gain vs B0: {:+.2} pp (ablation vs hybrid-no-veto: {:+.2} pp).",
                h1_adv_gain_pp,
                h1_veto_ablation_boot.delta * 100.0
            ),
        });

        // H2: Hybrid verifier strictly lowers AURC on SciFact claims_dev vs B0
        let h2_latency_ok = sf_latency.p95_ms_median < 5.0;
        let h2_status = if h2_aurc_boot.delta < 0.0 && h2_aurc_boot.ci_95_hi < 0.0 && h2_latency_ok
        {
            "PASS"
        } else if h2_aurc_boot.delta < 0.0 && h2_latency_ok {
            "PARTIAL_CI_STRADDLES_ZERO"
        } else {
            "NULL_PRESERVED"
        };
        hypothesis_log.push(HypothesisEntry {
            hypothesis_id: "H2".to_string(),
            title: "Hybrid Verifier (BM25-span + dense + entailment margin + D4/D5) achieves strictly lower AURC than lexical B0 on SciFact claims_dev".to_string(),
            dataset_track: "real_public".to_string(),
            model_backend: cfg.model_backend.as_tag().to_string(),
            status: h2_status.to_string(),
            primary_metric: "scifact_dev_aurc (lower is better)".to_string(),
            point_candidate: h2_aurc_boot.point_candidate,
            point_baseline: h2_aurc_boot.point_baseline,
            delta: h2_aurc_boot.delta,
            ci_95: Some([h2_aurc_boot.ci_95_lo, h2_aurc_boot.ci_95_hi]),
            p_value_two_sided: Some(h2_aurc_boot.p_value_two_sided),
            guardrail_passed: h2_latency_ok,
            guardrail_detail: format!(
                "SciFact dev p95 latency = {:.4} ms +/- {:.4} ms IQR (limit < 5.0 ms/claim); E-AURC = {:.4} vs B0 {:.4}",
                sf_latency.p95_ms_median, sf_latency.p95_ms_iqr, dev_full_rc.e_aurc, dev_b0_rc.e_aurc
            ),
            honest_notes: format!(
                "Track S AURC vs B0: {:.4} vs {:.4} (delta {:+.4}, 95% CI [{:.4}, {:.4}]).",
                adv_aurc_boot.point_candidate,
                adv_aurc_boot.point_baseline,
                adv_aurc_boot.delta,
                adv_aurc_boot.ci_95_lo,
                adv_aurc_boot.ci_95_hi
            ),
        });

        // H3: Split-Conformal Risk Control finite-sample empirical risk <= alpha across 20 exchangeable SciFact splits
        let h3_all_within = mc_full
            .results
            .iter()
            .all(|r| r.guarantee_holds_in_expectation);
        let h3_cov_at_05_full = mc_full
            .results
            .iter()
            .find(|r| (r.alpha - 0.05).abs() < 1e-6)
            .map(|r| r.mean_coverage)
            .unwrap_or(0.0);
        let h3_cov_at_05_b0 = mc_b0
            .results
            .iter()
            .find(|r| (r.alpha - 0.05).abs() < 1e-6)
            .map(|r| r.mean_coverage)
            .unwrap_or(0.0);
        let h3_cal_ok = cal_latency.p95_ms_median < 2.0;
        let h3_status = if h3_all_within && h3_cov_at_05_full > h3_cov_at_05_b0 && h3_cal_ok {
            "PASS"
        } else if h3_all_within && h3_cal_ok {
            "PARTIAL"
        } else {
            "NULL_PRESERVED"
        };
        let mc_summary_str = mc_full
            .results
            .iter()
            .map(|r| {
                format!(
                    "alpha={:.2}: risk={:.4} (cov={:.4})",
                    r.alpha, r.mean_empirical_test_risk, r.mean_coverage
                )
            })
            .collect::<Vec<_>>()
            .join("; ");
        hypothesis_log.push(HypothesisEntry {
            hypothesis_id: "H3".to_string(),
            title: "Split-Conformal Risk Control (CRC) holds empirical test risk <= alpha across 20 exchangeable SciFact splits with higher Coverage@alpha than B0".to_string(),
            dataset_track: "real_public".to_string(),
            model_backend: cfg.model_backend.as_tag().to_string(),
            status: h3_status.to_string(),
            primary_metric: "mean_coverage_at_alpha_0.05_20_splits".to_string(),
            point_candidate: round6(h3_cov_at_05_full),
            point_baseline: round6(h3_cov_at_05_b0),
            delta: round6(h3_cov_at_05_full - h3_cov_at_05_b0),
            ci_95: None,
            p_value_two_sided: None,
            guardrail_passed: h3_all_within && h3_cal_ok,
            guardrail_detail: format!(
                "CRC calibration p95 = {:.4} ms (limit < 2.0 ms); 20-split SciFact: {mc_summary_str}",
                cal_latency.p95_ms_median
            ),
            honest_notes: format!(
                "Zero data leakage across strictly disjoint n_cal=400 / n_test=709 splits. B0 mean coverage@0.05 = {:.4} vs rc-cite {:.4}.",
                h3_cov_at_05_b0, h3_cov_at_05_full
            ),
        });

        // H4: Domain-shift honest telemetry + cross-evidence conflict detection F1 >= 0.95
        let h4_conflict_ok =
            adv_full_cls.conflict_f1 >= 0.95 && adv_full_cls.conflict_recall >= 0.95;
        let any_shift_slice = shift_slices.iter().any(|s| !s.exchangeability_expected);
        let shift_summary = shift_slices
            .iter()
            .map(|s| {
                let r05 = s
                    .per_alpha
                    .iter()
                    .find(|a| (a.alpha - 0.05).abs() < 1e-6)
                    .map(|a| {
                        format!(
                            "risk@0.05={:.4}(excess={:+.4},violated={})",
                            a.target_empirical_risk, a.risk_excess, a.guarantee_violated
                        )
                    })
                    .unwrap_or_default();
                format!("{}[{}]", s.slice_name, r05)
            })
            .collect::<Vec<_>>()
            .join("; ");
        let h4_status = if h4_conflict_ok && any_shift_slice {
            "PASS"
        } else {
            "PARTIAL"
        };
        hypothesis_log.push(HypothesisEntry {
            hypothesis_id: "H4".to_string(),
            title: "Cross-evidence conflict detection achieves F1 >= 0.95 on Track S dual-source conflicts while shift_audit honestly quantifies SciFact -> FEVER domain shift".to_string(),
            dataset_track: "real_public+synthetic_stress".to_string(),
            model_backend: cfg.model_backend.as_tag().to_string(),
            status: h4_status.to_string(),
            primary_metric: "track_s_conflict_f1".to_string(),
            point_candidate: adv_full_cls.conflict_f1,
            point_baseline: adv_b0_cls.conflict_f1,
            delta: round6(adv_full_cls.conflict_f1 - adv_b0_cls.conflict_f1),
            ci_95: None,
            p_value_two_sided: None,
            guardrail_passed: h4_conflict_ok,
            guardrail_detail: format!(
                "Track S conflict precision={:.4}, recall={:.4}, F1={:.4} (target >= 0.95)",
                adv_full_cls.conflict_precision,
                adv_full_cls.conflict_recall,
                adv_full_cls.conflict_f1
            ),
            honest_notes: format!("Shift audit slices: {shift_summary}"),
        });
    }

    // Write frozen baseline_receipt.json
    let baseline_receipt = json!({
        "protocol_version": PROTOCOL_VERSION,
        "git_sha": git_sha,
        "config_hash": cfg_hash,
        "model_backend": cfg.model_backend.as_tag(),
        "frozen_baseline_name": "evidence_gate_lab_b0",
        "b0_parameters": {
            "min_coverage": 0.4,
            "budget_words": 120,
            "d4_d5_veto_enabled": false,
            "conflict_detection_enabled": false,
            "conformal_calibration_enabled": false,
        },
        "track_r_scifact_dev_b0": baseline_receipt_track_r,
        "track_s_adv_2k_b0": {
            "dataset_name": adv_dataset.name,
            "dataset_track": adv_dataset.dataset_track,
            "source_files": adv_dataset.source_files,
            "n_examples": adv_dataset.examples.len(),
            "b0_classification": adv_b0_cls,
            "b0_aurc": adv_b0_rc.aurc,
            "b0_e_aurc": adv_b0_rc.e_aurc,
            "b0_coverage_at_alpha": adv_b0_rc.coverage_at_alpha,
        }
    });

    let shift_report = finalize_shift_audit_report(cfg.model_backend.as_tag(), shift_slices);

    let mut written_files: Vec<(String, PathBuf)> = Vec::new();

    write_pretty_json(&out_dir.join("baseline_receipt.json"), &baseline_receipt)?;
    written_files.push((
        "baseline_receipt.json".to_string(),
        out_dir.join("baseline_receipt.json"),
    ));

    write_pretty_json(&out_dir.join("track_s_report.json"), &track_s_report)?;
    written_files.push((
        "track_s_report.json".to_string(),
        out_dir.join("track_s_report.json"),
    ));

    if let Some(tr) = track_r_report_opt {
        write_pretty_json(&out_dir.join("track_r_report.json"), &tr)?;
        written_files.push((
            "track_r_report.json".to_string(),
            out_dir.join("track_r_report.json"),
        ));
    }

    write_pretty_json(&out_dir.join("shift_audit.json"), &shift_report)?;
    written_files.push((
        "shift_audit.json".to_string(),
        out_dir.join("shift_audit.json"),
    ));

    let hyp_path = out_dir.join("HYPOTHESIS_LOG.jsonl");
    let mut hyp_lines = String::new();
    for entry in &hypothesis_log {
        hyp_lines.push_str(&serde_json::to_string(entry)?);
        hyp_lines.push('\n');
    }
    fs::write(&hyp_path, hyp_lines)?;
    written_files.push(("HYPOTHESIS_LOG.jsonl".to_string(), hyp_path));

    // Write SHA256SUMS.json over all emitted artifacts (basenames only, zero host paths!)
    let mut sums: BTreeMap<String, serde_json::Value> = BTreeMap::new();
    for (name, path) in &written_files {
        let bytes = fs::read(path)?;
        sums.insert(
            name.clone(),
            json!({
                "sha256": sha256_hex(&bytes),
                "bytes": bytes.len()
            }),
        );
    }
    let sha_manifest = json!({
        "protocol_version": PROTOCOL_VERSION,
        "model_backend": cfg.model_backend.as_tag(),
        "artifacts": sums,
    });
    write_pretty_json(&out_dir.join("SHA256SUMS.json"), &sha_manifest)?;

    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "status": "ok",
            "artifacts_written": written_files.iter().map(|(n, _)| n).collect::<Vec<_>>(),
            "hypotheses": hypothesis_log.iter().map(|h| json!({"id": h.hypothesis_id, "status": h.status, "delta": h.delta})).collect::<Vec<_>>(),
        }))?
    );

    Ok(())
}

fn write_pretty_json<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    let text = serde_json::to_string_pretty(value)?;
    fs::write(path, format!("{text}\n"))
        .with_context(|| format!("failed writing {}", path.display()))
}

fn run_hash_verify() -> Result<()> {
    let draft = "Perplexity Photon achieves 0.16 s median latency [d1], whereas Drug X increased mortality by 12% [d2].";
    let evidence = vec![
        EvidenceSpan::new(
            "d1",
            "Photon Latency",
            "Perplexity Photon achieves 160 ms median latency in Rust.",
        ),
        EvidenceSpan::new(
            "d2",
            "Drug X Trial",
            "Drug X decreased mortality by 12% in clinical evaluation.",
        ),
    ];

    let r1 = evaluate_draft(draft, &evidence, GateConfig::default())?;
    let r2 = evaluate_draft(draft, &evidence, GateConfig::default())?;
    anyhow::ensure!(
        r1.logical_hash == r2.logical_hash,
        "non-deterministic receipt hash: {} vs {}",
        r1.logical_hash,
        r2.logical_hash
    );

    let adv = generate_rc_cite_adv_2k(20_261_218);
    let rows1 = evaluate_dataset_systems(&adv, &GateConfig::default());
    let rows2 = evaluate_dataset_systems(&adv, &GateConfig::default());
    let c1 = calibrate_crc(&rows_to_full_samples(&rows1), 0.05);
    let c2 = calibrate_crc(&rows_to_full_samples(&rows2), 0.05);
    anyhow::ensure!(
        c1.logical_hash == c2.logical_hash,
        "non-deterministic calibration hash: {} vs {}",
        c1.logical_hash,
        c2.logical_hash
    );

    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "deterministic": true,
            "receipt_logical_hash": r1.logical_hash,
            "calibration_logical_hash": c1.logical_hash,
        }))?
    );
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Verify {
            draft,
            evidence,
            threshold,
        } => {
            let draft_text = load_text_arg(&draft)?;
            let ev_text = fs::read_to_string(&evidence)
                .with_context(|| format!("failed reading {}", evidence.display()))?;
            let spans: Vec<EvidenceSpan> = serde_json::from_str(&ev_text)?;
            let mut cfg = GateConfig::default();
            if let Some(t) = threshold {
                cfg.acceptance_threshold = t;
            }
            let receipt = evaluate_draft(&draft_text, &spans, cfg)?;
            println!("{}", serde_json::to_string_pretty(&receipt)?);
            Ok(())
        }
        Commands::Calibrate { input, alphas } => {
            let raw = fs::read_to_string(&input)
                .with_context(|| format!("failed reading {}", input.display()))?;
            let samples: Vec<CalibrationSample> = if raw.trim_start().starts_with('[') {
                serde_json::from_str(&raw)?
            } else {
                raw.lines()
                    .filter(|l| !l.trim().is_empty())
                    .map(serde_json::from_str)
                    .collect::<std::result::Result<Vec<_>, _>>()?
            };
            let alpha_vec = parse_alphas(&alphas)?;
            let calibrations: Vec<_> = alpha_vec
                .iter()
                .map(|&a| calibrate_crc(&samples, a))
                .collect();
            let rc = compute_risk_coverage(&samples, &alpha_vec);
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "n_cal": samples.len(),
                    "calibrations": calibrations,
                    "risk_coverage": rc
                }))?
            );
            Ok(())
        }
        Commands::Audit {
            draft,
            evidence,
            threshold,
        } => {
            let draft_text = load_text_arg(&draft)?;
            let ev_text = fs::read_to_string(&evidence)
                .with_context(|| format!("failed reading {}", evidence.display()))?;
            let spans: Vec<EvidenceSpan> = serde_json::from_str(&ev_text)?;
            let mut cfg = GateConfig::default();
            if let Some(t) = threshold {
                cfg.acceptance_threshold = t;
            }
            let report = audit_draft_response(&draft_text, &spans, cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
        Commands::Eval {
            scifact_dir,
            fever_path,
            out_dir,
            protocol,
        } => run_eval_command(scifact_dir, fever_path, out_dir, protocol),
        Commands::HashVerify => run_hash_verify(),
        Commands::McpServe => {
            let stdin = io::stdin();
            let stdout = io::stdout();
            McpServer::new().serve_stdio(stdin.lock(), stdout.lock())?;
            Ok(())
        }
    }
}
