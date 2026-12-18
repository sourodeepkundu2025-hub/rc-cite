#![forbid(unsafe_code)]
//! `rc-cite` CLI: citation verification, conformal risk calibration, honest shift auditing,
//! full Track R & Track S `/autoresearch` `H1..H4` runner, dual-build hash verification,
//! and native JSON-RPC 2.0 stdio MCP server (`rc-cite mcp-serve`).

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use serde::{Deserialize, Serialize};
use serde_json::json;

use rc_cite_conformal::risk_coverage::compute_aurc_scalar;
use rc_cite_conformal::shift_audit::finalize_shift_audit_report;
use rc_cite_conformal::{
    audit_draft_response, benchmark_latency_5rep, build_scifact_bm25_open_split, calibrate_crc,
    compute_risk_coverage, evaluate_crc_on_split, generate_rc_cite_adv_2k, holm_bonferroni_adjust,
    load_fever_paper_dev, load_nli_scores_jsonl, load_scifact_split, mcnemar_exact_test,
    monte_carlo_exchangeability_audit, paired_bootstrap, run_shift_audit_slice, BootstrapResult,
    CalibrationSample, CrcCalibrationResult, CrcEvaluationResult, FeverEvidenceMode,
    GroundTruthLabel, LatencySummary, LoadedDataset, LoadedNliScores, MonteCarloAuditReport,
    SplitMix64,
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
    /// Execute full Track R (SciFact + FEVER shift), Track S (rc-cite-adv-2k), and optional Track R-Neural H1..H5 evaluation.
    Eval {
        /// Directory containing official AllenAI SciFact corpus.jsonl, claims_train.jsonl, claims_dev.jsonl
        #[arg(long)]
        scifact_dir: Option<PathBuf>,
        /// Path to official FEVER paper_dev.jsonl for out-of-domain shift audit
        #[arg(long)]
        fever_path: Option<PathBuf>,
        /// Optional Track R-Neural ONNX NLI train scores JSONL (e.g. nli_scifact_train.jsonl)
        #[arg(long)]
        nli_train_jsonl: Option<PathBuf>,
        /// Optional Track R-Neural ONNX NLI dev scores JSONL (e.g. nli_scifact_dev.jsonl)
        #[arg(long)]
        nli_dev_jsonl: Option<PathBuf>,
        /// Provenance tag for Track R-Neural backend
        #[arg(long, default_value = "onnx_nli_neural")]
        model_backend: String,
        /// Exact HuggingFace/ONNX model identifier for Track R-Neural provenance
        #[arg(long, default_value = "Xenova/nli-deberta-v3-xsmall")]
        nli_model_id: String,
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

#[derive(Debug, Clone)]
struct NeuralEvalRow {
    id: String,
    label: GroundTruthLabel,
    b0_score: f64,
    b0_accepted: bool,
    nli_only_score: f64,
    nli_only_accepted: bool,
    nli_only_contradicted: bool,
    hybrid_no_veto_score: f64,
    hybrid_no_veto_accepted: bool,
    hybrid_no_veto_contradicted: bool,
    hybrid_nli_score: f64,
    hybrid_nli_vetoed: bool,
    hybrid_nli_conflict: bool,
    hybrid_nli_contradicted: bool,
    hybrid_nli_accepted_default: bool,
}

fn evaluate_neural_dataset(
    dataset: &LoadedDataset,
    nli: &LoadedNliScores,
    cfg_neural: &GateConfig,
) -> Vec<NeuralEvalRow> {
    let mut cfg_no_veto = cfg_neural.clone();
    cfg_no_veto.enable_d4_d5_veto = false;
    cfg_no_veto.enable_conflict_detection = false;

    let engine = GateEngine::new(cfg_neural.clone()).with_idf(dataset.corpus_idf.clone());
    let engine_no_veto = GateEngine::new(cfg_no_veto).with_idf(dataset.corpus_idf.clone());

    dataset
        .examples
        .iter()
        .map(|ex| {
            let (b0_score, _, _, b0_accepted) = score_b0_claim(&ex.claim, &ex.evidence, 0.4);
            let doc_ids: Vec<String> = ex.evidence.iter().map(|e| e.doc_id.clone()).collect();
            let doc_map = nli.doc_map_for_claim(&ex.id, &doc_ids);

            // `neural_nli_only`: pure ONNX NLI margin (p_entail - p_contradict) choosing best doc,
            // zero D4/D5 veto, zero conflict abstention, zero CRC.
            let mut best_margin = f64::NEG_INFINITY;
            let mut best_p_contra = 0.0f64;
            let mut best_p_entail = 0.0f64;
            for did in &doc_ids {
                if let Some(ext) = doc_map.get(did) {
                    let m = (ext.p_entail - ext.p_contradict).clamp(-1.0, 1.0);
                    if m > best_margin {
                        best_margin = m;
                        best_p_contra = ext.p_contradict;
                        best_p_entail = ext.p_entail;
                    }
                }
            }
            if !best_margin.is_finite() {
                best_margin = 0.0;
            }
            let nli_only_accepted = best_margin > 0.0;
            let nli_only_contradicted = best_p_contra > 0.5 && best_p_contra > best_p_entail;

            let atomic = AtomicClaim {
                claim_id: ex.id.clone(),
                text: ex.claim.clone(),
                clean_text: ex.claim.clone(),
                byte_start: 0,
                byte_end: ex.claim.len(),
                citations: Vec::new(),
            };
            let (nv, _) = engine_no_veto.verify_claim_with_doc_nli(
                &atomic,
                &ex.evidence,
                None,
                Some(&doc_map),
            );
            let (full, _) =
                engine.verify_claim_with_doc_nli(&atomic, &ex.evidence, None, Some(&doc_map));

            // Single-engine traceability: read Verdict::Contradicted directly from GateEngine!
            NeuralEvalRow {
                id: ex.id.clone(),
                label: ex.label,
                b0_score,
                b0_accepted,
                nli_only_score: round6(best_margin),
                nli_only_accepted,
                nli_only_contradicted,
                hybrid_no_veto_score: nv.scores.hybrid_score,
                hybrid_no_veto_accepted: nv.accepted_under_threshold,
                hybrid_no_veto_contradicted: nv.verdict.is_contradicted(),
                hybrid_nli_score: full.scores.hybrid_score,
                hybrid_nli_vetoed: full.d4_d5_vetoed,
                hybrid_nli_conflict: full.verdict.is_conflict(),
                hybrid_nli_contradicted: full.verdict.is_contradicted(),
                hybrid_nli_accepted_default: full.accepted_under_threshold,
            }
        })
        .collect()
}

fn compute_neural_cls(rows: &[NeuralEvalRow], mode: &str) -> ClassificationStats {
    let n_total = rows.len();
    let n_sup = rows.iter().filter(|r| r.label.is_supported()).count();
    let n_not = n_total - n_sup;
    let mut accepted = 0usize;
    let mut false_cites = 0usize;
    let mut sup_rejected = 0usize;
    let mut con_tp = 0usize;
    let mut con_fp = 0usize;
    let mut con_fn = 0usize;

    for r in rows {
        let (acc, pred_con) = match mode {
            "b0" => (r.b0_accepted, false),
            "nli_only" => (r.nli_only_accepted, r.nli_only_contradicted),
            "hybrid_no_veto" => (r.hybrid_no_veto_accepted, r.hybrid_no_veto_contradicted),
            _ => (r.hybrid_nli_accepted_default, r.hybrid_nli_contradicted),
        };
        if acc {
            accepted += 1;
            if !r.label.is_supported() {
                false_cites += 1;
            }
        } else if r.label.is_supported() {
            sup_rejected += 1;
        }
        match (pred_con, r.label.is_contradicts()) {
            (true, true) => con_tp += 1,
            (true, false) => con_fp += 1,
            (false, true) => con_fn += 1,
            (false, false) => {}
        }
    }

    let (con_p, con_r, con_f1) = prf1(con_tp, con_fp, con_fn);
    ClassificationStats {
        n_total,
        n_supported: n_sup,
        n_not_supported: n_not,
        false_citation_rate: round6(if n_total == 0 {
            0.0
        } else {
            false_cites as f64 / n_total as f64
        }),
        wrong_citation_prevention_rate: round6(if n_not == 0 {
            1.0
        } else {
            (n_not - false_cites) as f64 / n_not as f64
        }),
        supported_false_rejection_rate: round6(if n_sup == 0 {
            0.0
        } else {
            sup_rejected as f64 / n_sup as f64
        }),
        coverage: round6(if n_total == 0 {
            0.0
        } else {
            accepted as f64 / n_total as f64
        }),
        contradicts_precision: round6(con_p),
        contradicts_recall: round6(con_r),
        contradicts_f1: round6(con_f1),
        conflict_precision: 0.0,
        conflict_recall: 0.0,
        conflict_f1: 0.0,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_neural_mode_summary(
    mode_name: &str,
    train_ds: &LoadedDataset,
    dev_ds: &LoadedDataset,
    nli_train: &LoadedNliScores,
    nli_dev: &LoadedNliScores,
    cfg_neural: &GateConfig,
    alphas: &[f64],
    cal_size: usize,
    dev_mc_cal_size: usize,
    mc_splits: usize,
    mc_seed: u64,
    bootstrap_resamples: usize,
    bootstrap_seed: u64,
) -> (
    serde_json::Value,
    BootstrapResult,
    MonteCarloAuditReport,
    MonteCarloAuditReport,
    LatencySummary,
) {
    let train_rows = evaluate_neural_dataset(train_ds, nli_train, cfg_neural);
    let dev_rows = evaluate_neural_dataset(dev_ds, nli_dev, cfg_neural);

    // Strictly disjoint calibration split from claims_train (seed 42)
    let mut cal_idx: Vec<usize> = (0..train_rows.len()).collect();
    SplitMix64::new(mc_seed).shuffle(&mut cal_idx);
    let cal_rows: Vec<NeuralEvalRow> = cal_idx[..cal_size.min(train_rows.len())]
        .iter()
        .map(|&i| train_rows[i].clone())
        .collect();

    let to_b0 = |rs: &[NeuralEvalRow]| -> Vec<CalibrationSample> {
        rs.iter()
            .map(|r| CalibrationSample {
                id: r.id.clone(),
                score: r.b0_score,
                is_supported: r.label.is_supported(),
                vetoed: false,
                conflict: false,
            })
            .collect()
    };
    let to_nli_only = |rs: &[NeuralEvalRow]| -> Vec<CalibrationSample> {
        rs.iter()
            .map(|r| CalibrationSample {
                id: r.id.clone(),
                score: r.nli_only_score,
                is_supported: r.label.is_supported(),
                vetoed: false,
                conflict: false,
            })
            .collect()
    };
    let to_hybrid_nv = |rs: &[NeuralEvalRow]| -> Vec<CalibrationSample> {
        rs.iter()
            .map(|r| CalibrationSample {
                id: r.id.clone(),
                score: r.hybrid_no_veto_score,
                is_supported: r.label.is_supported(),
                vetoed: false,
                conflict: false,
            })
            .collect()
    };
    let to_full = |rs: &[NeuralEvalRow]| -> Vec<CalibrationSample> {
        rs.iter()
            .map(|r| CalibrationSample {
                id: r.id.clone(),
                score: r.hybrid_nli_score,
                is_supported: r.label.is_supported(),
                vetoed: r.hybrid_nli_vetoed,
                conflict: r.hybrid_nli_conflict,
            })
            .collect()
    };

    let cal_b0 = to_b0(&cal_rows);
    let cal_nli = to_nli_only(&cal_rows);
    let cal_hnv = to_hybrid_nv(&cal_rows);
    let cal_full = to_full(&cal_rows);

    let dev_b0 = to_b0(&dev_rows);
    let dev_nli = to_nli_only(&dev_rows);
    let dev_hnv = to_hybrid_nv(&dev_rows);
    let dev_full = to_full(&dev_rows);

    let dev_b0_rc = compute_risk_coverage(&dev_b0, alphas);
    let dev_nli_rc = compute_risk_coverage(&dev_nli, alphas);
    let dev_hnv_rc = compute_risk_coverage(&dev_hnv, alphas);
    let dev_full_rc = compute_risk_coverage(&dev_full, alphas);

    let dev_b0_cls = compute_neural_cls(&dev_rows, "b0");
    let dev_nli_cls = compute_neural_cls(&dev_rows, "nli_only");
    let dev_hnv_cls = compute_neural_cls(&dev_rows, "hybrid_no_veto");
    let dev_full_cls = compute_neural_cls(&dev_rows, "full");

    let mut crc_dev = Vec::new();
    let mut cal_b0_05: Option<CrcCalibrationResult> = None;
    let mut cal_nli_05: Option<CrcCalibrationResult> = None;
    let mut cal_hnv_05: Option<CrcCalibrationResult> = None;
    let mut cal_full_05: Option<CrcCalibrationResult> = None;
    let mut cal_b0_10: Option<CrcCalibrationResult> = None;
    let mut cal_nli_10: Option<CrcCalibrationResult> = None;
    let mut cal_full_10: Option<CrcCalibrationResult> = None;

    for &alpha in alphas {
        let c_b0 = calibrate_crc(&cal_b0, alpha);
        let e_b0 = evaluate_crc_on_split(&dev_b0, &c_b0);
        let c_nli = calibrate_crc(&cal_nli, alpha);
        let e_nli = evaluate_crc_on_split(&dev_nli, &c_nli);
        let c_hnv = calibrate_crc(&cal_hnv, alpha);
        let e_hnv = evaluate_crc_on_split(&dev_hnv, &c_hnv);
        let c_full = calibrate_crc(&cal_full, alpha);
        let e_full = evaluate_crc_on_split(&dev_full, &c_full);

        if (alpha - 0.05).abs() < 1e-9 {
            cal_b0_05 = Some(c_b0.clone());
            cal_nli_05 = Some(c_nli.clone());
            cal_hnv_05 = Some(c_hnv.clone());
            cal_full_05 = Some(c_full.clone());
        } else if (alpha - 0.10).abs() < 1e-9 {
            cal_b0_10 = Some(c_b0.clone());
            cal_nli_10 = Some(c_nli.clone());
            cal_full_10 = Some(c_full.clone());
        }

        crc_dev.push(json!({
            "alpha": alpha,
            "b0_cal": c_b0,
            "b0_dev_eval": e_b0,
            "neural_nli_only_cal": c_nli,
            "neural_nli_only_dev_eval": e_nli,
            "neural_hybrid_no_veto_cal": c_hnv,
            "neural_hybrid_no_veto_dev_eval": e_hnv,
            "rc_cite_neural_crc_cal": c_full,
            "rc_cite_neural_crc_dev_eval": e_full,
        }));
    }

    // (a) Strictly uncontaminated held-out Monte Carlo exchangeability verification inside blind claims_dev ONLY
    // (zero claims_train overlap -> 100% independent of Scoped-D4/D5 rule engineering; M=200 splits, n_cal=150/n_test=150, ddof=1).
    let mc_dev_b0 =
        monte_carlo_exchangeability_audit(&dev_b0, alphas, mc_splits, dev_mc_cal_size, mc_seed);
    let mc_dev_nli =
        monte_carlo_exchangeability_audit(&dev_nli, alphas, mc_splits, dev_mc_cal_size, mc_seed);
    let mc_dev_hnv =
        monte_carlo_exchangeability_audit(&dev_hnv, alphas, mc_splits, dev_mc_cal_size, mc_seed);
    let mc_dev_full =
        monte_carlo_exchangeability_audit(&dev_full, alphas, mc_splits, dev_mc_cal_size, mc_seed);

    // (b) Pooled train+dev M=200 Monte Carlo check (explicitly caveated for 72.95% claims_train overlap)
    let mut pool_b0 = to_b0(&train_rows);
    pool_b0.extend(dev_b0.iter().cloned());
    let mut pool_nli = to_nli_only(&train_rows);
    pool_nli.extend(dev_nli.iter().cloned());
    let mut pool_hnv = to_hybrid_nv(&train_rows);
    pool_hnv.extend(dev_hnv.iter().cloned());
    let mut pool_full = to_full(&train_rows);
    pool_full.extend(dev_full.iter().cloned());

    let mc_pool_b0 =
        monte_carlo_exchangeability_audit(&pool_b0, alphas, mc_splits, cal_size, mc_seed);
    let mc_pool_nli =
        monte_carlo_exchangeability_audit(&pool_nli, alphas, mc_splits, cal_size, mc_seed);
    let mc_pool_hnv =
        monte_carlo_exchangeability_audit(&pool_hnv, alphas, mc_splits, cal_size, mc_seed);
    let mc_pool_full =
        monte_carlo_exchangeability_audit(&pool_full, alphas, mc_splits, cal_size, mc_seed);

    // Paired binary acceptance vectors on blind claims_dev under calibrated Split-CRC thresholds
    let acc_b0_05: Vec<bool> = dev_b0
        .iter()
        .map(|s| cal_b0_05.as_ref().is_some_and(|c| c.accepts(s)))
        .collect();
    let acc_nli_05: Vec<bool> = dev_nli
        .iter()
        .map(|s| cal_nli_05.as_ref().is_some_and(|c| c.accepts(s)))
        .collect();
    let acc_hnv_05: Vec<bool> = dev_hnv
        .iter()
        .map(|s| cal_hnv_05.as_ref().is_some_and(|c| c.accepts(s)))
        .collect();
    let acc_full_05: Vec<bool> = dev_full
        .iter()
        .map(|s| cal_full_05.as_ref().is_some_and(|c| c.accepts(s)))
        .collect();

    let acc_b0_10: Vec<bool> = dev_b0
        .iter()
        .map(|s| cal_b0_10.as_ref().is_some_and(|c| c.accepts(s)))
        .collect();
    let acc_nli_10: Vec<bool> = dev_nli
        .iter()
        .map(|s| cal_nli_10.as_ref().is_some_and(|c| c.accepts(s)))
        .collect();
    let acc_full_10: Vec<bool> = dev_full
        .iter()
        .map(|s| cal_full_10.as_ref().is_some_and(|c| c.accepts(s)))
        .collect();

    // Paired bootstraps (B = 10,000, seed 42)
    let boot_full_vs_b0 = paired_bootstrap(
        dev_rows.len(),
        bootstrap_resamples,
        bootstrap_seed,
        "neural_rc_cite_aurc_vs_b0",
        |idxs| {
            (
                compute_aurc_scalar(&dev_full, idxs),
                compute_aurc_scalar(&dev_b0, idxs),
            )
        },
    );
    let boot_nli_vs_b0 = paired_bootstrap(
        dev_rows.len(),
        bootstrap_resamples,
        bootstrap_seed,
        "neural_nli_only_aurc_vs_b0",
        |idxs| {
            (
                compute_aurc_scalar(&dev_nli, idxs),
                compute_aurc_scalar(&dev_b0, idxs),
            )
        },
    );
    let boot_hnv_vs_b0 = paired_bootstrap(
        dev_rows.len(),
        bootstrap_resamples,
        bootstrap_seed,
        "neural_hybrid_no_veto_aurc_vs_b0",
        |idxs| {
            (
                compute_aurc_scalar(&dev_hnv, idxs),
                compute_aurc_scalar(&dev_b0, idxs),
            )
        },
    );
    let boot_full_vs_nli = paired_bootstrap(
        dev_rows.len(),
        bootstrap_resamples,
        bootstrap_seed,
        "neural_rc_cite_aurc_vs_nli_only",
        |idxs| {
            (
                compute_aurc_scalar(&dev_full, idxs),
                compute_aurc_scalar(&dev_nli, idxs),
            )
        },
    );
    let boot_full_vs_hnv = paired_bootstrap(
        dev_rows.len(),
        bootstrap_resamples,
        bootstrap_seed,
        "neural_rc_cite_aurc_vs_hybrid_no_veto",
        |idxs| {
            (
                compute_aurc_scalar(&dev_full, idxs),
                compute_aurc_scalar(&dev_hnv, idxs),
            )
        },
    );
    let boot_con_f1 = paired_bootstrap(
        dev_rows.len(),
        bootstrap_resamples,
        bootstrap_seed,
        "neural_contradicts_f1_vs_b0",
        |idxs| {
            let mut tp = 0usize;
            let mut fp = 0usize;
            let mut fn_ = 0usize;
            for &i in idxs {
                let r = &dev_rows[i];
                match (r.hybrid_nli_contradicted, r.label.is_contradicts()) {
                    (true, true) => tp += 1,
                    (true, false) => fp += 1,
                    (false, true) => fn_ += 1,
                    (false, false) => {}
                }
            }
            (prf1(tp, fp, fn_).2, 0.0)
        },
    );
    let boot_nli_con_f1 = paired_bootstrap(
        dev_rows.len(),
        bootstrap_resamples,
        bootstrap_seed,
        "neural_nli_only_contradicts_f1_vs_b0",
        |idxs| {
            let mut tp = 0usize;
            let mut fp = 0usize;
            let mut fn_ = 0usize;
            for &i in idxs {
                let r = &dev_rows[i];
                match (r.nli_only_contradicted, r.label.is_contradicts()) {
                    (true, true) => tp += 1,
                    (true, false) => fp += 1,
                    (false, true) => fn_ += 1,
                    (false, false) => {}
                }
            }
            (prf1(tp, fp, fn_).2, 0.0)
        },
    );

    let boot_cov05_vs_b0 = paired_bootstrap(
        dev_rows.len(),
        bootstrap_resamples,
        bootstrap_seed,
        "neural_rc_cite_cov_at_005_vs_b0",
        |idxs| {
            let c = idxs.iter().filter(|&&i| acc_full_05[i]).count() as f64 / idxs.len() as f64;
            let b = idxs.iter().filter(|&&i| acc_b0_05[i]).count() as f64 / idxs.len() as f64;
            (c, b)
        },
    );
    let boot_cov05_vs_nli = paired_bootstrap(
        dev_rows.len(),
        bootstrap_resamples,
        bootstrap_seed,
        "neural_rc_cite_cov_at_005_vs_nli_only",
        |idxs| {
            let c = idxs.iter().filter(|&&i| acc_full_05[i]).count() as f64 / idxs.len() as f64;
            let b = idxs.iter().filter(|&&i| acc_nli_05[i]).count() as f64 / idxs.len() as f64;
            (c, b)
        },
    );
    let boot_cov05_vs_hnv = paired_bootstrap(
        dev_rows.len(),
        bootstrap_resamples,
        bootstrap_seed,
        "neural_rc_cite_cov_at_005_vs_hybrid_no_veto",
        |idxs| {
            let c = idxs.iter().filter(|&&i| acc_full_05[i]).count() as f64 / idxs.len() as f64;
            let b = idxs.iter().filter(|&&i| acc_hnv_05[i]).count() as f64 / idxs.len() as f64;
            (c, b)
        },
    );
    let boot_cov10_vs_b0 = paired_bootstrap(
        dev_rows.len(),
        bootstrap_resamples,
        bootstrap_seed,
        "neural_rc_cite_cov_at_010_vs_b0",
        |idxs| {
            let c = idxs.iter().filter(|&&i| acc_full_10[i]).count() as f64 / idxs.len() as f64;
            let b = idxs.iter().filter(|&&i| acc_b0_10[i]).count() as f64 / idxs.len() as f64;
            (c, b)
        },
    );
    let boot_cov10_vs_nli = paired_bootstrap(
        dev_rows.len(),
        bootstrap_resamples,
        bootstrap_seed,
        "neural_rc_cite_cov_at_010_vs_nli_only",
        |idxs| {
            let c = idxs.iter().filter(|&&i| acc_full_10[i]).count() as f64 / idxs.len() as f64;
            let b = idxs.iter().filter(|&&i| acc_nli_10[i]).count() as f64 / idxs.len() as f64;
            (c, b)
        },
    );

    let sup_dev_indices: Vec<usize> = dev_rows
        .iter()
        .enumerate()
        .filter(|(_, r)| r.label.is_supported())
        .map(|(i, _)| i)
        .collect();
    let boot_sup_veto_rate = paired_bootstrap(
        sup_dev_indices.len(),
        bootstrap_resamples,
        bootstrap_seed,
        "neural_clean_supports_direct_veto_rate_vs_no_veto",
        |idxs| {
            let v = idxs
                .iter()
                .filter(|&&k| dev_rows[sup_dev_indices[k]].hybrid_nli_vetoed)
                .count() as f64
                / idxs.len().max(1) as f64;
            (v, 0.0)
        },
    );

    // Exact two-sided McNemar binomial tests on blind claims_dev
    let mcn_cov05_b0 = mcnemar_exact_test("cov_at_005_rc_cite_vs_b0", &acc_full_05, &acc_b0_05);
    let mcn_cov05_nli =
        mcnemar_exact_test("cov_at_005_rc_cite_vs_nli_only", &acc_full_05, &acc_nli_05);
    let mcn_cov05_hnv = mcnemar_exact_test(
        "cov_at_005_rc_cite_vs_hybrid_no_veto",
        &acc_full_05,
        &acc_hnv_05,
    );
    let mcn_cov10_b0 = mcnemar_exact_test("cov_at_010_rc_cite_vs_b0", &acc_full_10, &acc_b0_10);
    let mcn_cov10_nli =
        mcnemar_exact_test("cov_at_010_rc_cite_vs_nli_only", &acc_full_10, &acc_nli_10);

    // Holm-Bonferroni multiplicity adjustment across the mode's statistical test family
    let hb_family = holm_bonferroni_adjust(&[
        (
            "rc_cite_neural_aurc_vs_b0",
            boot_full_vs_b0.p_value_two_sided,
        ),
        (
            "neural_nli_only_aurc_vs_b0",
            boot_nli_vs_b0.p_value_two_sided,
        ),
        (
            "neural_hybrid_no_veto_aurc_vs_b0",
            boot_hnv_vs_b0.p_value_two_sided,
        ),
        (
            "rc_cite_neural_aurc_vs_nli_only",
            boot_full_vs_nli.p_value_two_sided,
        ),
        (
            "rc_cite_neural_aurc_vs_hybrid_no_veto",
            boot_full_vs_hnv.p_value_two_sided,
        ),
        ("neural_contradicts_f1_vs_b0", boot_con_f1.p_value_two_sided),
        (
            "neural_nli_only_contradicts_f1_vs_b0",
            boot_nli_con_f1.p_value_two_sided,
        ),
        (
            "mcnemar_cov_at_005_rc_cite_vs_b0",
            mcn_cov05_b0.p_value_exact_two_sided,
        ),
        (
            "mcnemar_cov_at_005_rc_cite_vs_nli_only",
            mcn_cov05_nli.p_value_exact_two_sided,
        ),
        (
            "mcnemar_cov_at_005_rc_cite_vs_hybrid_no_veto",
            mcn_cov05_hnv.p_value_exact_two_sided,
        ),
        (
            "mcnemar_cov_at_010_rc_cite_vs_b0",
            mcn_cov10_b0.p_value_exact_two_sided,
        ),
        (
            "mcnemar_cov_at_010_rc_cite_vs_nli_only",
            mcn_cov10_nli.p_value_exact_two_sided,
        ),
    ]);

    // 5-rep warm latency of Rust hybrid + Scoped-D4/D5 verification over precomputed NLI maps
    let engine = GateEngine::new(cfg_neural.clone()).with_idf(dev_ds.corpus_idf.clone());
    let atomics: Vec<AtomicClaim> = dev_ds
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
    let doc_maps: Vec<_> = dev_ds
        .examples
        .iter()
        .map(|ex| {
            let doc_ids: Vec<String> = ex.evidence.iter().map(|e| e.doc_id.clone()).collect();
            nli_dev.doc_map_for_claim(&ex.id, &doc_ids)
        })
        .collect();
    let latency = benchmark_latency_5rep(dev_ds.examples.len(), |i| {
        let _ = engine.verify_claim_with_doc_nli(
            &atomics[i],
            &dev_ds.examples[i].evidence,
            None,
            Some(&doc_maps[i]),
        );
    });

    // Count exact Scoped-D4/D5 direct vetoes and confusion-matrix delta on blind dev
    let d4_d5_vetoes_dev = dev_rows.iter().filter(|r| r.hybrid_nli_vetoed).count();
    let d4_d5_sup_vetoes_dev = dev_rows
        .iter()
        .filter(|r| r.hybrid_nli_vetoed && r.label.is_supported())
        .count();
    let d4_d5_nei_vetoes_dev = dev_rows
        .iter()
        .filter(|r| r.hybrid_nli_vetoed && r.label == GroundTruthLabel::NotEnoughInfo)
        .count();
    let d4_d5_con_vetoes_dev = dev_rows
        .iter()
        .filter(|r| r.hybrid_nli_vetoed && r.label.is_contradicts())
        .count();

    let summary = json!({
        "mode_name": mode_name,
        "evidence_mode": dev_ds.evidence_mode,
        "n_train": train_rows.len(),
        "n_cal": cal_rows.len(),
        "n_dev": dev_rows.len(),
        "scoped_d4_d5_dev_vetoes_total": d4_d5_vetoes_dev,
        "scoped_d4_d5_dev_supports_vetoes": d4_d5_sup_vetoes_dev,
        "scoped_d4_d5_dev_nei_vetoes": d4_d5_nei_vetoes_dev,
        "scoped_d4_d5_dev_contradicts_vetoes": d4_d5_con_vetoes_dev,
        "systems_on_claims_dev": {
            "baseline_b0": {
                "classification": dev_b0_cls,
                "risk_coverage": dev_b0_rc,
            },
            "neural_nli_only": {
                "classification": dev_nli_cls,
                "risk_coverage": dev_nli_rc,
            },
            "neural_hybrid_no_veto": {
                "classification": dev_hnv_cls,
                "risk_coverage": dev_hnv_rc,
            },
            "neural_nli_scoped_d4_d5": {
                "classification": dev_full_cls,
                "risk_coverage": dev_full_rc,
            },
        },
        "crc_train_to_dev": crc_dev,
        "monte_carlo_uncontaminated_dev_200_splits": {
            "pool_disclosure": "Strictly blind held-out claims_dev only (n=300; zero claims_train rule-engineering overlap; M=200 splits; n_cal=150/n_test=150; ddof=1 sample SD).",
            "baseline_b0": mc_dev_b0,
            "neural_nli_only": mc_dev_nli,
            "neural_hybrid_no_veto": mc_dev_hnv,
            "rc_cite_neural_crc": mc_dev_full,
        },
        "monte_carlo_pooled_200_splits": {
            "pool_disclosure": "Pools claims_train (809, 72.95%, used for Scoped-D4/D5 rule engineering) + claims_dev (300, 27.05%); M=200 splits; n_cal=400/n_test=709; ddof=1 sample SD. See monte_carlo_uncontaminated_dev_200_splits for strictly blind held-out exchangeability.",
            "baseline_b0": mc_pool_b0,
            "neural_nli_only": mc_pool_nli,
            "neural_hybrid_no_veto": mc_pool_hnv,
            "rc_cite_neural_crc": mc_pool_full,
        },
        "paired_bootstrap": {
            "rc_cite_neural_aurc_vs_b0": boot_full_vs_b0,
            "neural_nli_only_aurc_vs_b0": boot_nli_vs_b0,
            "neural_hybrid_no_veto_aurc_vs_b0": boot_hnv_vs_b0,
            "rc_cite_neural_aurc_vs_nli_only": boot_full_vs_nli,
            "rc_cite_neural_aurc_vs_hybrid_no_veto": boot_full_vs_hnv,
            "neural_contradicts_f1_vs_b0": boot_con_f1,
            "neural_nli_only_contradicts_f1_vs_b0": boot_nli_con_f1,
            "rc_cite_neural_cov_at_005_vs_b0": boot_cov05_vs_b0,
            "rc_cite_neural_cov_at_005_vs_nli_only": boot_cov05_vs_nli,
            "rc_cite_neural_cov_at_005_vs_hybrid_no_veto": boot_cov05_vs_hnv,
            "rc_cite_neural_cov_at_010_vs_b0": boot_cov10_vs_b0,
            "rc_cite_neural_cov_at_010_vs_nli_only": boot_cov10_vs_nli,
            "clean_supports_direct_veto_rate_vs_no_veto": boot_sup_veto_rate,
        },
        "mcnemar_exact_tests": {
            "cov_at_005_rc_cite_vs_b0": mcn_cov05_b0,
            "cov_at_005_rc_cite_vs_nli_only": mcn_cov05_nli,
            "cov_at_005_rc_cite_vs_hybrid_no_veto": mcn_cov05_hnv,
            "cov_at_010_rc_cite_vs_b0": mcn_cov10_b0,
            "cov_at_010_rc_cite_vs_nli_only": mcn_cov10_nli,
        },
        "holm_bonferroni_family": hb_family,
        "rust_verification_latency_5rep_warm_dev": latency,
        "latency_note": "Measures Rust verification, Scoped-D4/D5, conflict detection, and score fusion over pre-scored Xenova/nli-deberta-v3-xsmall (onnx/model_quantized.onnx) probabilities; excludes offline ONNX transformer inference time.",
    });

    (summary, boot_full_vs_b0, mc_dev_full, mc_dev_b0, latency)
}

#[derive(Debug, Deserialize, Default)]
struct ProtocolFile {
    #[serde(default)]
    hybrid_verifier_local: Option<ProtocolLocalWeights>,
    #[serde(default)]
    hybrid_verifier_neural: Option<ProtocolNeuralWeights>,
    #[serde(default)]
    conformal_risk_control: Option<ProtocolCrc>,
    #[serde(default)]
    statistics: Option<ProtocolStats>,
}

#[derive(Debug, Deserialize)]
struct ProtocolLocalWeights {
    weight_bm25_span: Option<f64>,
    weight_dense_cosine: Option<f64>,
    weight_entailment_margin: Option<f64>,
    acceptance_threshold: Option<f64>,
    numeric_relative_tolerance: Option<f64>,
    strict_binary_iec_bytes: Option<bool>,
    conflict_min_span_relevance: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct ProtocolNeuralWeights {
    weight_bm25_span: Option<f64>,
    weight_dense_cosine: Option<f64>,
    weight_entailment_margin: Option<f64>,
    acceptance_threshold: Option<f64>,
    numeric_relative_tolerance: Option<f64>,
    strict_binary_iec_bytes: Option<bool>,
    conflict_min_span_relevance: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct ProtocolCrc {
    alphas: Option<Vec<f64>>,
    scifact_calibration_size: Option<usize>,
    uncontaminated_dev_cal_size: Option<usize>,
    monte_carlo_splits: Option<usize>,
    monte_carlo_seed: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct ProtocolStats {
    bootstrap_resamples: Option<usize>,
    bootstrap_seed: Option<u64>,
}

fn benchmark_live_mcp_stdio_5rep() -> Result<LatencySummary> {
    let exe = std::env::current_exe().context("failed locating rc-cite executable")?;
    let mut child = Command::new(exe)
        .arg("mcp-serve")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .context("failed spawning rc-cite mcp-serve for latency receipt")?;

    let mut stdin = child
        .stdin
        .take()
        .context("missing stdin pipe on mcp-serve")?;
    let stdout = child
        .stdout
        .take()
        .context("missing stdout pipe on mcp-serve")?;
    let mut reader = BufReader::new(stdout);

    let init_req = serde_json::to_string(&json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2024-11-05",
            "clientInfo": { "name": "rc-cite-eval-bench", "version": "0.3.0" }
        }
    }))?;
    writeln!(stdin, "{init_req}")?;
    stdin.flush()?;
    let mut line = String::new();
    let n_init = reader.read_line(&mut line)?;
    anyhow::ensure!(n_init > 0, "mcp-serve closed stdout on initialize");

    let verify_req = serde_json::to_string(&json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "cite_verify_claims",
            "arguments": {
                "draft": "Photon achieves 0.16 s median latency [d1], whereas Drug X increased mortality by 12% [d2].",
                "evidence": [
                    { "doc_id": "d1", "title": "Photon", "text": "Photon achieves 160 ms median latency in Rust." },
                    { "doc_id": "d2", "title": "Drug X", "text": "Drug X decreased mortality by 12% in clinical trials." }
                ]
            }
        }
    }))?;

    let n_items = 50usize;
    let summary = benchmark_latency_5rep(n_items, |_| {
        let _t = Instant::now();
        let _ = writeln!(stdin, "{verify_req}");
        let _ = stdin.flush();
        line.clear();
        let _ = reader.read_line(&mut line);
    });

    drop(stdin);
    let _ = child.wait();
    Ok(summary)
}

#[allow(clippy::too_many_arguments)]
fn run_eval_command(
    scifact_dir: Option<PathBuf>,
    fever_path: Option<PathBuf>,
    nli_train_jsonl: Option<PathBuf>,
    nli_dev_jsonl: Option<PathBuf>,
    neural_backend_tag: String,
    nli_model_id: String,
    out_dir: PathBuf,
    protocol: Option<PathBuf>,
) -> Result<()> {
    fs::create_dir_all(&out_dir)
        .with_context(|| format!("failed creating output dir {}", out_dir.display()))?;

    let proto: ProtocolFile = if let Some(ref proto_path) = protocol {
        let raw = fs::read_to_string(proto_path)
            .with_context(|| format!("failed reading protocol {}", proto_path.display()))?;
        serde_json::from_str(&raw)
            .with_context(|| format!("failed parsing protocol JSON {}", proto_path.display()))?
    } else {
        ProtocolFile::default()
    };

    let alphas: Vec<f64> = proto
        .conformal_risk_control
        .as_ref()
        .and_then(|c| c.alphas.clone())
        .unwrap_or_else(|| vec![0.02, 0.05, 0.10]);
    let cal_size: usize = proto
        .conformal_risk_control
        .as_ref()
        .and_then(|c| c.scifact_calibration_size)
        .unwrap_or(400);
    let dev_mc_cal_size: usize = proto
        .conformal_risk_control
        .as_ref()
        .and_then(|c| c.uncontaminated_dev_cal_size)
        .unwrap_or(150);
    let mc_splits: usize = proto
        .conformal_risk_control
        .as_ref()
        .and_then(|c| c.monte_carlo_splits)
        .unwrap_or(200);
    let mc_seed: u64 = proto
        .conformal_risk_control
        .as_ref()
        .and_then(|c| c.monte_carlo_seed)
        .unwrap_or(42);
    let bootstrap_resamples: usize = proto
        .statistics
        .as_ref()
        .and_then(|s| s.bootstrap_resamples)
        .unwrap_or(10_000);
    let bootstrap_seed: u64 = proto
        .statistics
        .as_ref()
        .and_then(|s| s.bootstrap_seed)
        .unwrap_or(42);

    let mut cfg = GateConfig::default();
    if let Some(ref loc) = proto.hybrid_verifier_local {
        if let Some(v) = loc.weight_bm25_span {
            cfg.omega_lex = v;
        }
        if let Some(v) = loc.weight_dense_cosine {
            cfg.omega_vec = v;
        }
        if let Some(v) = loc.weight_entailment_margin {
            cfg.omega_nli = v;
        }
        if let Some(v) = loc.acceptance_threshold {
            cfg.acceptance_threshold = v;
        }
        if let Some(v) = loc.numeric_relative_tolerance {
            cfg.numeric_rel_tol = v;
        }
        if let Some(v) = loc.strict_binary_iec_bytes {
            cfg.strict_binary_iec_bytes = v;
        }
        if let Some(v) = loc.conflict_min_span_relevance {
            cfg.conflict_min_relevance = v;
        }
    }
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
        bootstrap_resamples,
        bootstrap_seed,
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
        bootstrap_resamples,
        bootstrap_seed,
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
    let adv_aurc_boot = paired_bootstrap(
        adv_rows.len(),
        bootstrap_resamples,
        bootstrap_seed,
        "track_s_aurc",
        |idxs| {
            (
                compute_aurc_scalar(&adv_full_samples, idxs),
                compute_aurc_scalar(&adv_b0_samples, idxs),
            )
        },
    );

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
        monte_carlo_exchangeability_audit(&adv_full_samples, &alphas, mc_splits, 800, mc_seed);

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
        "monte_carlo_crc_200_splits": adv_mc,
        "latency_5rep_warm": adv_latency,
    });

    // 2. Track R (Real Public SciFact + FEVER Domain Shift) + optional Track R-Neural when paths are provided
    let mut track_r_report_opt: Option<serde_json::Value> = None;
    let mut track_r_neural_report_opt: Option<serde_json::Value> = None;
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
        SplitMix64::new(mc_seed).shuffle(&mut cal_indices);
        let cal_rows: Vec<EvalRow> = cal_indices[..cal_size.min(train_rows.len())]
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
        let mut cal_local_full_05: Option<CrcCalibrationResult> = None;
        let mut cal_local_b0_05: Option<CrcCalibrationResult> = None;
        let mut cal_local_full_10: Option<CrcCalibrationResult> = None;
        let mut cal_local_b0_10: Option<CrcCalibrationResult> = None;
        for &alpha in &alphas {
            let cal_full: CrcCalibrationResult = calibrate_crc(&cal_full_samples, alpha);
            let eval_full: CrcEvaluationResult =
                evaluate_crc_on_split(&dev_full_samples, &cal_full);
            let cal_b0: CrcCalibrationResult = calibrate_crc(&cal_b0_samples, alpha);
            let eval_b0: CrcEvaluationResult = evaluate_crc_on_split(&dev_b0_samples, &cal_b0);
            if (alpha - 0.05).abs() < 1e-9 {
                cal_local_full_05 = Some(cal_full.clone());
                cal_local_b0_05 = Some(cal_b0.clone());
            } else if (alpha - 0.10).abs() < 1e-9 {
                cal_local_full_10 = Some(cal_full.clone());
                cal_local_b0_10 = Some(cal_b0.clone());
            }
            crc_dev_results.push(json!({
                "alpha": alpha,
                "rc_cite_cal": cal_full,
                "rc_cite_dev_eval": eval_full,
                "b0_cal": cal_b0,
                "b0_dev_eval": eval_b0,
            }));
        }

        // (a) Strictly uncontaminated held-out M=200 Monte Carlo splits inside blind claims_dev ONLY (n_cal=150/n_test=150)
        let mc_dev_full = monte_carlo_exchangeability_audit(
            &dev_full_samples,
            &alphas,
            mc_splits,
            dev_mc_cal_size,
            mc_seed,
        );
        let mc_dev_b0 = monte_carlo_exchangeability_audit(
            &dev_b0_samples,
            &alphas,
            mc_splits,
            dev_mc_cal_size,
            mc_seed,
        );

        // (b) Pooled M=200 Monte Carlo check over train+dev (explicitly disclosing 72.95% claims_train overlap)
        let mut sf_pool_full = rows_to_full_samples(&train_rows);
        sf_pool_full.extend(dev_full_samples.iter().cloned());
        let mut sf_pool_b0 = rows_to_b0_samples(&train_rows);
        sf_pool_b0.extend(dev_b0_samples.iter().cloned());

        let mc_full =
            monte_carlo_exchangeability_audit(&sf_pool_full, &alphas, mc_splits, cal_size, mc_seed);
        let mc_b0 =
            monte_carlo_exchangeability_audit(&sf_pool_b0, &alphas, mc_splits, cal_size, mc_seed);

        // Paired bootstrap (B=10,000, seed 42) + exact McNemar + Holm-Bonferroni on SciFact claims_dev (n=300)
        let h2_aurc_boot: BootstrapResult = paired_bootstrap(
            dev_rows.len(),
            bootstrap_resamples,
            bootstrap_seed,
            "scifact_dev_aurc_vs_b0",
            |idxs| {
                (
                    compute_aurc_scalar(&dev_full_samples, idxs),
                    compute_aurc_scalar(&dev_b0_samples, idxs),
                )
            },
        );

        let h1_scifact_contradicts_boot = paired_bootstrap(
            dev_rows.len(),
            bootstrap_resamples,
            bootstrap_seed,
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

        let local_acc_full_05: Vec<bool> = dev_full_samples
            .iter()
            .map(|s| cal_local_full_05.as_ref().is_some_and(|c| c.accepts(s)))
            .collect();
        let local_acc_b0_05: Vec<bool> = dev_b0_samples
            .iter()
            .map(|s| cal_local_b0_05.as_ref().is_some_and(|c| c.accepts(s)))
            .collect();
        let local_acc_full_10: Vec<bool> = dev_full_samples
            .iter()
            .map(|s| cal_local_full_10.as_ref().is_some_and(|c| c.accepts(s)))
            .collect();
        let local_acc_b0_10: Vec<bool> = dev_b0_samples
            .iter()
            .map(|s| cal_local_b0_10.as_ref().is_some_and(|c| c.accepts(s)))
            .collect();

        let local_cov05_boot = paired_bootstrap(
            dev_rows.len(),
            bootstrap_resamples,
            bootstrap_seed,
            "scifact_dev_local_cov_at_005_vs_b0",
            |idxs| {
                let c = idxs.iter().filter(|&&i| local_acc_full_05[i]).count() as f64
                    / idxs.len() as f64;
                let b =
                    idxs.iter().filter(|&&i| local_acc_b0_05[i]).count() as f64 / idxs.len() as f64;
                (c, b)
            },
        );
        let local_cov10_boot = paired_bootstrap(
            dev_rows.len(),
            bootstrap_resamples,
            bootstrap_seed,
            "scifact_dev_local_cov_at_010_vs_b0",
            |idxs| {
                let c = idxs.iter().filter(|&&i| local_acc_full_10[i]).count() as f64
                    / idxs.len() as f64;
                let b =
                    idxs.iter().filter(|&&i| local_acc_b0_10[i]).count() as f64 / idxs.len() as f64;
                (c, b)
            },
        );
        let local_sup_dev_indices: Vec<usize> = dev_rows
            .iter()
            .enumerate()
            .filter(|(_, r)| r.label.is_supported())
            .map(|(i, _)| i)
            .collect();
        let local_sup_veto_boot = paired_bootstrap(
            local_sup_dev_indices.len(),
            bootstrap_resamples,
            bootstrap_seed,
            "local_clean_supports_direct_veto_rate_vs_no_veto",
            |idxs| {
                let v = idxs
                    .iter()
                    .filter(|&&k| {
                        let r = &dev_rows[local_sup_dev_indices[k]];
                        r.hybrid_vetoed || r.hybrid_conflict
                    })
                    .count() as f64
                    / idxs.len().max(1) as f64;
                (v, 0.0)
            },
        );
        let local_sup_frr_delta_boot = paired_bootstrap(
            local_sup_dev_indices.len(),
            bootstrap_resamples,
            bootstrap_seed,
            "local_clean_supports_frr_delta_vs_no_veto",
            |idxs| {
                let full_rej = idxs
                    .iter()
                    .filter(|&&k| !dev_rows[local_sup_dev_indices[k]].hybrid_accepted_default)
                    .count() as f64
                    / idxs.len().max(1) as f64;
                let nv_rej = idxs
                    .iter()
                    .filter(|&&k| !dev_rows[local_sup_dev_indices[k]].no_veto_accepted)
                    .count() as f64
                    / idxs.len().max(1) as f64;
                (full_rej, nv_rej)
            },
        );

        let local_mcn_cov05 = mcnemar_exact_test(
            "local_cov_at_005_rc_cite_vs_b0",
            &local_acc_full_05,
            &local_acc_b0_05,
        );
        let local_mcn_cov10 = mcnemar_exact_test(
            "local_cov_at_010_rc_cite_vs_b0",
            &local_acc_full_10,
            &local_acc_b0_10,
        );

        let local_hb_family = holm_bonferroni_adjust(&[
            ("h2_aurc_vs_b0", h2_aurc_boot.p_value_two_sided),
            (
                "h1_contradicts_f1_vs_b0",
                h1_scifact_contradicts_boot.p_value_two_sided,
            ),
            (
                "mcnemar_local_cov_at_005_vs_b0",
                local_mcn_cov05.p_value_exact_two_sided,
            ),
            (
                "mcnemar_local_cov_at_010_vs_b0",
                local_mcn_cov10.p_value_exact_two_sided,
            ),
        ]);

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
        let cal_latency = benchmark_latency_5rep(alphas.len(), |i| {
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
            "monte_carlo_uncontaminated_dev_200_splits": {
                "pool_disclosure": "Strictly blind held-out claims_dev only (n=300; zero claims_train rule-engineering overlap; M=200 splits; n_cal=150/n_test=150; ddof=1 sample SD).",
                "rc_cite_full": mc_dev_full,
                "baseline_b0": mc_dev_b0,
            },
            "monte_carlo_pooled_200_splits": {
                "pool_disclosure": "Pools claims_train (809, 72.95%, used for Scoped-D4/D5 rule engineering) + claims_dev (300, 27.05%); M=200 splits; n_cal=400/n_test=709; ddof=1 sample SD.",
                "rc_cite_full": mc_full,
                "baseline_b0": mc_b0,
            },
            "paired_bootstrap": {
                "h2_aurc_vs_b0": h2_aurc_boot,
                "h1_contradicts_f1_vs_b0": h1_scifact_contradicts_boot,
                "local_cov_at_005_vs_b0": local_cov05_boot,
                "local_cov_at_010_vs_b0": local_cov10_boot,
                "local_clean_supports_direct_veto_rate_vs_no_veto": local_sup_veto_boot,
                "local_clean_supports_frr_delta_vs_no_veto": local_sup_frr_delta_boot,
                "h1_supports_false_rejection_delta_vs_no_veto": round6(h1_supports_frr_delta),
            },
            "mcnemar_exact_tests": {
                "local_cov_at_005_vs_b0": local_mcn_cov05,
                "local_cov_at_010_vs_b0": local_mcn_cov10,
            },
            "holm_bonferroni_family": local_hb_family,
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

        // H3: Split-Conformal Risk Control finite-sample empirical risk <= alpha across M=200 uncontaminated held-out SciFact dev splits
        let h3_all_within = mc_dev_full
            .results
            .iter()
            .all(|r| r.guarantee_holds_in_expectation);
        let h3_cov_at_05_full = mc_dev_full
            .results
            .iter()
            .find(|r| (r.alpha - 0.05).abs() < 1e-6)
            .map(|r| r.mean_coverage)
            .unwrap_or(0.0);
        let h3_cov_at_05_b0 = mc_dev_b0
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
        let mc_summary_str = mc_dev_full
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
            title: "Split-Conformal Risk Control (CRC) holds empirical test risk <= alpha across M=200 uncontaminated SciFact dev splits with higher Coverage@alpha than B0".to_string(),
            dataset_track: "real_public".to_string(),
            model_backend: cfg.model_backend.as_tag().to_string(),
            status: h3_status.to_string(),
            primary_metric: "mean_coverage_at_alpha_0.05_uncontaminated_200_splits".to_string(),
            point_candidate: round6(h3_cov_at_05_full),
            point_baseline: round6(h3_cov_at_05_b0),
            delta: round6(h3_cov_at_05_full - h3_cov_at_05_b0),
            ci_95: None,
            p_value_two_sided: None,
            guardrail_passed: h3_all_within && h3_cal_ok,
            guardrail_detail: format!(
                "CRC calibration p95 = {:.4} ms (limit < 2.0 ms); M=200 uncontaminated dev splits (n_cal=150/n_test=150): {mc_summary_str}",
                cal_latency.p95_ms_median
            ),
            honest_notes: format!(
                "Zero claims_train rule-engineering overlap inside M=200 blind dev splits (ddof=1). B0 mean coverage@0.05 = {:.4} vs rc-cite {:.4}.",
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

        // H5a: Entity/Predicate-Scoped D4/D5 Invariant Veto (biomedical clean SUPPORTS FRR <= +2.0 pp + 100% Track S prevention)
        let h5a_train_sup_total = train_rows.iter().filter(|r| r.label.is_supported()).count();
        let h5a_train_sup_vetoed = train_rows
            .iter()
            .filter(|r| r.label.is_supported() && (r.hybrid_vetoed || r.hybrid_conflict))
            .count();
        let h5a_dev_sup_total = dev_rows.iter().filter(|r| r.label.is_supported()).count();
        let h5a_dev_sup_vetoed = dev_rows
            .iter()
            .filter(|r| r.label.is_supported() && (r.hybrid_vetoed || r.hybrid_conflict))
            .count();
        let h5a_dev_veto_frr = if h5a_dev_sup_total == 0 {
            0.0
        } else {
            h5a_dev_sup_vetoed as f64 / h5a_dev_sup_total as f64
        };
        let h5a_pass = h1_supports_frr_delta <= 0.02 + 1e-9
            && h1_adv_prevention_boot.point_candidate >= 0.999
            && adv_full_cls.supported_false_rejection_rate <= 1e-9;
        hypothesis_log.push(HypothesisEntry {
            hypothesis_id: "H5a".to_string(),
            title: "Entity/Predicate-Scoped D4/D5 cuts SciFact clean SUPPORTS false-rejection delta to <= +2.0 pp while preserving 100% Track S prevention".to_string(),
            dataset_track: "real_public+synthetic_stress".to_string(),
            model_backend: cfg.model_backend.as_tag().to_string(),
            status: if h5a_pass { "PASS" } else { "PARTIAL" }.to_string(),
            primary_metric: "scifact_dev_supports_frr_delta_vs_no_veto".to_string(),
            point_candidate: round6(h1_supports_frr_delta),
            point_baseline: 0.096775, // v0.1 measured baseline delta
            delta: round6(h1_supports_frr_delta - 0.096775),
            ci_95: None,
            p_value_two_sided: None,
            guardrail_passed: h5a_pass,
            guardrail_detail: format!(
                "SciFact dev SUPPORTS FRR delta = {:+.2} pp (direct vetoes {}/{} = {:.2}%; train vetoes {}/{} = {:.2}%); Track S 900-perturb prevention = {:.2}%, Track S clean FRR = {:.2}%",
                h1_supports_frr_delta * 100.0,
                h5a_dev_sup_vetoed,
                h5a_dev_sup_total,
                h5a_dev_veto_frr * 100.0,
                h5a_train_sup_vetoed,
                h5a_train_sup_total,
                if h5a_train_sup_total == 0 { 0.0 } else { 100.0 * h5a_train_sup_vetoed as f64 / h5a_train_sup_total as f64 },
                h1_adv_prevention_boot.point_candidate * 100.0,
                adv_full_cls.supported_false_rejection_rate * 100.0,
            ),
            honest_notes: format!(
                "Upgraded v0.1 D4/D5 (+9.68 pp biomedical FRR) with entity/predicate-scoped binding, biological identifier & ordinal guards, and research-gap filtering. SciFact CONTRADICTS precision = {:.4}, F1 = {:.4}.",
                dev_full_cls.contradicts_precision,
                dev_full_cls.contradicts_f1,
            ),
        });

        // H5b: Track R-Neural Real ONNX NLI + Scoped-D4/D5 + Split-CRC when NLI JSONL paths are provided
        if let (Some(ref nli_tr_p), Some(ref nli_dv_p)) = (&nli_train_jsonl, &nli_dev_jsonl) {
            let nli_train = load_nli_scores_jsonl(nli_tr_p)?;
            let nli_dev = load_nli_scores_jsonl(nli_dv_p)?;
            let mut cfg_neural = GateConfig::onnx_neural_default(&nli_model_id);
            if let Some(ref nw) = proto.hybrid_verifier_neural {
                if let Some(v) = nw.weight_bm25_span {
                    cfg_neural.omega_lex = v;
                }
                if let Some(v) = nw.weight_dense_cosine {
                    cfg_neural.omega_vec = v;
                }
                if let Some(v) = nw.weight_entailment_margin {
                    cfg_neural.omega_nli = v;
                }
                if let Some(v) = nw.acceptance_threshold {
                    cfg_neural.acceptance_threshold = v;
                }
                if let Some(v) = nw.numeric_relative_tolerance {
                    cfg_neural.numeric_rel_tol = v;
                }
                if let Some(v) = nw.strict_binary_iec_bytes {
                    cfg_neural.strict_binary_iec_bytes = v;
                }
                if let Some(v) = nw.conflict_min_span_relevance {
                    cfg_neural.conflict_min_relevance = v;
                }
            }
            let neural_cfg_hash = compute_config_hash(&cfg_neural)?;

            let (cited_summary, cited_aurc_boot, cited_mc_full, cited_mc_b0, cited_lat) =
                build_neural_mode_summary(
                    "cited_abstracts",
                    &sf_train,
                    &sf_dev,
                    &nli_train,
                    &nli_dev,
                    &cfg_neural,
                    &alphas,
                    cal_size,
                    dev_mc_cal_size,
                    mc_splits,
                    mc_seed,
                    bootstrap_resamples,
                    bootstrap_seed,
                );

            let open_train = build_scifact_bm25_open_split(&corpus_p, &sf_train, &nli_train)?;
            let open_dev = build_scifact_bm25_open_split(&corpus_p, &sf_dev, &nli_dev)?;
            let (open_summary, _, _, _, _) = build_neural_mode_summary(
                "bm25_top3_open_retrieval",
                &open_train,
                &open_dev,
                &nli_train,
                &nli_dev,
                &cfg_neural,
                &alphas,
                cal_size,
                dev_mc_cal_size,
                mc_splits,
                mc_seed,
                bootstrap_resamples,
                bootstrap_seed,
            );

            let n_all_within = cited_mc_full
                .results
                .iter()
                .all(|r| r.guarantee_holds_in_expectation);
            let n_cov05_full = cited_mc_full
                .results
                .iter()
                .find(|r| (r.alpha - 0.05).abs() < 1e-6)
                .map(|r| r.mean_coverage)
                .unwrap_or(0.0);
            let n_cov05_b0 = cited_mc_b0
                .results
                .iter()
                .find(|r| (r.alpha - 0.05).abs() < 1e-6)
                .map(|r| r.mean_coverage)
                .unwrap_or(0.0);

            let h5b_pass = cited_aurc_boot.delta < 0.0
                && cited_aurc_boot.ci_95_hi < 0.0
                && n_all_within
                && n_cov05_full > n_cov05_b0
                && cited_lat.p95_ms_median < 5.0;

            let mc_str = cited_mc_full
                .results
                .iter()
                .map(|r| {
                    format!(
                        "alpha={:.2}: risk={:.4}(cov={:.2}%)",
                        r.alpha,
                        r.mean_empirical_test_risk,
                        r.mean_coverage * 100.0
                    )
                })
                .collect::<Vec<_>>()
                .join("; ");

            hypothesis_log.push(HypothesisEntry {
                hypothesis_id: "H5b".to_string(),
                title: "Track R-Neural (Real ONNX DeBERTa-v3-xsmall NLI + Scoped-D4/D5 + Split-CRC) strictly lowers SciFact dev AURC vs B0 (95% CI < 0) while holding CRC risk <= alpha with large Coverage@alpha gains".to_string(),
                dataset_track: "real_public".to_string(),
                model_backend: neural_backend_tag.clone(),
                status: if h5b_pass { "PASS" } else if cited_aurc_boot.delta < 0.0 && n_all_within { "PARTIAL" } else { "NULL_PRESERVED" }.to_string(),
                primary_metric: "scifact_dev_neural_aurc_vs_b0 (lower is better)".to_string(),
                point_candidate: cited_aurc_boot.point_candidate,
                point_baseline: cited_aurc_boot.point_baseline,
                delta: cited_aurc_boot.delta,
                ci_95: Some([cited_aurc_boot.ci_95_lo, cited_aurc_boot.ci_95_hi]),
                p_value_two_sided: Some(cited_aurc_boot.p_value_two_sided),
                guardrail_passed: n_all_within && cited_lat.p95_ms_median < 5.0,
                guardrail_detail: format!(
                    "Uncontaminated dev M=200 CRC: {mc_str}; B0 cov@0.05={:.2}% -> rc_cite_neural_crc={:.2}% (+{:.2} pp); Rust gate p95={:.4} ms (<5.0 ms)",
                    n_cov05_b0 * 100.0,
                    n_cov05_full * 100.0,
                    (n_cov05_full - n_cov05_b0) * 100.0,
                    cited_lat.p95_ms_median
                ),
                honest_notes: format!(
                    "Real ONNX NLI model: {nli_model_id} (onnx/model_quantized.onnx; upstream cross-encoder/nli-deberta-v3-xsmall trained on SNLI+MNLI; zero SciFact/FEVER train leakage); scored {} train pairs and {} dev pairs.",
                    nli_train.total_pairs, nli_dev.total_pairs
                ),
            });

            track_r_neural_report_opt = Some(json!({
                "protocol_version": PROTOCOL_VERSION,
                "git_sha": git_sha,
                "config_hash": neural_cfg_hash,
                "model_backend": neural_backend_tag,
                "nli_model_id": nli_model_id,
                "onnx_provenance": {
                    "onnx_weights_file": "onnx/model_quantized.onnx",
                    "precision": "INT8 dynamic quantized ONNX Runtime (CPUExecutionProvider)",
                    "upstream_checkpoint": "cross-encoder/nli-deberta-v3-xsmall",
                    "upstream_training_corpora": "SNLI + MNLI (zero SciFact/FEVER train leakage)",
                    "scoring_script": "scripts/score_scifact_onnx_nli.py",
                },
                "dataset_name": "allenai_scifact_neural",
                "dataset_track": "real_public",
                "nli_source_files": [nli_train.digest, nli_dev.digest],
                "scifact_source_files": sf_dev.source_files,
                "nli_pairs_loaded": {
                    "train": nli_train.total_pairs,
                    "dev": nli_dev.total_pairs,
                },
                "cited_abstracts": cited_summary,
                "bm25_top3_open_retrieval": open_summary,
            }));
        }
    }

    // Write frozen baseline_receipt.json (accurately documenting score_b0_claim behavior)
    let baseline_receipt = json!({
        "protocol_version": PROTOCOL_VERSION,
        "git_sha": git_sha,
        "config_hash": cfg_hash,
        "model_backend": cfg.model_backend.as_tag(),
        "frozen_baseline_name": "evidence_gate_lab_b0",
        "b0_parameters": {
            "word_coverage_threshold": 0.4,
            "exact_quote_gate": false,
            "budget_truncation": false,
            "d4_d5_veto_enabled": false,
            "conflict_detection_enabled": false,
            "conformal_calibration_enabled": false,
            "notes": "Evaluates evidence-gate-lab lexical word-coverage scoring across full evidence spans without 120-word truncation so B0 is not hobbled on ~200-word SciFact abstracts.",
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
    let mcp_latency = benchmark_live_mcp_stdio_5rep()?;
    let mcp_latency_receipt = json!({
        "protocol_version": PROTOCOL_VERSION,
        "git_sha": git_sha,
        "model_backend": cfg.model_backend.as_tag(),
        "tool_name": "cite_verify_claims",
        "transport": "json_rpc_2_0_stdio_live_child_process",
        "latency_5rep_warm": mcp_latency,
    });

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

    if let Some(trn) = track_r_neural_report_opt {
        write_pretty_json(&out_dir.join("track_r_neural_report.json"), &trn)?;
        written_files.push((
            "track_r_neural_report.json".to_string(),
            out_dir.join("track_r_neural_report.json"),
        ));
    }

    write_pretty_json(&out_dir.join("shift_audit.json"), &shift_report)?;
    written_files.push((
        "shift_audit.json".to_string(),
        out_dir.join("shift_audit.json"),
    ));

    write_pretty_json(
        &out_dir.join("mcp_latency_receipt.json"),
        &mcp_latency_receipt,
    )?;
    written_files.push((
        "mcp_latency_receipt.json".to_string(),
        out_dir.join("mcp_latency_receipt.json"),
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
            nli_train_jsonl,
            nli_dev_jsonl,
            model_backend,
            nli_model_id,
            out_dir,
            protocol,
        } => run_eval_command(
            scifact_dir,
            fever_path,
            nli_train_jsonl,
            nli_dev_jsonl,
            model_backend,
            nli_model_id,
            out_dir,
            protocol,
        ),
        Commands::HashVerify => run_hash_verify(),
        Commands::McpServe => {
            let stdin = io::stdin();
            let stdout = io::stdout();
            McpServer::new().serve_stdio(stdin.lock(), stdout.lock())?;
            Ok(())
        }
    }
}
