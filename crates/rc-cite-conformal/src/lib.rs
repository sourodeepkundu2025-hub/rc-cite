#![forbid(unsafe_code)]
//! `rc-cite-conformal`: Split-Conformal Risk Control (Angelopoulos et al., ICLR 2024),
//! selective prediction Risk-Coverage / AURC / E-AURC metrics, paired bootstrap statistics,
//! 5-rep warm latency + RSS benchmarking, Track R (SciFact / FEVER) and Track S (`rc-cite-adv-2k`)
//! dataset loaders, and honest domain-shift auditing.

pub mod crc;
pub mod eval_datasets;
pub mod risk_coverage;
pub mod shift_audit;
pub mod stats;

pub use crc::{
    calibrate_crc, evaluate_crc_on_split, monte_carlo_exchangeability_audit, CalibrationSample,
    CrcCalibrationResult, CrcEvaluationResult, MonteCarloAlphaSummary, MonteCarloAuditReport,
};
pub use eval_datasets::{
    build_scifact_bm25_open_split, generate_rc_cite_adv_2k, load_fever_paper_dev,
    load_nli_scores_jsonl, load_scifact_split, DatasetFileDigest, EvalExample, FeverEvidenceMode,
    GroundTruthLabel, LoadedDataset, LoadedNliScores, NliPairRecord,
};
pub use risk_coverage::{
    compute_risk_coverage, CoverageAtAlpha, RiskCoveragePoint, RiskCoverageSummary,
};
pub use shift_audit::{
    audit_draft_response, run_shift_audit_slice, DraftAuditReport, ErrorTaxonomy, ShiftAlphaAudit,
    ShiftAuditReport, ShiftAuditSlice,
};
pub use stats::{
    benchmark_latency_5rep, holm_bonferroni_adjust, mcnemar_exact_test, paired_bootstrap,
    BootstrapResult, HolmBonferroniEntry, LatencySummary, McNemarResult, SplitMix64,
};
