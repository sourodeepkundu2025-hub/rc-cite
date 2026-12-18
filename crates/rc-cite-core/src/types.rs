use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Explicit provenance tag for the verifier backend so offline deterministic runs
/// are never conflated with external neural checkpoints.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ModelBackend {
    #[default]
    DeterministicLocal,
    OnnxNeural {
        model_id: String,
    },
}

impl ModelBackend {
    pub fn as_tag(&self) -> &'static str {
        match self {
            Self::DeterministicLocal => "deterministic_local",
            Self::OnnxNeural { .. } => "onnx_neural",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Visibility {
    #[default]
    Public,
    Restricted,
}

/// A single grounding evidence passage or span from a retrieved document.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceSpan {
    pub doc_id: String,
    #[serde(default)]
    pub span_id: String,
    #[serde(default)]
    pub title: String,
    pub text: String,
    #[serde(default)]
    pub visibility: Visibility,
}

impl EvidenceSpan {
    pub fn new(
        doc_id: impl Into<String>,
        title: impl Into<String>,
        text: impl Into<String>,
    ) -> Self {
        let doc_id = doc_id.into();
        let span_id = format!("{doc_id}#0");
        Self {
            doc_id,
            span_id,
            title: title.into(),
            text: text.into(),
            visibility: Visibility::Public,
        }
    }

    pub fn with_span_id(mut self, span_id: impl Into<String>) -> Self {
        self.span_id = span_id.into();
        self
    }

    pub fn with_visibility(mut self, visibility: Visibility) -> Self {
        self.visibility = visibility;
        self
    }

    pub fn effective_id(&self) -> &str {
        if self.span_id.is_empty() {
            &self.doc_id
        } else {
            &self.span_id
        }
    }
}

/// Inline citation marker such as `[1]` or `[doc_42]` attached to a claim.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CitationBinding {
    pub raw_marker: String,
    pub target_id: String,
    pub byte_start: usize,
    pub byte_end: usize,
}

/// An atomic claim decomposed from a draft response with exact UTF-8 byte offsets.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AtomicClaim {
    pub claim_id: String,
    pub text: String,
    pub clean_text: String,
    pub byte_start: usize,
    pub byte_end: usize,
    pub citations: Vec<CitationBinding>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InvariantKind {
    NumericMismatch,
    UnitMismatch,
    InequalityViolation,
    NegationFlip,
    DirectionFlip,
    UngroundedNumeric,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VetoSeverity {
    HardVeto,
    SoftWarning,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InvariantFinding {
    pub kind: InvariantKind,
    pub severity: VetoSeverity,
    pub claim_fragment: String,
    pub evidence_fragment: String,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScoreBreakdown {
    pub bm25_span: f64,
    pub dense_cosine: f64,
    pub entailment_margin: f64,
    pub p_entail: f64,
    pub p_contradict: f64,
    pub p_neutral: f64,
    pub hybrid_score: f64,
    /// `None` represents `-infinity` when a D4/D5 hard veto or cross-evidence conflict
    /// forces rejection regardless of lexical/embedding similarity.
    pub effective_score: Option<f64>,
}

impl ScoreBreakdown {
    pub fn effective_score_f64(&self) -> f64 {
        self.effective_score.unwrap_or(f64::NEG_INFINITY)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Verdict {
    Supported {
        evidence_id: String,
        score: f64,
    },
    Unsupported {
        best_evidence_id: Option<String>,
        score: f64,
        reason: String,
    },
    Contradicted {
        evidence_id: String,
        score: f64,
        veto_reasons: Vec<InvariantFinding>,
    },
    Conflict {
        span_a: String,
        span_b: String,
        conflict_reason: String,
    },
}

impl Verdict {
    pub fn is_supported(&self) -> bool {
        matches!(self, Self::Supported { .. })
    }

    pub fn is_contradicted(&self) -> bool {
        matches!(self, Self::Contradicted { .. })
    }

    pub fn is_conflict(&self) -> bool {
        matches!(self, Self::Conflict { .. })
    }

    pub fn status_label(&self) -> &'static str {
        match self {
            Self::Supported { .. } => "supported",
            Self::Unsupported { .. } => "unsupported",
            Self::Contradicted { .. } => "contradicted",
            Self::Conflict { .. } => "conflict",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConflictPair {
    pub span_a: String,
    pub span_b: String,
    pub doc_a: String,
    pub doc_b: String,
    pub conflict_reason: String,
    pub topic_overlap: f64,
    pub findings: Vec<InvariantFinding>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClaimVerification {
    pub claim: AtomicClaim,
    pub best_evidence_id: Option<String>,
    pub best_evidence_sentence: Option<String>,
    pub scores: ScoreBreakdown,
    pub invariant_findings: Vec<InvariantFinding>,
    pub verdict: Verdict,
    pub accepted_under_threshold: bool,
    pub d4_d5_vetoed: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateConfig {
    pub omega_lex: f64,
    pub omega_vec: f64,
    pub omega_nli: f64,
    pub acceptance_threshold: f64,
    pub numeric_rel_tol: f64,
    pub strict_binary_iec_bytes: bool,
    pub strict_ungrounded_numeric: bool,
    pub enable_d4_d5_veto: bool,
    pub enable_conflict_detection: bool,
    pub conflict_min_relevance: f64,
    pub model_backend: ModelBackend,
}

impl Default for GateConfig {
    fn default() -> Self {
        Self {
            omega_lex: 0.35,
            omega_vec: 0.30,
            omega_nli: 0.35,
            acceptance_threshold: 0.42,
            numeric_rel_tol: 0.01,
            strict_binary_iec_bytes: true,
            strict_ungrounded_numeric: false,
            enable_d4_d5_veto: true,
            enable_conflict_detection: true,
            conflict_min_relevance: 0.22,
            model_backend: ModelBackend::DeterministicLocal,
        }
    }
}

impl GateConfig {
    /// Preset for Track R-Neural evaluation with real external ONNX NLI probabilities
    /// (`model_backend = "onnx_neural"`), weighting the neural entailment-contradiction margin
    /// alongside BM25 span and dense cosine alignment while preserving Scoped-D4/D5 hard vetoes.
    pub fn onnx_neural_default(model_id: impl Into<String>) -> Self {
        Self {
            omega_lex: 0.15,
            omega_vec: 0.10,
            omega_nli: 0.75,
            acceptance_threshold: 0.25,
            numeric_rel_tol: 0.01,
            strict_binary_iec_bytes: true,
            strict_ungrounded_numeric: false,
            enable_d4_d5_veto: true,
            enable_conflict_detection: true,
            conflict_min_relevance: 0.22,
            model_backend: ModelBackend::OnnxNeural {
                model_id: model_id.into(),
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateSummary {
    pub total_claims: usize,
    pub supported: usize,
    pub unsupported: usize,
    pub contradicted: usize,
    pub conflict: usize,
    pub abstention_rate: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateReceipt {
    pub protocol_version: String,
    pub model_backend: String,
    pub acceptance_threshold: f64,
    pub config_hash: String,
    pub claims: Vec<ClaimVerification>,
    pub conflicts: Vec<ConflictPair>,
    pub summary: GateSummary,
    pub logical_hash: String,
}

#[derive(Debug, Error)]
pub enum RcCiteError {
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error("evidence validation error: {0}")]
    InvalidEvidence(String),
    #[error("serialization error: {0}")]
    Serialization(#[from] serde_json::Error),
}
