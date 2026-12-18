#![forbid(unsafe_code)]
//! `rc-cite-core`: Atomic claim splitting, deterministic D4/D5 invariant vetoes,
//! faithful `evidence-gate-lab` baseline (`B0`), hybrid lexical+dense+entailment
//! verification, multi-source conflict detection, and deterministic SHA-256 audit receipts.

pub mod baseline;
pub mod conflict;
pub mod gate;
pub mod invariants;
pub mod splitter;
pub mod text;
pub mod types;
pub mod verifier;

pub use baseline::{
    run_b0_gate, score_b0_claim, verify_b0_quotes, B0Config, B0GateOutput, B0QuoteResult,
    B0RetrievedDoc,
};
pub use conflict::{detect_claim_conflicts, detect_evidence_conflicts};
pub use gate::{evaluate_draft, verify_single_claim, GateEngine};
pub use invariants::{check_invariants, InvariantConfig};
pub use splitter::split_atomic_claims;
pub use types::{
    AtomicClaim, CitationBinding, ClaimVerification, ConflictPair, EvidenceSpan, GateConfig,
    GateReceipt, GateSummary, InvariantFinding, InvariantKind, ModelBackend, RcCiteError,
    ScoreBreakdown, Verdict, VetoSeverity, Visibility,
};
pub use verifier::{CorpusIdf, ExternalNliProbs, HybridVerifier, VerificationInput};
