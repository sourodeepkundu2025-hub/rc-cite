//! Strictly typed read-only MCP tool definitions and dispatch handlers.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use rc_cite_conformal::{
    audit_draft_response, calibrate_crc, compute_risk_coverage, CalibrationSample,
};
use rc_cite_core::text::sha256_hex;
use rc_cite_core::{
    detect_evidence_conflicts, EvidenceSpan, ExternalNliProbs, GateConfig, GateEngine,
};

#[derive(Debug, Clone, Serialize)]
pub struct ToolCallOutcome {
    pub structured: Value,
    pub text: String,
    pub is_error: bool,
}

/// JSON Schema definitions for all 4 read-only MCP tools exposed via `tools/list`.
pub fn tool_definitions() -> Value {
    let evidence_item_schema = json!({
        "type": "object",
        "required": ["doc_id", "text"],
        "properties": {
            "doc_id": { "type": "string" },
            "span_id": { "type": "string" },
            "title": { "type": "string" },
            "text": { "type": "string" },
            "visibility": { "type": "string", "enum": ["public", "restricted"] }
        }
    });

    let read_only_annotations = json!({
        "readOnlyHint": true,
        "destructiveHint": false,
        "idempotentHint": true,
        "openWorldHint": false
    });

    json!([
        {
            "name": "cite_verify_claims",
            "description": "Split draft text into atomic claims with exact UTF-8 byte spans, run deterministic D4/D5 numeric/unit/inequality/negation vetoes, hybrid lexical+dense+entailment scoring, cross-evidence conflict detection, and return a SHA-256 audit receipt.",
            "annotations": read_only_annotations,
            "inputSchema": {
                "type": "object",
                "required": ["draft", "evidence"],
                "properties": {
                    "draft": { "type": "string", "description": "Draft response text containing inline citations like [1] or [doc_id]." },
                    "evidence": { "type": "array", "items": evidence_item_schema },
                    "threshold": { "type": "number", "description": "Optional calibrated acceptance threshold lambda_hat." },
                    "enable_d4_d5_veto": { "type": "boolean", "default": true },
                    "enable_conflict_detection": { "type": "boolean", "default": true },
                    "numeric_rel_tol": { "type": "number", "default": 0.01 },
                    "nli_model_id": { "type": "string", "description": "Optional external ONNX NLI model identifier when supplying doc_nli probabilities." },
                    "doc_nli": {
                        "type": "object",
                        "description": "Optional per-doc_id external neural NLI probability distributions {p_entail, p_contradict, p_neutral}.",
                        "additionalProperties": {
                            "type": "object",
                            "required": ["p_entail", "p_contradict", "p_neutral"],
                            "properties": {
                                "p_entail": { "type": "number" },
                                "p_contradict": { "type": "number" },
                                "p_neutral": { "type": "number" }
                            }
                        }
                    }
                }
            }
        },
        {
            "name": "cite_check_conflicts",
            "description": "Pairwise scan evidence passages for cross-document numeric, unit, inequality, or negation/directional contradictions on shared predicates.",
            "annotations": read_only_annotations,
            "inputSchema": {
                "type": "object",
                "required": ["evidence"],
                "properties": {
                    "evidence": { "type": "array", "items": evidence_item_schema },
                    "claim": { "type": "string", "description": "Optional claim to focus pairwise conflict detection." },
                    "numeric_rel_tol": { "type": "number", "default": 0.01 }
                }
            }
        },
        {
            "name": "cite_calibrate_conformal",
            "description": "Calibrate exact Angelopoulos et al. (ICLR 2024) finite-sample Split-Conformal Risk Control thresholds lambda_hat(alpha) and compute Risk-Coverage AURC/E-AURC over labeled calibration samples.",
            "annotations": read_only_annotations,
            "inputSchema": {
                "type": "object",
                "required": ["samples"],
                "properties": {
                    "samples": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["id", "score", "is_supported"],
                            "properties": {
                                "id": { "type": "string" },
                                "score": { "type": "number" },
                                "is_supported": { "type": "boolean" },
                                "vetoed": { "type": "boolean", "default": false },
                                "conflict": { "type": "boolean", "default": false }
                            }
                        }
                    },
                    "alphas": {
                        "type": "array",
                        "items": { "type": "number" },
                        "default": [0.02, 0.05, 0.10]
                    }
                }
            }
        },
        {
            "name": "cite_audit_response",
            "description": "Produce an honest failure-mode citation audit listing ungrounded claims, D4/D5 invariant contradictions, dual-source conflicts, abstention rate, and SHA-256 audit receipt.",
            "annotations": read_only_annotations,
            "inputSchema": {
                "type": "object",
                "required": ["draft", "evidence"],
                "properties": {
                    "draft": { "type": "string" },
                    "evidence": { "type": "array", "items": evidence_item_schema },
                    "threshold": { "type": "number" }
                }
            }
        }
    ])
}

#[derive(Deserialize)]
struct VerifyArgs {
    draft: String,
    evidence: Vec<EvidenceSpan>,
    threshold: Option<f64>,
    enable_d4_d5_veto: Option<bool>,
    enable_conflict_detection: Option<bool>,
    numeric_rel_tol: Option<f64>,
    nli_model_id: Option<String>,
    doc_nli: Option<HashMap<String, ExternalNliProbs>>,
}

#[derive(Deserialize)]
struct ConflictArgs {
    evidence: Vec<EvidenceSpan>,
    claim: Option<String>,
    numeric_rel_tol: Option<f64>,
}

#[derive(Deserialize)]
struct CalibrateArgs {
    samples: Vec<CalibrationSample>,
    alphas: Option<Vec<f64>>,
}

#[derive(Deserialize)]
struct AuditArgs {
    draft: String,
    evidence: Vec<EvidenceSpan>,
    threshold: Option<f64>,
}

pub fn dispatch_tool(name: &str, arguments: Value) -> Result<ToolCallOutcome, String> {
    match name {
        "cite_verify_claims" => {
            let args: VerifyArgs = serde_json::from_value(arguments)
                .map_err(|e| format!("invalid arguments for cite_verify_claims: {e}"))?;
            let mut cfg = if args.doc_nli.is_some() {
                GateConfig::onnx_neural_default(
                    args.nli_model_id
                        .unwrap_or_else(|| "Xenova/nli-deberta-v3-xsmall".to_string()),
                )
            } else {
                GateConfig::default()
            };
            if let Some(t) = args.threshold {
                cfg.acceptance_threshold = t;
            }
            if let Some(v) = args.enable_d4_d5_veto {
                cfg.enable_d4_d5_veto = v;
            }
            if let Some(c) = args.enable_conflict_detection {
                cfg.enable_conflict_detection = c;
            }
            if let Some(tol) = args.numeric_rel_tol {
                cfg.numeric_rel_tol = tol;
            }
            let receipt = GateEngine::new(cfg)
                .evaluate_draft_with_doc_nli(&args.draft, &args.evidence, args.doc_nli.as_ref())
                .map_err(|e| format!("verification failed: {e}"))?;
            let structured =
                serde_json::to_value(&receipt).map_err(|e| format!("serialization failed: {e}"))?;
            let text = serde_json::to_string_pretty(&structured)
                .map_err(|e| format!("serialization failed: {e}"))?;
            Ok(ToolCallOutcome {
                structured,
                text,
                is_error: false,
            })
        }
        "cite_check_conflicts" => {
            let args: ConflictArgs = serde_json::from_value(arguments)
                .map_err(|e| format!("invalid arguments for cite_check_conflicts: {e}"))?;
            let mut cfg = GateConfig::default();
            if let Some(tol) = args.numeric_rel_tol {
                cfg.numeric_rel_tol = tol;
            }
            let conflicts = detect_evidence_conflicts(&args.evidence, args.claim.as_deref(), &cfg);
            let payload_bytes = serde_json::to_vec(&conflicts).unwrap_or_default();
            let logical_hash = sha256_hex(&payload_bytes);
            let structured = json!({
                "protocol_version": rc_cite_core::gate::PROTOCOL_VERSION,
                "model_backend": cfg.model_backend.as_tag(),
                "conflict_count": conflicts.len(),
                "conflicts": conflicts,
                "logical_hash": logical_hash
            });
            let text = serde_json::to_string_pretty(&structured)
                .map_err(|e| format!("serialization failed: {e}"))?;
            Ok(ToolCallOutcome {
                structured,
                text,
                is_error: false,
            })
        }
        "cite_calibrate_conformal" => {
            let args: CalibrateArgs = serde_json::from_value(arguments)
                .map_err(|e| format!("invalid arguments for cite_calibrate_conformal: {e}"))?;
            let alphas = args.alphas.unwrap_or_else(|| vec![0.02, 0.05, 0.10]);
            if alphas
                .iter()
                .any(|&a| !a.is_finite() || a <= 0.0 || a >= 1.0)
            {
                return Err("alphas must be strictly within (0, 1)".to_string());
            }
            let calibrations: Vec<_> = alphas
                .iter()
                .map(|&a| calibrate_crc(&args.samples, a))
                .collect();
            let risk_coverage = compute_risk_coverage(&args.samples, &alphas);
            let payload = json!({
                "calibrations": calibrations,
                "risk_coverage": risk_coverage,
            });
            let logical_hash = sha256_hex(&serde_json::to_vec(&payload).unwrap_or_default());
            let structured = json!({
                "protocol_version": rc_cite_core::gate::PROTOCOL_VERSION,
                "n_cal": args.samples.len(),
                "calibrations": payload["calibrations"],
                "risk_coverage": payload["risk_coverage"],
                "logical_hash": logical_hash
            });
            let text = serde_json::to_string_pretty(&structured)
                .map_err(|e| format!("serialization failed: {e}"))?;
            Ok(ToolCallOutcome {
                structured,
                text,
                is_error: false,
            })
        }
        "cite_audit_response" => {
            let args: AuditArgs = serde_json::from_value(arguments)
                .map_err(|e| format!("invalid arguments for cite_audit_response: {e}"))?;
            let mut cfg = GateConfig::default();
            if let Some(t) = args.threshold {
                cfg.acceptance_threshold = t;
            }
            let report = audit_draft_response(&args.draft, &args.evidence, cfg)
                .map_err(|e| format!("audit failed: {e}"))?;
            let structured =
                serde_json::to_value(&report).map_err(|e| format!("serialization failed: {e}"))?;
            let text = serde_json::to_string_pretty(&structured)
                .map_err(|e| format!("serialization failed: {e}"))?;
            Ok(ToolCallOutcome {
                structured,
                text,
                is_error: false,
            })
        }
        other => Err(format!("unknown tool: {other}")),
    }
}
