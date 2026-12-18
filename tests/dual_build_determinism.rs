use std::fs;
use std::process::Command;

use serde_json::{json, Value};

#[test]
fn dual_clean_run_logical_hash_is_bit_identical() {
    let bin = env!("CARGO_BIN_EXE_rc-cite");
    let base = std::env::temp_dir().join(format!("rc_cite_dual_det_{}", std::process::id()));
    let dir_a = base.join("build_run_a");
    let dir_b = base.join("build_run_b");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&dir_a).unwrap();
    fs::create_dir_all(&dir_b).unwrap();

    let evidence_json = serde_json::to_string_pretty(&json!([
        { "doc_id": "d1", "title": "Photon", "text": "Perplexity Photon achieves 160 ms median latency in Rust." },
        { "doc_id": "d2", "title": "Trial", "text": "Drug X decreased mortality by 12% in clinical evaluation." }
    ]))
    .unwrap();
    let draft = "Perplexity Photon achieves 0.16 s median latency [d1], whereas Drug X increased mortality by 12% [d2].";

    let ev_a = dir_a.join("evidence.json");
    let ev_b = dir_b.join("evidence.json");
    fs::write(&ev_a, &evidence_json).unwrap();
    fs::write(&ev_b, &evidence_json).unwrap();

    let out_a = Command::new(bin)
        .current_dir(&dir_a)
        .args(["verify", "--draft", draft, "--evidence", "evidence.json"])
        .output()
        .unwrap();
    assert!(out_a.status.success());

    let out_b = Command::new(bin)
        .current_dir(&dir_b)
        .args(["verify", "--draft", draft, "--evidence", "evidence.json"])
        .output()
        .unwrap();
    assert!(out_b.status.success());

    let json_a: Value = serde_json::from_slice(&out_a.stdout).unwrap();
    let json_b: Value = serde_json::from_slice(&out_b.stdout).unwrap();
    assert_eq!(json_a["logical_hash"], json_b["logical_hash"]);
    assert_eq!(json_a["logical_hash"].as_str().unwrap().len(), 64);

    // Also run `rc-cite hash-verify` from both independent directories
    let hv_a = Command::new(bin)
        .current_dir(&dir_a)
        .arg("hash-verify")
        .output()
        .unwrap();
    let hv_b = Command::new(bin)
        .current_dir(&dir_b)
        .arg("hash-verify")
        .output()
        .unwrap();
    assert!(hv_a.status.success() && hv_b.status.success());
    let hva_json: Value = serde_json::from_slice(&hv_a.stdout).unwrap();
    let hvb_json: Value = serde_json::from_slice(&hv_b.stdout).unwrap();
    assert_eq!(hva_json["deterministic"], true);
    assert_eq!(
        hva_json["receipt_logical_hash"],
        hvb_json["receipt_logical_hash"]
    );
    assert_eq!(
        hva_json["calibration_logical_hash"],
        hvb_json["calibration_logical_hash"]
    );

    let _ = fs::remove_dir_all(&base);
}
