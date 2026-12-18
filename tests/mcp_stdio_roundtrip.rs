use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::time::Instant;

use serde_json::{json, Value};

fn send_rpc(
    stdin: &mut impl Write,
    reader: &mut BufReader<impl std::io::Read>,
    payload: &Value,
) -> (Value, f64) {
    let t0 = Instant::now();
    let line = serde_json::to_string(payload).unwrap();
    writeln!(stdin, "{line}").unwrap();
    stdin.flush().unwrap();

    let mut resp_line = String::new();
    let n = reader.read_line(&mut resp_line).unwrap();
    assert!(n > 0, "MCP server closed stdout unexpectedly");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
    let parsed: Value = serde_json::from_str(resp_line.trim()).unwrap();
    (parsed, elapsed_ms)
}

#[test]
fn mcp_stdio_end_to_end_initialize_list_and_all_four_tools() {
    let bin = env!("CARGO_BIN_EXE_rc-cite");
    let mut child = Command::new(bin)
        .arg("mcp-serve")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn rc-cite mcp-serve");

    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let mut reader = BufReader::new(stdout);

    // 1. initialize
    let (init_resp, _) = send_rpc(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "clientInfo": { "name": "rc-cite-test", "version": "0.1.0" }
            }
        }),
    );
    assert_eq!(init_resp["jsonrpc"], "2.0");
    assert_eq!(init_resp["id"], 1);
    assert_eq!(init_resp["result"]["serverInfo"]["name"], "rc-cite-mcp");

    // 2. notifications/initialized (JSON-RPC notification -> must produce zero output!)
    writeln!(
        stdin,
        "{}",
        json!({"jsonrpc": "2.0", "method": "notifications/initialized"})
    )
    .unwrap();
    stdin.flush().unwrap();

    // 3. tools/list
    let (list_resp, _) = send_rpc(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list",
            "params": {}
        }),
    );
    let tools = list_resp["result"]["tools"].as_array().unwrap();
    let tool_names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
    assert_eq!(
        tool_names,
        vec![
            "cite_verify_claims",
            "cite_check_conflicts",
            "cite_calibrate_conformal",
            "cite_audit_response",
        ]
    );
    for t in tools {
        assert_eq!(t["annotations"]["readOnlyHint"], true);
    }

    let mut call_latencies_ms = Vec::new();

    // 4a. tools/call -> cite_verify_claims
    let (verify_resp, dt1) = send_rpc(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0",
            "id": 3,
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
        }),
    );
    call_latencies_ms.push(dt1);
    let v_struct = &verify_resp["result"]["structuredContent"];
    assert_eq!(v_struct["summary"]["supported"], 1);
    assert_eq!(v_struct["summary"]["contradicted"], 1);
    assert_eq!(v_struct["logical_hash"].as_str().unwrap().len(), 64);

    // 4b. tools/call -> cite_check_conflicts
    let (conflict_resp, dt2) = send_rpc(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "cite_check_conflicts",
                "arguments": {
                    "claim": "Photon p95 latency is 160 ms under load.",
                    "evidence": [
                        { "doc_id": "a", "title": "A", "text": "Photon p95 latency is 160 ms under load." },
                        { "doc_id": "b", "title": "B", "text": "Photon p95 latency is 310 ms under load." }
                    ]
                }
            }
        }),
    );
    call_latencies_ms.push(dt2);
    assert_eq!(
        conflict_resp["result"]["structuredContent"]["conflict_count"],
        1
    );

    // 4c. tools/call -> cite_calibrate_conformal
    let cal_samples: Vec<Value> = (0..60)
        .map(|i| {
            let sup = i % 2 == 0;
            json!({
                "id": format!("cal_{i}"),
                "score": if sup { 0.70 + (i as f64) * 0.004 } else { 0.20 + (i as f64) * 0.005 },
                "is_supported": sup,
                "vetoed": false,
                "conflict": false
            })
        })
        .collect();
    let (cal_resp, dt3) = send_rpc(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "cite_calibrate_conformal",
                "arguments": {
                    "samples": cal_samples,
                    "alphas": [0.05, 0.10]
                }
            }
        }),
    );
    call_latencies_ms.push(dt3);
    assert_eq!(cal_resp["result"]["structuredContent"]["n_cal"], 60);
    assert_eq!(
        cal_resp["result"]["structuredContent"]["calibrations"]
            .as_array()
            .unwrap()
            .len(),
        2
    );

    // 4d. tools/call -> cite_audit_response
    let (audit_resp, dt4) = send_rpc(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "cite_audit_response",
                "arguments": {
                    "draft": "Annual revenue reached EUR 120 million [f1].",
                    "evidence": [
                        { "doc_id": "f1", "title": "Filing", "text": "Annual revenue reached USD 120 million." }
                    ]
                }
            }
        }),
    );
    call_latencies_ms.push(dt4);
    assert_eq!(
        audit_resp["result"]["structuredContent"]["invariant_breakdown"]["unit_mismatch"],
        1
    );
    assert_eq!(
        audit_resp["result"]["structuredContent"]["audit_logical_hash"]
            .as_str()
            .unwrap()
            .len(),
        64
    );

    // 5. Unknown tool returns JSON-RPC -32601
    let (err_resp, _) = send_rpc(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": { "name": "nonexistent_tool", "arguments": {} }
        }),
    );
    assert_eq!(err_resp["error"]["code"], -32601);

    // Close stdin cleanly and verify exit 0
    drop(stdin);
    let status = child.wait().unwrap();
    assert!(status.success(), "rc-cite mcp-serve exited with {status}");

    // Warm MCP round-trip sanity check (note debug test binary may be slower than release, so assert reasonable bound)
    let min_ms = call_latencies_ms
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    assert!(
        min_ms < 250.0,
        "unexpectedly slow MCP stdio roundtrip: {call_latencies_ms:?}"
    );
}
