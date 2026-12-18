//! Zero-bloat native JSON-RPC 2.0 stdio transport for Model Context Protocol (MCP).

use std::io::{self, BufRead, Write};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::tools::{dispatch_tool, tool_definitions};

pub const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

#[derive(Debug, Deserialize)]
struct JsonRpcRequest {
    jsonrpc: String,
    #[serde(default)]
    id: Option<Value>,
    method: String,
    #[serde(default)]
    params: Value,
}

#[derive(Debug, Serialize)]
struct JsonRpcResponse {
    jsonrpc: &'static str,
    id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<JsonRpcError>,
}

#[derive(Debug, Serialize)]
struct JsonRpcError {
    code: i32,
    message: String,
}

impl JsonRpcResponse {
    fn ok(id: Value, result: Value) -> Self {
        Self {
            jsonrpc: "2.0",
            id,
            result: Some(result),
            error: None,
        }
    }

    fn err(id: Value, code: i32, message: impl Into<String>) -> Self {
        Self {
            jsonrpc: "2.0",
            id,
            result: None,
            error: Some(JsonRpcError {
                code,
                message: message.into(),
            }),
        }
    }
}

#[derive(Debug, Default, Clone)]
pub struct McpServer;

impl McpServer {
    pub fn new() -> Self {
        Self
    }

    /// Process a single newline-delimited JSON-RPC 2.0 request line.
    /// Returns `None` for notifications (messages without an `id`).
    pub fn handle_line(&self, line: &str) -> Option<String> {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return None;
        }

        let req: JsonRpcRequest = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(e) => {
                let resp = JsonRpcResponse::err(Value::Null, -32700, format!("Parse error: {e}"));
                return serde_json::to_string(&resp).ok();
            }
        };

        if req.jsonrpc != "2.0" {
            let id = req.id.unwrap_or(Value::Null);
            let resp = JsonRpcResponse::err(id, -32600, "Invalid Request: jsonrpc must be '2.0'");
            return serde_json::to_string(&resp).ok();
        }

        // JSON-RPC notifications have no `id` and expect no reply.
        let id = req.id?;

        let response = match req.method.as_str() {
            "initialize" => JsonRpcResponse::ok(
                id,
                json!({
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {
                        "tools": {
                            "listChanged": false
                        }
                    },
                    "serverInfo": {
                        "name": "rc-cite-mcp",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }),
            ),
            "ping" => JsonRpcResponse::ok(id, json!({})),
            "tools/list" => JsonRpcResponse::ok(
                id,
                json!({
                    "tools": tool_definitions()
                }),
            ),
            "tools/call" => {
                let name = req.params.get("name").and_then(Value::as_str);
                let arguments = req
                    .params
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| json!({}));

                match name {
                    None => JsonRpcResponse::err(id, -32602, "Invalid params: missing tool 'name'"),
                    Some(tool_name) => match dispatch_tool(tool_name, arguments) {
                        Ok(outcome) => JsonRpcResponse::ok(
                            id,
                            json!({
                                "content": [
                                    {
                                        "type": "text",
                                        "text": outcome.text
                                    }
                                ],
                                "structuredContent": outcome.structured,
                                "isError": outcome.is_error
                            }),
                        ),
                        Err(err_msg) => {
                            if err_msg.starts_with("unknown tool:") {
                                JsonRpcResponse::err(id, -32601, err_msg)
                            } else {
                                JsonRpcResponse::err(id, -32602, err_msg)
                            }
                        }
                    },
                }
            }
            other => JsonRpcResponse::err(id, -32601, format!("Method not found: {other}")),
        };

        serde_json::to_string(&response).ok()
    }

    /// Run blocking newline-delimited JSON-RPC 2.0 loop over `reader` and `writer` until EOF.
    pub fn serve_stdio<R: BufRead, W: Write>(
        &self,
        mut reader: R,
        mut writer: W,
    ) -> io::Result<()> {
        let mut line = String::new();
        loop {
            line.clear();
            let bytes = reader.read_line(&mut line)?;
            if bytes == 0 {
                break;
            }
            if let Some(reply) = self.handle_line(&line) {
                writeln!(writer, "{reply}")?;
                writer.flush()?;
            }
        }
        Ok(())
    }
}
