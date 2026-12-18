#![forbid(unsafe_code)]
//! `rc-cite-mcp`: Native JSON-RPC 2.0 stdio Model Context Protocol (MCP) server
//! exposing four strictly typed, read-only citation faithfulness and conformal risk tools:
//! - `cite_verify_claims`
//! - `cite_check_conflicts`
//! - `cite_calibrate_conformal`
//! - `cite_audit_response`

pub mod protocol;
pub mod tools;

pub use protocol::McpServer;
pub use tools::{tool_definitions, ToolCallOutcome};
