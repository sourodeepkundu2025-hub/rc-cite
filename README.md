# `rc-cite` — Risk-Controlled Conformal Citation Faithfulness & Selective Abstention Engine

[![Rust](https://img.shields.io/badge/Rust-1.80%2B%20%7C%20forbid(unsafe__code)-orange.svg)](Cargo.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![MCP: JSON-RPC 2.0 Stdio](https://img.shields.io/badge/MCP-JSON--RPC%202.0%20Stdio-brightgreen.svg)](crates/rc-cite-mcp)

**`rc-cite`** is a pure-Rust (`#![forbid(unsafe_code)]`), deterministic citation faithfulness verification, multi-source conflict detection, and **Split-Conformal Risk Control (`CRC`)** selective abstention engine — built as the deeply engineered Rust successor to Sourodeep Kundu's public JavaScript showcase [`evidence-gate-lab`](https://github.com/sourodeepkundu2025-hub/evidence-gate-lab) and aligned with production inline-citation grounding systems such as Perplexity Sonar.

---

## Authentic Lineage: From `evidence-gate-lab` (`B0`) to `rc-cite`

`evidence-gate-lab` (`src/gate.mjs`) deliberately restricted itself to deterministic lexical word-coverage ranking (`minCoverage = 0.4`) and exact normalized quote verification, explicitly documenting: *"Word coverage is a lexical heuristic, not confidence. A verified quote proves provenance, not truth, relevance or entailment."*

`rc-cite` embeds a faithful Rust port of `evidence-gate-lab` as its **frozen baseline (`B0`)** (`crates/rc-cite-core/src/baseline.rs`) and systematically upgrades every layer:

| Pipeline Stage | `evidence-gate-lab` (Frozen Baseline `B0`) | `rc-cite` (Rust Successor) |
| :--- | :--- | :--- |
| **Claim Granularity** | Whole-passage extractive quote | **Atomic Claim Splitter** (`splitter.rs`) with exact UTF-8 byte spans & inline `[1]`/`[doc_id]` citation bindings |
| **Hard Invariants** | Exact normalized substring match only | **Deterministic D4/D5 Veto Engine** (`invariants/`): numeric tolerance (`K/M/B/T`, sci notation, ranges, ratios), dimensional unit conversion (time, SI/IEC bytes, length, mass, temp, currency, `%` vs `pp`), inequalities (`>`, `>=`, `<`, `<=`), directional trends, and negation/antonym scope |
| **Semantic Grounding** | Unique word overlap ratio | **Hybrid Verifier** (`verifier.rs`): BM25+ span alignment + 256-dim subword/char-ngram dense cosine + entailment-vs-contradiction margin + D4/D5 hard veto (+ opt-in `--features onnx` hook with explicit `model_backend` provenance) |
| **Source Disagreement** | Not modeled | **Cross-Evidence Conflict Detector** (`conflict.rs`): pairwise checks high-relevance spans across distinct documents and emits `Verdict::Conflict { span_a, span_b, conflict_reason }` + abstains |
| **Abstention Calibration** | Fixed `minCoverage = 0.4` | **Split-Conformal Risk Control (`CRC`)** (`rc-cite-conformal/src/crc.rs`): Angelopoulos et al. (ICLR 2024) finite-sample $\hat{\lambda}(\alpha)$ guaranteeing $\mathbb{E}[\text{FalseCite}] \le \alpha$ + exact tie-invariant **AURC / E-AURC** |
| **Agent Integration** | Browser / Node CLI | **Rust Library + CLI + Native JSON-RPC 2.0 Stdio MCP Server** (`rc-cite mcp-serve`) exposing 4 read-only tools (`0.69 ms p95` round-trip) |

---

## Architecture & Workspace Layout

```text
rc-cite/
├── Cargo.toml                           # Workspace manifest (edition = "2021", MSRV 1.80)
├── configs/
│   └── crc_scifact_protocol.json        # Pre-registered H1..H4 protocol & tolerances
├── crates/
│   ├── rc-cite-core/                    # #![forbid(unsafe_code)] splitter, D4/D5, B0, verifier, conflict, gate
│   ├── rc-cite-conformal/               # #![forbid(unsafe_code)] Split-CRC, AURC/E-AURC, bootstrap, shift audit, loaders
│   ├── rc-cite-mcp/                     # #![forbid(unsafe_code)] JSON-RPC 2.0 stdio MCP server (4 read-only tools)
│   └── rc-cite-cli/                     # `rc-cite verify | calibrate | audit | eval | hash-verify | mcp-serve`
├── tests/
│   ├── d4_d5_invariants.rs              # Unit/numeric/inequality/negation hard-veto regression (>0.90 cosine vetoed)
│   ├── conformal_guarantee.rs           # 200-split Monte Carlo finite-sample CRC risk <= alpha & shift violation tests
│   ├── conflict_detection.rs            # Dual-source numeric/directional/currency conflict abstention tests
│   ├── mcp_stdio_roundtrip.rs           # Live `rc-cite mcp-serve` JSON-RPC 2.0 end-to-end integration test
│   └── dual_build_determinism.rs        # Independent-directory SHA-256 `logical_hash` equality check
├── results/                             # Frozen receipts, H1..H4 log, Track R/S reports, shift audit, SHA256SUMS.json
└── docs/BENCHMARKS.md                   # Complete measured tables, ablation analysis, and honest limitations
```

### Core Mathematical Formulations

1. **D4/D5 Hard Veto Override:**
   For atomic claim $c$ and aligned evidence span $e$, structured invariant predicates $\mathcal{I}(c), \mathcal{I}(e)$ check canonicalized numeric values, dimensional units (`160 ms == 0.16 s`, `2048 KiB == 2 MiB`, `25 °C == 77 °F`, `USD != EUR`, `MiB != MB`, `% != pp`), inequalities (`62%` entails `> 50%`, contradicts `< 50%`), directional trends (`increased` vs `decreased`), and clause-scoped negation/antonym flips. Any `HardVeto` clamps effective acceptance score to $-\infty$ (`effective_score = null` in JSON), capping the verdict at `Contradicted` (or `Unsupported`) **even when dense cosine similarity exceeds `0.90`**.
2. **Hybrid Verifier Score:**
   $$s_{\text{hyb}}(c, e) = \omega_{\text{lex}} \cdot s_{\text{bm25-span}}(c, e) + \omega_{\text{vec}} \cdot \cos(\mathbf{v}_c, \mathbf{v}_e) + \omega_{\text{nli}} \cdot \big(P(\text{entail} \mid e, c) - P(\text{contradict} \mid e, c)\big)$$
   Default offline backend is explicitly tagged `"model_backend": "deterministic_local"`. Optional external neural NLI cross-encoders plug in via `--features onnx` (`"model_backend": "onnx_neural"`).
3. **Finite-Sample Split-Conformal Risk Control (`angelopoulos2024crc`):**
   Over a strictly disjoint calibration split $\mathcal{D}_{\text{cal}} = \{(c_i, E_i, y_i)\}_{i=1}^n$ with monotone non-increasing false-citation loss $L_i(\lambda) = \mathbb{I}[\mathcal{A}_\lambda(c_i, E_i) = 1 \wedge y_i \neq \text{SUPPORTED}] \in \{0, 1\}$:
   $$\hat{\lambda}(\alpha) = \inf\left\{\lambda \in \Lambda : \frac{n}{n+1}\hat{R}_n(\lambda) + \frac{1}{n+1} \le \alpha\right\}$$
   Guaranteed $\mathbb{E}[L_{\text{test}}(\hat{\lambda}(\alpha))] \le \alpha$ for any finite $n$ under exchangeability, solved exactly in $O(n \log n)$ (`0.0157 ms` p95 for $n=400$).

---

## Measured Benchmark Highlights (`model_backend = "deterministic_local"`)

All metrics below are reproduced verbatim from [`results/`](results/SHA256SUMS.json) with strict **Track R (Real Public)** vs **Track S (Synthetic Stress)** separation, `B = 2,000` paired bootstrap (seed `42`), and **5-rep warm median ± IQR** latency on AMD Ryzen 7 5700U (Windows 11, Rust `1.100.1`). Null and partial outcomes are preserved verbatim—never hidden.

### Pre-Registered `/autoresearch` Hypotheses (`H1..H4`)

| ID | Track | Hypothesis Summary | Measured Outcome (`rc-cite` vs `B0`) | Status |
| :-: | :--- | :--- | :--- | :---: |
| **H1** | Track S + Track R | D4/D5 hard veto increases Wrong-Citation Prevention $\ge +35\text{ pp}$ on perturbations & lifts SciFact `CONTRADICTS` F1 (guardrail: SciFact clean `SUPPORTS` false-rejection delta $\le +2\text{ pp}$) | Track S (900 perturbations): **`100.00%` vs `0.00%`** (`+100.00 pp`, 95% CI `[+100, +100]`, $p=0.001$); SciFact `CONTRADICTS` F1: **`0.2472` vs `0.0000`** (95% CI `[0.1250, 0.3636]`); **guardrail tripped:** SciFact clean `SUPPORTS` false-rejection delta `+9.68 pp` | **PARTIAL** *(guardrail miss preserved honestly)* |
| **H2** | Track R (+ Track S) | Hybrid+D4/D5 lowers AURC vs `B0` on SciFact `claims_dev` (`p95 < 5 ms`) | Track R SciFact `claims_dev`: `hybrid_no_veto` lowers AURC (**`0.3743` vs `0.3906`**, `E-AURC 0.1518` vs `0.1682`), while `rc_cite_full` yields **`0.3993` vs `0.3906`** ($\Delta = +0.0087$, 95% CI `[-0.0355, +0.0509]`, $p=0.6967$) due to the `+9.68 pp` biomedical veto false rejections. Latency guardrail **PASS** (`p95 = 3.28 ms ± 0.27 ms`). Track S AURC: **`0.3390` (`E-AURC = 0.0000`) vs `0.6363`** ($\Delta = -0.2973$, 95% CI `[-0.3159, -0.2797]`). | **NULL_PRESERVED** *(on Track R `rc_cite_full`)* |
| **H3** | Track R (`real_public`) | Split-CRC holds empirical risk $\le \alpha$ across 20 exchangeable SciFact splits (`n_cal=400 / n_test=709`) with higher Coverage@$\alpha$ than `B0` (`cal p95 < 2 ms`) | **20-split mean empirical risk:** `0.0197` ($\alpha=0.02$), `0.0470` ($\alpha=0.05$), `0.0937` ($\alpha=0.10$) — **all $\le \alpha$!** Mean Coverage@`0.05`: **`16.98%` vs `15.54%`** (`+1.44 pp`); blind `train->dev` Coverage@`0.05`: **`17.33%` vs `13.00%`**. Calibration `p95 = 0.0157 ms`. | **PASS** |
| **H4** | Track S + Track R Shift | Cross-evidence conflict F1 $\ge 0.95$ on Track S + honest `SciFact -> FEVER` domain-shift telemetry (`MCP p95 < 10 ms`) | Track S conflict (`250` dual-source pairs): **Precision `1.0000`, Recall `1.0000`, F1 `1.0000`**. SciFact $\to$ FEVER `paper_dev` (`1,200` claims) shift audit surfaces `99.83%` OOD abstention over SciFact corpus AND `44.44%` selective error spike on `fever_title_pointer_only`. Live MCP `tools/call` `p95 = 0.6884 ms ± 0.0189 ms`. | **PASS** |

See **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** for full Risk-Coverage tables, per-family Track S breakdowns, 5-rep warm latency + RSS tables, and SHA-256 dataset/artifact receipts.

---

## Quick Start

### Build, Lint, Format & Test

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo check --workspace --all-targets --all-features
```

### CLI Verification, Conformal Calibration & Evaluation

```bash
# Verify a draft with inline citations and print a SHA-256 GateReceipt
cargo run --release --bin rc-cite -- verify \
  --draft "Photon achieves 0.16 s median latency [d1], whereas Drug X increased mortality by 12% [d2]." \
  --evidence examples_evidence.json

# Verify bit-identical dual-run SHA-256 logical_hash determinism
cargo run --release --bin rc-cite -- hash-verify

# Reproduce Track S (synthetic stress) + Track R (official SciFact + FEVER) H1..H4 evaluation
cargo run --release --bin rc-cite -- eval \
  --scifact-dir /path/to/scifact_claims \
  --fever-path /path/to/fever/paper_dev.jsonl \
  --out-dir results
```

### Native Stdio MCP Server (`JSON-RPC 2.0`)

```bash
cargo run --release --bin rc-cite -- mcp-serve
```

Exposes 4 strictly typed, read-only (`readOnlyHint: true`, `destructiveHint: false`) tools over newline-delimited JSON-RPC 2.0 stdio:

1. `cite_verify_claims` — atomic splitting, D4/D5 invariant veto, hybrid scoring, conflict detection, SHA-256 `GateReceipt`.
2. `cite_check_conflicts` — pairwise cross-document numeric/unit/inequality/polarity contradiction scanner.
3. `cite_calibrate_conformal` — exact finite-sample Angelopoulos et al. (ICLR 2024) Split-CRC $\hat{\lambda}(\alpha)$ + AURC/E-AURC.
4. `cite_audit_response` — honest failure-mode audit with ungrounded/contradicted/conflict breakdown and SHA-256 digest.

---

## Honest Limitations & Next Engineering Steps

1. **Biomedical D4/D5 Precision (`H1` Guardrail):** On Track S synthetic perturbations D4/D5 achieves `100.00%` prevention with `0.00%` false rejections, whereas on real multi-sentence biomedical SciFact abstracts it adds `+9.68 pp` false rejections on clean `SUPPORTS` claims (primarily from complex multi-clause sentences and implicit biological equivalences). Softening D4/D5 on ambiguous multi-clause sentences or pairing it with an ONNX MiniCheck/DeBERTa cross-encoder (`--features onnx`) is the clearest path to cutting biomedical false rejections below `2 pp`.
2. **Offline Local Semantics (`H2` Null on SciFact `rc_cite_full`):** Under `deterministic_local`, `hybrid_no_veto` beats `B0` in AURC (`0.3743` vs `0.3906`), but deep paraphrased scientific entailment still leaves `E-AURC = 0.1518–0.1769`. Supplying neural NLI logits via `--features onnx` directly raises the underlying ranking signal while preserving the exact Split-CRC mathematical guarantee.
3. **FEVER `paper_dev.jsonl` Evidence Scope:** Official `paper_dev.jsonl` ships Wikipedia `[annot_id, ev_id, page_title, sent_id]` pointers rather than full Wikipedia article bodies; `shift_audit.json` therefore labels its two FEVER slices explicitly as `out_of_corpus_scifact_top3_retrieval` and `fever_title_pointer_only`.

---

## License

MIT License — Copyright (c) 2026 Sourodeep Kundu. See [LICENSE](LICENSE).
