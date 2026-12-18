# `rc-cite` — Risk-Controlled Conformal Citation Faithfulness & Selective Abstention Engine

[![Rust](https://img.shields.io/badge/Rust-1.80%2B%20%7C%20forbid(unsafe__code)-orange.svg)](Cargo.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![MCP: JSON-RPC 2.0 Stdio](https://img.shields.io/badge/MCP-JSON--RPC%202.0%20Stdio-brightgreen.svg)](crates/rc-cite-mcp)
[![Release: v0.3](https://img.shields.io/badge/Release-v0.3%20Gate%206%20Theorem--1%20Hardened-purple.svg)](docs/BENCHMARKS.md)

**`rc-cite`** is a pure-Rust (`#![forbid(unsafe_code)]`), bit-deterministic citation faithfulness verification, multi-source conflict detection, and **Split-Conformal Risk Control (`CRC`)** selective abstention engine — built as the deeply engineered Rust successor to Sourodeep Kundu's public JavaScript showcase [`evidence-gate-lab`](https://github.com/sourodeepkundu2025-hub/evidence-gate-lab) and aligned with production inline-citation grounding systems such as Perplexity Sonar.

---

## What's New in `v0.3` (Gate 6 Theorem-1 & Statistical Hardening)

1. **Exact IEEE-754 Theorem-1 Split-CRC & Live `GateEngine` Parity:** Removed downward `round6` quantization on $\hat{\lambda}(\alpha)$ (`crates/rc-cite-conformal/src/crc.rs`) and grouped strictly by exact IEEE-754 score plateaus so rational plateaus (`5/6`, `19/22`) and `1e-12`-spaced clusters strictly satisfy $\mathbb{E}[L_{\text{test}}(\hat{\lambda})] \le \alpha$. Switched live `GateEngine` acceptance (`crates/rc-cite-core/src/verifier.rs`) to strict `>` and decoupled clean backup-span selection completely from $\lambda$ so $V(c, E)$ is 100% $\lambda$-invariant and monotone across all thresholds.
2. **Single-Engine Neural Contradiction Verdicts + Complete 4-Way Neural Ablation:** Moved neural `Verdict::Contradicted` natively into `GateEngine` (`ModelBackend::OnnxNeural`), added `neural_hybrid_no_veto` to isolate hybrid lexical+dense fusion from `Scoped-D4/D5`, wired `--protocol configs/crc_scifact_protocol.json`, exposed optional `doc_nli` in `rc-cite-mcp`, and shipped the reproducible ONNX scorer [`scripts/score_scifact_onnx_nli.py`](scripts/score_scifact_onnx_nli.py) (`Xenova/nli-deberta-v3-xsmall`, `onnx/model_quantized.onnx`, upstream `cross-encoder/nli-deberta-v3-xsmall`, SNLI+MNLI).
3. **Satisfiability Conflict Detection & Cross-Process Bit Determinism:** Separated pairwise conflict consistency (`evaluate_numeric_consistency`) from one-sided entailment so consistent bounds (`x > 50%` vs `x > 60%`) never emit false `Conflict`, deduplicated by distinct `doc_id` before top-6 truncation (`crates/rc-cite-core/src/conflict.rs`), and replaced `HashMap` float-summation order in `bm25_span_score` with `BTreeMap`.
4. **Uncontaminated `M = 200` Split-CRC (`ddof = 1`), `B = 10,000` Bootstraps, Exact McNemar & Holm-Bonferroni:** Added strictly blind held-out `claims_dev`-only `M = 200` MC splits (`n_cal=150 / n_test=150`, zero `claims_train` overlap), exact two-sided McNemar binomial tests, step-down Holm-Bonferroni adjustment, frozen [`results/mcp_latency_receipt.json`](results/mcp_latency_receipt.json), and clean quiescent latency across all workloads (`1.80 ± 0.16 ms p95` Neural Cited, `4.14 ± 0.44 ms p95` Neural Open BM25 top-3, `0.41 ± 0.10 ms p95` live MCP stdio).

---

## Authentic Lineage: From `evidence-gate-lab` (`B0`) to `rc-cite`

`evidence-gate-lab` (`src/gate.mjs`) deliberately restricted itself to deterministic lexical word-coverage ranking (`minCoverage = 0.4`) and exact normalized quote verification, explicitly documenting: *"Word coverage is a lexical heuristic, not confidence. A verified quote proves provenance, not truth, relevance or entailment."*

`rc-cite` embeds `evidence-gate-lab`'s lexical word-coverage scorer (`word_coverage >= 0.40` over full spans without 120-word truncation so `B0` is not hobbled on ~200-word SciFact abstracts) as its **frozen baseline (`B0`)** (`crates/rc-cite-core/src/baseline.rs`) and upgrades every layer:

| Pipeline Stage | `evidence-gate-lab` (Frozen Baseline `B0`) | `rc-cite` v0.3 (Rust Successor) |
| :--- | :--- | :--- |
| **Claim Granularity** | Whole-passage word-coverage ratio | **Atomic Claim Splitter** (`splitter.rs`) with exact UTF-8 byte spans & inline `[1]`/`[doc_id]` citation bindings |
| **Hard Invariants** | Lexical coverage only | **Entity/Predicate-Scoped D4/D5 Veto Engine** (`invariants/`): numeric tolerance (`K/M/B/T`, sci notation, middle-dot decimals, NIST rounded-int tol for `|v| >= 10`, biological ID & ordinal guards), 13 physical/financial dimensions + dimensionless (`8` currencies, SI vs IEC bytes, `%` vs `pp`), inequalities, local-anchor directional trends, and scoped negation/antonym polarity |
| **Semantic Grounding** | Unique word overlap ratio | **Hybrid Verifier** (`verifier.rs`): deterministic BM25+ span alignment + 256-dim subword/char-ngram dense cosine + entailment-vs-contradiction margin + Scoped-D4/D5 hard veto — supporting offline `deterministic_local` and pre-scored/sidecar ONNX neural NLI (`onnx_nli_neural`, e.g., `Xenova/nli-deberta-v3-xsmall`) |
| **Source Disagreement** | Not modeled | **Satisfiability Cross-Evidence Conflict Detector** (`conflict.rs`): deduplicates top 6 distinct `doc_id`s, checks pairwise joint satisfiability (`x > 50` & `x > 60` compatible; disjoint bounds/numbers/units/polarity flagged) and emits `Verdict::Conflict` + abstains |
| **Abstention Calibration** | Fixed `minCoverage = 0.4` | **Exact IEEE-754 Split-Conformal Risk Control (`CRC`)** (`rc-cite-conformal/src/crc.rs`): Angelopoulos et al. (ICLR 2024) finite-sample $\hat{\lambda}(\alpha)$ under strict `score > lambda` guaranteeing $\mathbb{E}[\text{FalseCite}] \le \alpha$ + exact tie-invariant **AURC / E-AURC** |
| **Agent Integration** | Browser / Node CLI | **Rust Library + CLI + Native JSON-RPC 2.0 Stdio MCP Server** (`rc-cite mcp-serve`) exposing 4 read-only tools with optional `doc_nli` (`0.41 ± 0.10 ms p95` round-trip) |

---

## Architecture & Workspace Layout

```text
rc-cite/
├── Cargo.toml                           # Workspace manifest (v0.3.0, edition = "2021", MSRV 1.80)
├── configs/
│   └── crc_scifact_protocol.json        # Enforced v0.3 protocol (weights, CRC budgets, B=10,000, M=200)
├── scripts/
│   └── score_scifact_onnx_nli.py        # Reproducible ONNX Runtime DeBERTa-v3-xsmall + BM25 top-3 scorer
├── crates/
│   ├── rc-cite-core/                    # #![forbid(unsafe_code)] splitter, Scoped-D4/D5, B0, verifier, conflict, gate
│   ├── rc-cite-conformal/               # #![forbid(unsafe_code)] exact Split-CRC, AURC/E-AURC, bootstrap, McNemar, Holm-Bonferroni, shift audit
│   ├── rc-cite-mcp/                     # #![forbid(unsafe_code)] JSON-RPC 2.0 stdio MCP server (4 read-only tools + optional doc_nli)
│   └── rc-cite-cli/                     # `rc-cite verify | calibrate | audit | eval | hash-verify | mcp-serve`
├── tests/
│   ├── d4_d5_invariants.rs              # Unit/numeric/inequality/negation + biomedical Scoped-D4/D5 & per-doc NLI regression (9 tests)
│   ├── conformal_guarantee.rs           # Exact 5/6 & 1e-12 plateau CRC, live GateEngine Theorem-1 monotonicity, McNemar/HB tests (7 tests)
│   ├── conflict_detection.rs            # Dual-source conflicts, consistent-bound satisfiability, doc_id dedup before top-6 (5 tests)
│   ├── mcp_stdio_roundtrip.rs           # Live `rc-cite mcp-serve` JSON-RPC 2.0 end-to-end integration test
│   └── dual_build_determinism.rs        # Independent-directory SHA-256 `logical_hash` equality check
├── results/                             # Frozen receipts (`git_sha = 8f9a864e`), H1..H5b log, Track R/Neural/S, shift, MCP latency, SHA256SUMS.json
└── docs/
    ├── BENCHMARKS.md                    # Complete measured v0.3 tables, 4-way neural ablation, Holm-Bonferroni tests, honest limitations
    └── ci.workflow.yml                  # Reference GitHub Actions CI specification
```

---

## Measured Benchmark Highlights (`v0.3`, `protocol_version = "rc-cite-v0.3"`)

All metrics below are reproduced verbatim from [`results/`](results/SHA256SUMS.json) (`7/7` verified receipts stamped at code commit `8f9a864e`) with strict **Track R (Real Public)** vs **Track S (Synthetic Stress)** and **`deterministic_local`** vs **`onnx_nli_neural`** separation, `B = 10,000` paired bootstrap (seed `42`), exact McNemar two-sided tests with Holm-Bonferroni adjustment, uncontaminated held-out `M = 200` Split-CRC (`ddof = 1`), and **5-rep warm median ± IQR** latency on AMD Ryzen 7 5700U (Windows 11, Rust `1.100.1`).

### Track R-Neural Head-to-Head (`Xenova/nli-deberta-v3-xsmall` `model_quantized.onnx`, SciFact `cited_abstracts`, `n_dev = 300`)

| System | Backend | Dev AURC ($\downarrow$) | Dev E-AURC ($\downarrow$) | Dev `CONTRADICTS` F1 ($\uparrow$) | Blind `train->dev` Cov@`0.05` (Risk $\le 0.05$?) | Uncontaminated Dev `M=200` Cov@`0.05` (Risk ± SD) | Gate `p95` Latency (ms)† |
| :--- | :--- | ---: | ---: | ---: | :---: | :---: | :---: |
| **Frozen Baseline `B0`** | `deterministic_local` | 0.3906 | 0.1682 | 0.0000 | 11.00% (`0.0167`) | 16.15% (`3.99% ± 2.16%`) | — |
| **`rc_cite_full` (Local)** | `deterministic_local` | 0.3819 | 0.1594 | 0.1081 | 16.33% (`0.0367`, $p_{\text{HB}}=0.028$) | 18.48% (`4.57% ± 2.42%`) | `2.94 ± 0.20` |
| **`neural_nli_only`** | `onnx_nli_neural` | 0.3795 | 0.1570 | **0.4786** | 25.00% (`0.0500`) | 23.07% (`4.67% ± 2.35%`) | — |
| **`neural_hybrid_no_veto`** | `onnx_nli_neural` | **0.3479** | **0.1255** | **0.4786** | 26.00% (`0.0400`) | **25.96%** (`4.69% ± 2.58%`) | — |
| **`rc_cite_neural_crc`** (+ Scoped-D4/D5) | `onnx_nli_neural` | 0.3593 | 0.1368 | 0.4553 | **27.33%** (`0.0500`, **`2.48×` B0**, $p_{\text{HB}}<10^{-6}$) | 25.06% (`4.66% ± 2.51%`) | **`1.80 ± 0.16`** |

*†Neural gate latency measures Rust verification, Scoped-D4/D5, conflict detection, and score fusion over pre-scored `Xenova/nli-deberta-v3-xsmall` probabilities (excluding offline ONNX transformer inference).*

### Key Verified Findings (Honest Attribution & Statistical Rigor)

- **Holm-Bonferroni Significant Real-Data Coverage@$\alpha$ vs. Lexical `B0`:**
  - *Cited Abstracts:* Blind `train(400)->dev(300)` Split-CRC Coverage@`0.05` rises from `11.00%` (`B0`) to **`27.33%`** (`+16.33 pp`, **`2.48×`**, exact McNemar `b=62, c=13`, **$p < 10^{-6}$, $p_{\text{HB}} < 10^{-6}$**) at empirical risk `0.0500 <= 0.05`; Coverage@`0.10` rises from `22.33%` to **`39.00%`** (`+16.67 pp`, **$p_{\text{HB}} < 10^{-6}$**) at risk `0.1000 <= 0.10`.
  - *Open Retrieval (`bm25_top3_open_retrieval`, 3 full abstracts/claim):* Coverage@`0.05` doubles from `10.00%` to **`20.00%`** (`+10.00 pp`, exact McNemar **$p = 0.00023, p_{\text{HB}} = 0.0025$**) at risk `0.0433 <= 0.05` and **`4.14 ± 0.44 ms p95`** (`< 5.0 ms` PASS).
  - *Standalone Local (`deterministic_local`):* Coverage@`0.05` rises from `11.00%` to **`16.33%`** ($p_{\text{HB}} = 0.028$) and Coverage@`0.10` from `22.33%` to **`28.33%`** ($p_{\text{HB}} = 0.029$).
- **Exact Trade-Off vs. `neural_nli_only` & `neural_hybrid_no_veto` (Zero Spin):**
  - On real SciFact (`n_dev = 300`), adding BM25+ and 256-d cosine fusion (`neural_hybrid_no_veto`) drives the bulk of the ranking improvement over pure NLI (`AURC: 0.3795 -> 0.3479` Cited; `0.3923 -> 0.3647` Open). Adding `Scoped-D4/D5` incurs a small biomedical safety tax (`3/124 = 2.42%` clean `SUPPORTS` direct vetoes in Cited, `2/124 = 1.61%` in Open; `+0.0114` AURC vs `neural_hybrid_no_veto`; `+0` new `CONTRADICTS` TPs and `+6` FPs on SciFact dev) while **still beating `neural_nli_only`** on AURC (`0.3593` vs `0.3795`, raw $p = 0.063$, $p_{\text{HB}} = 0.477$ NS) and Coverage@`0.10` (`39.00%` vs `34.67%`, raw bootstrap $p = 0.049$, McNemar $p = 0.060$, $p_{\text{HB}} = 0.477$ NS).
  - In exchange for that tiny `1.6%–2.4%` clean veto rate on real biomedical prose, `Scoped-D4/D5` + Conflict Detection provides **distribution-free worst-case adversarial armor** on Track S `rc-cite-adv-2k` (`n = 2,000`): **`100.00%` Wrong-Citation Prevention** across all 900 numeric/unit/negation perturbations (`0.00%` for `B0` and `hybrid_no_veto`, $p = 0.0002$), **`0.00%` clean FRR**, **`1.0000` Conflict F1** (`250/250`), and **oracle `0.3390` AURC (`E-AURC = 0.0000`)** at **`0.40 ± 0.01 ms p95`** (`8.74 MiB` RSS).
- **Uncontaminated `M = 200` Split-CRC Guarantee:** Across all 18 cells (Local + Neural Cited + Neural Open × $\alpha \in \{0.02, 0.05, 0.10\}$) evaluated strictly inside blind held-out `claims_dev` (`n_cal=150 / n_test=150`, zero `claims_train` overlap, `ddof = 1`), **every single mean empirical test risk is strictly $\le \alpha$** (`z < 0`, `guarantee_holds_in_expectation = true`).

See **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** for full Risk-Coverage, 4-way neural ablation, McNemar + Holm-Bonferroni, domain-shift, latency/RSS, and `7/7` SHA-256 receipt tables.

---

## Quick Start

### Build, Lint, Format & Test (`39/39` Tests Pass)

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo check --workspace --all-targets --all-features
```

### CLI Verification, Conformal Calibration & Reproducible Evaluation

```bash
# Verify a draft with inline citations and print a SHA-256 GateReceipt
cargo run --release --bin rc-cite -- verify \
  --draft "Photon achieves 0.16 s median latency [d1], whereas Drug X increased mortality by 12% [d2]." \
  --evidence examples_evidence.json

# Verify bit-identical dual-run SHA-256 logical_hash determinism
cargo run --release --bin rc-cite -- hash-verify

# (Optional) Regenerate ONNX DeBERTa-v3-xsmall NLI + BM25 top-3 scores
python -B scripts/score_scifact_onnx_nli.py \
  --scifact-dir /path/to/scifact_claims \
  --model-dir /path/to/nli-deberta-v3-xsmall \
  --out-dir /path/to/nli_out

# Reproduce Track S + Track R (deterministic_local) + Track R-Neural (onnx_nli_neural) + MCP latency receipt
cargo run --release --bin rc-cite -- eval \
  --protocol configs/crc_scifact_protocol.json \
  --scifact-dir /path/to/scifact_claims \
  --fever-path /path/to/fever/paper_dev.jsonl \
  --nli-train-jsonl /path/to/nli_scifact_train.jsonl \
  --nli-dev-jsonl /path/to/nli_scifact_dev.jsonl \
  --model-backend onnx_nli_neural \
  --nli-model-id Xenova/nli-deberta-v3-xsmall \
  --out-dir results
```

### Native Stdio MCP Server (`JSON-RPC 2.0`)

```bash
cargo run --release --bin rc-cite -- mcp-serve
```

Exposes 4 strictly typed, read-only (`readOnlyHint: true`, `destructiveHint: false`) tools over newline-delimited JSON-RPC 2.0 stdio (`0.41 ± 0.10 ms p95`):

1. `cite_verify_claims` — atomic splitting, Scoped-D4/D5 invariant veto, hybrid scoring (with optional per-`doc_id` external `doc_nli` probabilities), satisfiability conflict detection, SHA-256 `GateReceipt`.
2. `cite_check_conflicts` — pairwise cross-document numeric/unit/inequality/polarity contradiction scanner.
3. `cite_calibrate_conformal` — exact IEEE-754 Angelopoulos et al. (ICLR 2024) Split-CRC $\hat{\lambda}(\alpha)$ + AURC/E-AURC.
4. `cite_audit_response` — honest failure-mode audit with ungrounded/contradicted/conflict breakdown and SHA-256 digest.

---

## Honest Limitations

1. **Single Real In-Domain Corpus (`W = 1`, `n_dev = 300`):** All real-text in-domain evaluations use AllenAI SciFact. While Coverage@`0.05` and Coverage@`0.10` gains over lexical `B0` are highly significant after Holm-Bonferroni correction ($p_{\text{HB}} \le 0.0025$), AURC differences over `B0` (`-0.0313` Cited, `-0.0413` Open) and Coverage/AURC deltas over `neural_nli_only` do not reach Holm-Bonferroni significance at `n = 300`.
2. **Biomedical `Scoped-D4/D5` Guardrail (`H5a`, `+2.42 pp` vs `<= +2.00 pp`):** Strictly diagnosing false vetoes on `claims_train` cut blind `claims_dev` local false-rejection delta 4× (`+9.68 pp -> +2.42 pp`; direct clean vetoes `4/124` Local, `3/124` Neural Cited, `2/124` Neural Open) without inspecting `claims_dev` during rule design.
3. **External ONNX Scoring Architecture:** `rc-cite-core` remains `#![forbid(unsafe_code)]` with zero C/C++ ONNX Runtime FFI; ONNX NLI inference runs via the reproducible sidecar/batch script [`scripts/score_scifact_onnx_nli.py`](scripts/score_scifact_onnx_nli.py) and feeds into Rust via `--nli-*-jsonl` or MCP `doc_nli`.
4. **Domain-Shift Scope (`results/shift_audit.json`):** The cross-domain FEVER shift audit evaluates the standalone `deterministic_local` backend (`paper_dev.jsonl` ships Wikipedia page-title pointers rather than full Wikipedia article bodies, so `shift_audit.json` explicitly labels its FEVER slices `out_of_corpus_scifact_top3_retrieval` [top-3 unweighted lexical overlap] and `fever_title_pointer_only`).

---

## License

MIT License — Copyright (c) 2026 Sourodeep Kundu. See [LICENSE](LICENSE).
