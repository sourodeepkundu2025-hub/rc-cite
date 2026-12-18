# `rc-cite` — Risk-Controlled Conformal Citation Faithfulness & Selective Abstention Engine

[![Rust](https://img.shields.io/badge/Rust-1.80%2B%20%7C%20forbid(unsafe__code)-orange.svg)](Cargo.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![MCP: JSON-RPC 2.0 Stdio](https://img.shields.io/badge/MCP-JSON--RPC%202.0%20Stdio-brightgreen.svg)](crates/rc-cite-mcp)
[![Release: v0.2](https://img.shields.io/badge/Release-v0.2%20Scoped--D4%2FD5%20%2B%20Neural%20NLI%20CRC-purple.svg)](docs/BENCHMARKS.md)

**`rc-cite`** is a pure-Rust (`#![forbid(unsafe_code)]`), deterministic citation faithfulness verification, multi-source conflict detection, and **Split-Conformal Risk Control (`CRC`)** selective abstention engine — built as the deeply engineered Rust successor to Sourodeep Kundu's public JavaScript showcase [`evidence-gate-lab`](https://github.com/sourodeepkundu2025-hub/evidence-gate-lab) and aligned with production inline-citation grounding systems such as Perplexity Sonar.

---

## What's New in `v0.2`

1. **Entity/Predicate-Scoped D4/D5 Invariants (`H5a`):** Upgraded deterministic numeric/unit/inequality/negation vetoes with biological identifier guards (`3T3`, `10E8`, `OCT3/4`), middle-dot decimal parsing (`11·9 million`), compound rate/dosage units (`40mg/day`, `2mg/kg`), categorical ordinal skips (`Type 2`, `Phase 2`, `Stage 3`), NIST significant-figure rounding tolerances, research-gap/control-group/knockout negation scoping, and local predicate/entity anchor binding. Diagnosed strictly on SciFact `claims_train` (zero dev peeking): cut `claims_train` clean `SUPPORTS` vetoes from `28/332` (`8.43%`) to **`0/332` (`0.00%`)** and slashed blind `claims_dev` false-rejection delta **4×** from `+9.68 pp` (v0.1) down to **`+2.42 pp`** while keeping **`100.00%` Wrong-Citation Prevention (`0.00%` clean FRR)** on Track S `rc-cite-adv-2k`.
2. **Real Neural NLI + Split-CRC Integration (`H5b`, Track R-Neural):** Added per-document external neural NLI ingestion (`--nli-train-jsonl`, `--nli-dev-jsonl`, `--model-backend onnx_nli_neural`) benchmarked with real **`Xenova/nli-deberta-v3-xsmall`** ONNX entailment/contradiction probabilities (`2,765` train + `1,023` dev claim-abstract pairs, zero SciFact/FEVER train leakage) in both `cited_abstracts` and `bm25_top3_open_retrieval` modes. On SciFact `claims_dev`, **`rc_cite_neural_crc`** achieves **`0.3593` AURC** (`E-AURC 0.1368` vs `B0 0.3906` / `0.1682` and `neural_nli_only 0.3795`), **`0.4553` `CONTRADICTS` F1** (`p = 0.001`), **`2.10×` blind `train->dev` Coverage@`0.05`** (`27.33%` vs `B0 13.00%` at empirical risk `0.0500 <= 0.05`), and **`+12.48 pp` 20-split Coverage@`0.05`** (`28.02%` vs `B0 15.54%`) at **`1.96 ms p95`** Rust verification latency (`35.80 MiB` peak RSS).

---

## Authentic Lineage: From `evidence-gate-lab` (`B0`) to `rc-cite`

`evidence-gate-lab` (`src/gate.mjs`) deliberately restricted itself to deterministic lexical word-coverage ranking (`minCoverage = 0.4`) and exact normalized quote verification, explicitly documenting: *"Word coverage is a lexical heuristic, not confidence. A verified quote proves provenance, not truth, relevance or entailment."*

`rc-cite` embeds a faithful Rust port of `evidence-gate-lab` as its **frozen baseline (`B0`)** (`crates/rc-cite-core/src/baseline.rs`) and systematically upgrades every layer:

| Pipeline Stage | `evidence-gate-lab` (Frozen Baseline `B0`) | `rc-cite` v0.2 (Rust Successor) |
| :--- | :--- | :--- |
| **Claim Granularity** | Whole-passage extractive quote | **Atomic Claim Splitter** (`splitter.rs`) with exact UTF-8 byte spans & inline `[1]`/`[doc_id]` citation bindings |
| **Hard Invariants** | Exact normalized substring match only | **Entity/Predicate-Scoped D4/D5 Veto Engine** (`invariants/`): numeric tolerance (`K/M/B/T`, sci notation, British middle-dot decimals, NIST rounding, biological ID & ordinal guards), dimensional unit conversion (time, SI/IEC bytes, length, mass, temp, currency, `%` vs `pp`, compound dosage/rates), inequalities (`>`, `>=`, `<`, `<=`), local-anchor directional trends, and scoped negation/antonym polarity |
| **Semantic Grounding** | Unique word overlap ratio | **Hybrid Verifier** (`verifier.rs`): BM25+ span alignment + 256-dim subword/char-ngram dense cosine + entailment-vs-contradiction margin + Scoped-D4/D5 hard veto — supporting BOTH offline `deterministic_local` and real ONNX neural NLI (`onnx_nli_neural`, e.g., `Xenova/nli-deberta-v3-xsmall`, plus opt-in `--features onnx` hook) |
| **Source Disagreement** | Not modeled | **Cross-Evidence Conflict Detector** (`conflict.rs`): pairwise checks high-relevance spans across distinct documents with topical-overlap gating and emits `Verdict::Conflict { span_a, span_b, conflict_reason }` + abstains |
| **Abstention Calibration** | Fixed `minCoverage = 0.4` | **Split-Conformal Risk Control (`CRC`)** (`rc-cite-conformal/src/crc.rs`): Angelopoulos et al. (ICLR 2024) finite-sample $\hat{\lambda}(\alpha)$ guaranteeing $\mathbb{E}[\text{FalseCite}] \le \alpha$ + exact tie-invariant **AURC / E-AURC** |
| **Agent Integration** | Browser / Node CLI | **Rust Library + CLI + Native JSON-RPC 2.0 Stdio MCP Server** (`rc-cite mcp-serve`) exposing 4 read-only tools (`2.12 ms p95` round-trip) |

---

## Architecture & Workspace Layout

```text
rc-cite/
├── Cargo.toml                           # Workspace manifest (edition = "2021", MSRV 1.80)
├── configs/
│   └── crc_scifact_protocol.json        # Pre-registered protocol & tolerances
├── crates/
│   ├── rc-cite-core/                    # #![forbid(unsafe_code)] splitter, Scoped-D4/D5, B0, verifier, conflict, gate
│   ├── rc-cite-conformal/               # #![forbid(unsafe_code)] Split-CRC, AURC/E-AURC, bootstrap, shift audit, NLI/dataset loaders
│   ├── rc-cite-mcp/                     # #![forbid(unsafe_code)] JSON-RPC 2.0 stdio MCP server (4 read-only tools)
│   └── rc-cite-cli/                     # `rc-cite verify | calibrate | audit | eval | hash-verify | mcp-serve`
├── tests/
│   ├── d4_d5_invariants.rs              # Unit/numeric/inequality/negation + biomedical Scoped-D4/D5 & per-doc NLI regression (9 tests)
│   ├── conformal_guarantee.rs           # 200-split Monte Carlo finite-sample CRC risk <= alpha & shift violation tests (4 tests)
│   ├── conflict_detection.rs            # Dual-source numeric/directional/currency conflict abstention tests (3 tests)
│   ├── mcp_stdio_roundtrip.rs           # Live `rc-cite mcp-serve` JSON-RPC 2.0 end-to-end integration test
│   └── dual_build_determinism.rs        # Independent-directory SHA-256 `logical_hash` equality check
├── results/                             # Frozen receipts, H1..H5b log, Track R, Track R-Neural, Track S, shift audit, SHA256SUMS.json
└── docs/
    ├── BENCHMARKS.md                    # Complete measured tables, Track R-Neural ablations, and honest limitations
    └── ci.workflow.yml                  # Reference GitHub Actions CI specification
```

### Core Mathematical Formulations

1. **Entity/Predicate-Scoped D4/D5 Hard Veto Override:**
   For atomic claim $c$ and aligned evidence span $e$, structured invariant predicates $\mathcal{I}(c), \mathcal{I}(e)$ check canonicalized numeric values, dimensional units (`160 ms == 0.16 s`, `2048 KiB == 2 MiB`, `25 °C == 77 °F`, `USD != EUR`, `MiB != MB`, `% != pp`), inequalities (`62%` entails `> 50%`, contradicts `< 50%`), local-anchor directional trends (`increased` vs `decreased`), and clause-scoped negation/antonym flips — scoped to shared non-generic entities and predicates so unrelated numbers/clauses in long abstracts do not trigger false vetoes. Any `HardVeto` clamps effective acceptance score to $-\infty$ (`effective_score = null` in JSON), capping the verdict at `Contradicted` (or `Unsupported`) **even when dense cosine similarity exceeds `0.90`**.
2. **Hybrid Verifier Score (`deterministic_local` & `onnx_nli_neural`):**
   $$s_{\text{hyb}}(c, e) = \omega_{\text{lex}} \cdot s_{\text{bm25-span}}(c, e) + \omega_{\text{vec}} \cdot \cos(\mathbf{v}_c, \mathbf{v}_e) + \omega_{\text{nli}} \cdot \big(P(\text{entail} \mid e, c) - P(\text{contradict} \mid e, c)\big)$$
   Every receipt explicitly declares `"model_backend"`: `"deterministic_local"` (`\omega = (0.35, 0.30, 0.35)`) for offline zero-dependency execution, or `"onnx_nli_neural"` (`\omega = (0.15, 0.10, 0.75)`) when paired with a real neural NLI cross-encoder (`Xenova/nli-deberta-v3-xsmall`).
3. **Finite-Sample Split-Conformal Risk Control (`angelopoulos2024crc`):**
   Over a strictly disjoint calibration split $\mathcal{D}_{\text{cal}} = \{(c_i, E_i, y_i)\}_{i=1}^n$ with monotone non-increasing false-citation loss $L_i(\lambda) = \mathbb{I}[\mathcal{A}_\lambda(c_i, E_i) = 1 \wedge y_i \neq \text{SUPPORTED}] \in \{0, 1\}$:
   $$\hat{\lambda}(\alpha) = \inf\left\{\lambda \in \Lambda : \frac{n}{n+1}\hat{R}_n(\lambda) + \frac{1}{n+1} \le \alpha\right\}$$
   Guaranteed $\mathbb{E}[L_{\text{test}}(\hat{\lambda}(\alpha))] \le \alpha$ for any finite $n$ under exchangeability, solved exactly in $O(n \log n)$ (`0.0094 ms` p95 for $n=400$).

---

## Measured Benchmark Highlights (`v0.2`)

All metrics below are reproduced verbatim from [`results/`](results/SHA256SUMS.json) with strict **Track R (Real Public)** vs **Track S (Synthetic Stress)** and **`deterministic_local`** vs **`onnx_nli_neural`** separation, `B = 2,000` paired bootstrap (seed `42`), and **5-rep warm median ± IQR** latency on AMD Ryzen 7 5700U (Windows 11, Rust `1.100.1`). Every partial/null result is preserved verbatim.

### Pre-Registered `/autoresearch` Hypotheses (`H1..H4`, `H5a`, `H5b`)

| ID | Backend & Track | Hypothesis Summary | Measured Outcome (`rc-cite` vs `B0`) | Status |
| :-: | :--- | :--- | :--- | :---: |
| **H1** | `deterministic_local`<br>Track S + Track R | D4/D5 hard veto lifts Track S prevention $\ge +35\text{ pp}$ & SciFact `CONTRADICTS` F1 (guardrail: SciFact clean `SUPPORTS` FRR delta $\le +2.0\text{ pp}$) | Track S (900 perturbations): **`100.00%` vs `0.00%`** (`+100.00 pp`, 95% CI `[+1.0, +1.0]`, $p=0.001$); SciFact `CONTRADICTS` F1: **`0.1081` vs `0.0000`** (precision `0.4000`, 95% CI `[0.0247, 0.2078]`, $p=0.043$); SciFact clean `SUPPORTS` FRR delta **`+2.42 pp`** (vs `<= +2.00 pp`, 1 claim shy) | **PARTIAL** *(guardrail miss preserved honestly)* |
| **H2** | `deterministic_local`<br>Track R (+ Track S) | Hybrid + Scoped-D4/D5 lowers AURC vs `B0` on SciFact `claims_dev` (`p95 < 5 ms`) | Track R SciFact `claims_dev`: **`0.3819` vs `0.3906`** (`E-AURC 0.1594` vs `0.1682`, $\Delta = -0.0087$, 95% CI `[-0.0486, +0.0303]`, $p=0.670$; flipped from v0.1 `+0.0087` to negative!). Latency **PASS** (`p95 = 2.76 ms ± 0.20 ms`). Track S AURC: **`0.3390` (`E-AURC = 0.0000`) vs `0.6363`** ($\Delta = -0.2973$, 95% CI `[-0.3159, -0.2797]`, $p=0.001$). | **PARTIAL_CI_STRADDLES_ZERO** *(on Track R)* |
| **H3** | `deterministic_local`<br>Track R (`real_public`) | Split-CRC holds empirical risk $\le \alpha$ across 20 exchangeable SciFact splits (`n_cal=400 / n_test=709`) with higher Coverage@$\alpha$ than `B0` (`cal p95 < 2 ms`) | **20-split mean empirical risk:** `0.0195` ($\alpha=0.02$), `0.0480` ($\alpha=0.05$), `0.0960` ($\alpha=0.10$) — **all $\le \alpha$!** Mean Coverage@`0.05`: **`16.54%` vs `15.54%`** (`+1.00 pp`); Coverage@`0.10`: **`30.97%` vs `25.92%`** (`+5.05 pp`); blind `train->dev` Coverage@`0.05`: **`16.33%` vs `13.00%`** (risk `0.0367`). Calibration `p95 = 0.0094 ms`. | **PASS** |
| **H4** | `deterministic_local`<br>Track S + Track R Shift | Cross-evidence conflict F1 $\ge 0.95$ on Track S + honest `SciFact -> FEVER` shift audit (`MCP p95 < 10 ms`) | Track S conflict (`250` dual-source pairs): **Precision `1.0000`, Recall `1.0000`, F1 `1.0000`**. SciFact $\to$ FEVER `paper_dev` (`1,200` claims) shift audit shows `99.92%` OOD abstention over SciFact corpus AND `44.74%` conditional selective error spike on `fever_title_pointer_only`. Live MCP `tools/call` `p95 = 2.12 ms ± 0.55 ms`. | **PASS** |
| **H5a** | `deterministic_local`<br>Track R + Track S | **Scoped-D4/D5** cuts SciFact clean `SUPPORTS` FRR delta from `+9.68 pp` (v0.1) to `<= +2.00 pp` while keeping `100%` Track S prevention | Blind `claims_dev` clean `SUPPORTS` FRR delta cut **4×**: **`+9.68 pp` $\to$ `+2.42 pp`** (`-7.26 pp` drop; `claims_train` direct vetoes `28/332 -> 0/332 = 0.00%`, blind `claims_dev` `4/124 = 3.23%`, 1 claim shy of `<= 2.00 pp` without dev peeking). Track S prevention **`100.00%`**, clean FRR **`0.00%`**. | **PARTIAL** *(4× FRR drop, zero dev peeking)* |
| **H5b** | `onnx_nli_neural`<br>Track R-Neural (`Xenova/nli-deberta-v3-xsmall`) | Real ONNX DeBERTa-v3 NLI + Scoped-D4/D5 + Split-CRC lowers SciFact AURC (95% CI `< 0`) and expands Coverage@$\alpha$ while controlling risk | **Cited abstracts:** AURC **`0.3593` vs `B0 0.3906`** (`E-AURC 0.1368` vs `0.1682`; vs `nli_only 0.3795`, $\Delta = -0.0202$, $p=0.068$; vs `B0` $\Delta = -0.0313$, 95% CI `[-0.0888, +0.0255]`, $p=0.289$); **`CONTRADICTS` F1 `0.4553`** ($p=0.001$); blind `train->dev` Coverage@`0.05` **`27.33%` vs `B0 13.00%` (`2.10×`)** at risk `0.0500 <= 0.05`; 20-split Coverage@`0.05` **`28.02%` vs `B0 15.54%` (`+12.48 pp`)**; Rust gate **`p95 = 1.96 ms`**. **BM25 top-3 open retrieval:** AURC **`0.3796` vs `B0 0.4199`**, blind Coverage@`0.05` **`20.00%` vs `10.00%` (`2.00×`)** at risk `0.0433 <= 0.05`. | **PARTIAL** *(huge Cov@$\alpha$ & F1 gain; `n=300` AURC CI straddles 0)* |

### Track R-Neural Head-to-Head (`Xenova/nli-deberta-v3-xsmall`, SciFact `cited_abstracts`)

| System | Backend | Dev AURC ($\downarrow$) | Dev E-AURC ($\downarrow$) | Dev `CONTRADICTS` F1 ($\uparrow$) | Blind Dev Cov@`0.05` (Risk $\le 0.05$?) | 20-Split Mean Cov@`0.05` (Risk ± Std) | 20-Split Mean Cov@`0.10` (Risk ± Std) |
| :--- | :--- | ---: | ---: | ---: | :---: | :---: | :---: |
| **Frozen Baseline `B0`** | `deterministic_local` | 0.3906 | 0.1682 | 0.0000 | 13.00% (`0.0200`) | 15.54% (`0.0436 ± 0.0100`) | 25.92% (`0.0890 ± 0.0219`) |
| **`rc_cite_full` (Local)** | `deterministic_local` | 0.3819 | 0.1594 | 0.1081 | 16.33% (`0.0367`) | 16.54% (`0.0480 ± 0.0091`) | 30.97% (`0.0960 ± 0.0166`) |
| **`neural_nli_only`** | `onnx_nli_neural` | 0.3795 | 0.1570 | **0.4786** | 25.00% (`0.0500`) | 25.25% (`0.0511 ± 0.0135`) | 36.97% (`0.0965 ± 0.0171`) |
| **`rc_cite_neural_crc`** (+ Scoped-D4/D5) | `onnx_nli_neural` | **0.3593** | **0.1368** | 0.4553 | **27.33%** (`0.0500`) | **28.02%** (`0.0518 ± 0.0115`) | **40.18%** (`0.1032 ± 0.0180`) |

See **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** for full `cited_abstracts` and `bm25_top3_open_retrieval` Risk-Coverage tables, per-family Track S breakdowns, 5-rep warm latency + RSS tables, and SHA-256 dataset/artifact receipts.

---

## Quick Start

### Build, Lint, Format & Test (`34/34` Tests Pass)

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

# Reproduce Track S + Track R (deterministic_local) + Track R-Neural (onnx_nli_neural) evaluation
cargo run --release --bin rc-cite -- eval \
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

Exposes 4 strictly typed, read-only (`readOnlyHint: true`, `destructiveHint: false`) tools over newline-delimited JSON-RPC 2.0 stdio:

1. `cite_verify_claims` — atomic splitting, Scoped-D4/D5 invariant veto, hybrid scoring, conflict detection, SHA-256 `GateReceipt`.
2. `cite_check_conflicts` — pairwise cross-document numeric/unit/inequality/polarity contradiction scanner.
3. `cite_calibrate_conformal` — exact finite-sample Angelopoulos et al. (ICLR 2024) Split-CRC $\hat{\lambda}(\alpha)$ + AURC/E-AURC.
4. `cite_audit_response` — honest failure-mode audit with ungrounded/contradicted/conflict breakdown and SHA-256 digest.

---

## Honest Limitations & Next Engineering Steps

1. **Biomedical Scoped-D4/D5 Guardrail (`H5a`, `+2.42 pp` vs `<= +2.00 pp`):** Strictly diagnosing false vetoes on `claims_train` reduced blind `claims_dev` clean `SUPPORTS` false rejections **4×** (from `+9.68 pp` to `+2.42 pp`, only `4/124` direct vetoes on local and `3/124` on neural), landing 1 claim above the pre-registered `2.00 pp` guardrail. We intentionally did not inspect or tune on `claims_dev` to preserve strict blindness.
2. **Statistical Power of AURC at `n = 300` (`H5b`):** Real DeBERTa-v3-xsmall NLI + Scoped-D4/D5 cuts SciFact `claims_dev` AURC by **`-0.0313`** (`0.3906 -> 0.3593`, and **`-0.0403`** under BM25 open retrieval) and more than **doubles** blind Coverage@`0.05` (`13.00% -> 27.33%`), yet the paired bootstrap 95% CI over `n = 300` claims still straddles zero (`[-0.0888, +0.0255]`, $p = 0.289$). Scaling to a larger NLI model (e.g., `DeBERTa-v3-large` / MiniCheck-7B) or larger multi-domain scientific test sets (`HealthVer`, `PubHealth`, `SciFact-Open`) is the natural v0.3 step.
3. **20-Split MC Variance at `n_cal = 400`:** Across 20 finite-sample splits, `rc_cite_neural_crc` achieves mean empirical risks of `0.0217 ± 0.0078` ($\alpha=0.02$), `0.0518 ± 0.0115` ($\alpha=0.05$), and `0.1032 ± 0.0180` ($\alpha=0.10$) — all within `< 1 SE` of $\alpha$ (`guarantee_holds_in_expectation = true`) while blind `train->dev` test risks stay strictly $\le \alpha$ (`0.0167`, `0.0500`, `0.1000`).
4. **FEVER `paper_dev.jsonl` Evidence Scope:** Official `paper_dev.jsonl` ships Wikipedia `[annot_id, ev_id, page_title, sent_id]` pointers rather than full Wikipedia article bodies; `shift_audit.json` therefore labels its two FEVER slices explicitly as `out_of_corpus_scifact_top3_retrieval` and `fever_title_pointer_only`.

---

## License

MIT License — Copyright (c) 2026 Sourodeep Kundu. See [LICENSE](LICENSE).
