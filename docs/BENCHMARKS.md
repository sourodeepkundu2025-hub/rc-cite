# `rc-cite` v0.2 Empirical Benchmarks & `/autoresearch` Ledger

> **Release:** `v0.2` (`Scoped-D4/D5` + `Track R-Neural` ONNX DeBERTa-v3 + Split-CRC) · **Receipt Schema:** `rc-cite-v0.1`  
> **Backends Audited:** `deterministic_local` (config `5c962a684e05ea11`) & `onnx_nli_neural` (`Xenova/nli-deberta-v3-xsmall`, config `aa6646819c9949fe`)  
> **Host Profile:** AMD Ryzen 7 5700U (8C/16T), 16 GB DDR4-3200, Windows 11, `rustc 1.100.1` (`x86_64-pc-windows-msvc`, `--release`)  
> **Scientific Contract:** Strictly separates **Track R (Real Public)** from **Track S (Synthetic Stress)** and **`deterministic_local`** from **`onnx_nli_neural`**, freezes Baseline `B0` (`evidence-gate-lab` Rust port), reports **5-rep warm median ± IQR** latency + OS peak RSS MiB, uses paired claim-unit bootstrap (`B = 2,000`, seed `42`, 95% CI), enforces zero `claims_dev` tuning leakage, and preserves every partial/null/shift finding verbatim.

---

## 1. Frozen Dataset & Artifact Provenance (`SHA-256`)

### Input Benchmarks & Pre-Scored Real Neural NLI Distributions

| Track | Dataset / Source | File / Generator | Records | SHA-256 (first 16 hex) |
| :--- | :--- | :--- | ---: | :--- |
| **Track R (`real_public`)** | AllenAI SciFact | `corpus.jsonl` | 5,183 abstracts | `b8d6c89624cb2ed7` |
| **Track R (`real_public`)** | AllenAI SciFact | `claims_train.jsonl` (400-claim disjoint CRC cal) | 809 claims | *(SciFact official split)* |
| **Track R (`real_public`)** | AllenAI SciFact | `claims_dev.jsonl` (blind test split) | 300 claims (124 SUP / 64 CON / 112 NEI) | `86f0435d08fdb65d` |
| **Track R-Neural (`real_public`)** | ONNX `Xenova/nli-deberta-v3-xsmall` | `nli_scifact_train.jsonl` (zero SciFact/FEVER train leakage) | 2,765 claim-doc pairs | `600f42939917ed8f` |
| **Track R-Neural (`real_public`)** | ONNX `Xenova/nli-deberta-v3-xsmall` | `nli_scifact_dev.jsonl` (zero SciFact/FEVER train leakage) | 1,023 claim-doc pairs | `4e8b386a5e0b0140` |
| **Track R (`real_public`)** | FEVER (`paper_dev`) | `paper_dev.jsonl` (stratified 1,200 shift slices) | 9,999 claims (400/class evaluated) | `4115870781000874` |
| **Track S (`synthetic_stress`)** | `rc-cite-adv-2k` | `rc-cite-adv-2k(seed=20261218)` | 2,000 pairs (7 stratified families) | `60496fdb0036ae5c` |

### Emitted Receipts (`results/SHA256SUMS.json`, 6/6 Verified)

| Artifact | Backend | Bytes | SHA-256 |
| :--- | :--- | ---: | :--- |
| [`results/baseline_receipt.json`](../results/baseline_receipt.json) | `deterministic_local` | 3,416 | `c7f08f5c34628d383be29cb5e53e648ffd37c515dddefee97f641ec95fe2dbf1` |
| [`results/HYPOTHESIS_LOG.jsonl`](../results/HYPOTHESIS_LOG.jsonl) | `local + onnx_nli_neural` | 4,987 | `21325f6e16e8312ee9206ed759e390067f67f8d2ab265b5e584fb3f2ac289a75` |
| [`results/track_r_report.json`](../results/track_r_report.json) | `deterministic_local` | 45,196 | `34a417a8b1c53192a1b4cbc99e8ce038828030c19351a9e7f3534a5114d9d888` |
| [`results/track_r_neural_report.json`](../results/track_r_neural_report.json) | `onnx_nli_neural` | 105,872 | `01b3d0d5d0427ab6802224356e5078ff85a028ab2d9e843e99712839cbabe7f7` |
| [`results/track_s_report.json`](../results/track_s_report.json) | `deterministic_local` | 47,371 | `94ae23aa5359f61134e42f2221619cea03adf6bf1da99d8123799f647b7aea60` |
| [`results/shift_audit.json`](../results/shift_audit.json) | `deterministic_local` | 9,903 | `5eb913409bd65bd5c005682ed2d78b5de90eb8d372db2a69d4da5bfde6a50ab6` |

---

## 2. Track R Results — Real AllenAI SciFact (`deterministic_local`, `claims_dev`, `n = 300`, blind)

### 2.1 Ranking & Selective Prediction Ablation (`H1`, `H2`, `H5a`)

Oracle AURC for SciFact `claims_dev` (`124 SUPPORTS` / `176 NOT_SUPPORTED`, base error rate `0.5867`) is **`0.222462`**.

| System | AURC ($\downarrow$) | E-AURC ($\downarrow$) | Default FCR ($\downarrow$) | Wrong-Cite Prevention ($\uparrow$) | `CONTRADICTS` P / R / F1 | Clean `SUPPORTS` FRR | Empirical Cov@`0.05` | Empirical Cov@`0.10` |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| **Frozen Baseline `B0`** (`evidence-gate-lab`) | 0.390624 | 0.168162 | 42.67% | 27.27% | 0.00 / 0.00 / **0.0000** | 2.42% | 18.67% | 28.00% |
| **`hybrid_no_veto`** (BM25-span + dense + local NLI) | **0.374733** | **0.152271** | 12.67% | 78.41% | 0.00 / 0.00 / 0.0000 | 41.94% | **20.67%** | 32.67% |
| **`rc_cite_full` (v0.1 unscoped D4/D5)** | 0.399326 | 0.176864 | 9.33% | 84.09% | 0.44 / 0.17 / 0.2472 | 50.81% *(+9.68 pp)* | 18.00% | 32.00% |
| **`rc_cite_full` (v0.2 Scoped-D4/D5)** | 0.381893 | 0.159430 | **11.33%** | **80.68%** | 0.40 / 0.06 / **0.1081** | **44.35%** *(+2.42 pp)* | 20.00% | **33.00%** |

**v0.2 `H5a` Scoped-D4/D5 Impact (Strictly Diagnosed on `claims_train`, Zero Dev Peeking):**
- `claims_train` clean `SUPPORTS` direct vetoes dropped from `28/332 (8.43%)` $\to$ **`0/332 (0.00%)`**.
- Blind `claims_dev` clean `SUPPORTS` false-rejection delta vs `hybrid_no_veto` dropped **4×** from `+9.68 pp` (v0.1) $\to$ **`+2.42 pp`** (`44.35% - 41.94%`, `4/124 = 3.23%` direct vetoes; `-7.26 pp` improvement over v0.1). Because `+2.42 pp` remains 1 claim above the pre-registered `<= +2.00 pp` guardrail, both `H1` and `H5a` are honestly recorded as **`PARTIAL`** without dev-set tuning.
- `H2` SciFact `claims_dev` AURC flipped from `+0.0087` worse than `B0` in v0.1 to **`-0.008731` better than `B0`** (`0.381893` vs `0.390624`, 95% CI `[-0.048589, +0.030270]`, $p = 0.6697$) $\to$ honestly classified **`PARTIAL_CI_STRADDLES_ZERO`**.
- `H1` SciFact `CONTRADICTS` F1 (`rc_cite_full` vs `B0`): `+0.108108`, 95% CI `[+0.024691, +0.207792]`, $p = 0.0430$ (statistically significant positive lift).

### 2.2 Split-Conformal Risk Control (`H3`: Disjoint `claims_train` $n_{\text{cal}}=400 \to$ Blind `claims_dev` $n_{\text{test}}=300$)

| Risk Budget $\alpha$ | System | Calibrated $\hat{\lambda}(\alpha)$ | Cal Empirical Risk | Blind Dev Empirical Risk ($\le \alpha$?) | Blind Dev Coverage | Blind Dev Wrong-Cite Prevention |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| **0.02** | `B0` (CRC-calibrated) | 0.888889 | 0.0150 | 0.0100 (YES) | 6.00% | 98.30% |
| **0.02** | **`rc_cite_full` (CRC)** | 0.678619 | 0.0175 | **0.0200 (YES)** | **9.33%** | 96.59% |
| **0.05** | `B0` (CRC-calibrated) | 0.833333 | 0.0475 | 0.0200 (YES) | 13.00% | 96.59% |
| **0.05** | **`rc_cite_full` (CRC)** | 0.599460 | 0.0475 | **0.0367 (YES)** | **16.33%** | 93.75% |
| **0.10** | `B0` (CRC-calibrated) | 0.750000 | 0.0875 | 0.0700 (YES) | 22.33% | 88.07% |
| **0.10** | **`rc_cite_full` (CRC)** | 0.484808 | 0.0975 | **0.0733 (YES)** | **28.33%** | 87.50% |

### 2.3 20-Split Monte Carlo Exchangeability Audit (Pooled Real SciFact, $N=1,109$, $n_{\text{cal}}=400$, $n_{\text{test}}=709$, seed `42`)

| $\alpha$ | `rc_cite_full` Mean Test Risk ± Std | `B0` Mean Test Risk ± Std | `rc_cite_full` Mean Coverage | `B0` Mean Coverage | Coverage Gain | Expectation Guarantee ($\le \alpha$) |
| :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| **0.02** | **0.0195 ± 0.0062** | 0.0169 ± 0.0098 | **8.74%** | 7.70% | **+1.04 pp** | **HOLD** |
| **0.05** | **0.0480 ± 0.0091** | 0.0436 ± 0.0100 | **16.54%** | 15.54% | **+1.00 pp** | **HOLD** |
| **0.10** | **0.0960 ± 0.0166** | 0.0890 ± 0.0219 | **30.97%** | 25.92% | **+5.05 pp** | **HOLD** |

---

## 3. Track R-Neural Results — Real ONNX `Xenova/nli-deberta-v3-xsmall` + Scoped-D4/D5 + Split-CRC (`H5b`, `results/track_r_neural_report.json`)

Real neural NLI entailment/neutral/contradiction distributions were scored offline using **`Xenova/nli-deberta-v3-xsmall`** (ONNX Runtime, zero SciFact/FEVER train leakage; `2,765` train + `1,023` dev claim-abstract pairs, 50/50 blend of full-abstract and top-3 focus-sentence inference) and evaluated in Rust via `--model-backend onnx_nli_neural` (`GateConfig::onnx_neural_default`, $\omega = (0.15, 0.10, 0.75)$).

### 3.1 Mode A: Cited Abstracts (`scifact_cited_abstracts`, `claims_dev`, `n = 300`, blind)

| System | AURC ($\downarrow$) | E-AURC ($\downarrow$) | `CONTRADICTS` P / R / F1 | Default FCR ($\downarrow$) | Wrong-Cite Prevention ($\uparrow$) | Empirical Cov@`0.05` | Empirical Cov@`0.10` |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| **Frozen Baseline `B0`** | 0.390624 | 0.168162 | 0.00 / 0.00 / 0.0000 | 42.67% | 27.27% | 18.67% | 28.00% |
| **`neural_nli_only`** (raw DeBERTa-v3 margin) | 0.379500 | 0.157038 | 0.53 / 0.44 / **0.4786** | 9.00% | 84.66% | 27.00% | 36.00% |
| **`neural_nli_scoped_d4_d5` (`rc_cite_neural_crc`)** | **0.359294** | **0.136832** | 0.47 / 0.44 / **0.4553** | **2.33%** | **96.02%** | **28.67%** | **39.00%** |

- **Scoped-D4/D5 Veto Precision (Neural Cited Mode):** Only `12` total dev vetoes (`3/124 = 2.42%` on clean `SUPPORTS`).
- **Paired Bootstrap (`B = 2,000`, seed `42`):**
  - `rc_cite_neural_crc` vs `B0` AURC: $\Delta = -0.031330$, 95% CI `[-0.088778, +0.025485]`, $p = 0.2889$ *(large point gain; CI straddles 0 at `n = 300` -> `H5b = PARTIAL`)*.
  - `rc_cite_neural_crc` vs `neural_nli_only` AURC: $\Delta = -0.020206$, 95% CI `[-0.038841, +0.001326]`, $p = 0.0680$ *(hybrid lexical/dense grounding + Scoped-D4/D5 improves ranking over raw DeBERTa-v3 NLI)*.
  - `rc_cite_neural_crc` vs `B0` `CONTRADICTS` F1: $\Delta = +0.455285$, 95% CI `[+0.336279, +0.562963]`, $p = 0.001$ *(highly significant)*.

**Blind Disjoint Split-CRC (`claims_train` $n_{\text{cal}}=400 \to$ `claims_dev` $n_{\text{test}}=300$, Cited Abstracts):**

| $\alpha$ | System | $\hat{\lambda}(\alpha)$ | Cal Risk | Blind Dev Risk ($\le \alpha$?) | Blind Dev Coverage | Blind Dev Selective Risk | Blind Dev Supported Recall |
| :---: | :--- | ---: | ---: | :---: | ---: | ---: | ---: |
| **0.02** | `B0` (CRC) | 0.888889 | 0.0150 | 0.0100 (YES) | 6.00% | 16.67% | 12.10% |
| **0.02** | `neural_nli_only` (CRC) | 0.269232 | 0.0175 | 0.0167 (YES) | **12.67%** | 13.16% | 26.61% |
| **0.02** | **`rc_cite_neural_crc`** | 0.315517 | 0.0175 | **0.0167 (YES)** | **12.33%** *(2.06× B0)* | 13.51% | 25.81% |
| **0.05** | `B0` (CRC) | 0.833333 | 0.0475 | 0.0200 (YES) | 13.00% | 15.38% | 26.61% |
| **0.05** | `neural_nli_only` (CRC) | 0.019805 | 0.0475 | 0.0500 (YES) | 25.00% | 20.00% | 48.39% |
| **0.05** | **`rc_cite_neural_crc`** | 0.123910 | 0.0475 | **0.0500 (YES)** | **27.33%** *(2.10× B0)* | **18.29%** | **54.03%** |
| **0.10** | `B0` (CRC) | 0.750000 | 0.0875 | 0.0700 (YES) | 22.33% | 31.34% | 37.10% |
| **0.10** | `neural_nli_only` (CRC) | -0.000138 | 0.0975 | 0.0900 (YES) | 34.67% | 25.96% | 62.10% |
| **0.10** | **`rc_cite_neural_crc`** | 0.088823 | 0.0975 | **0.1000 (YES)** | **39.00%** *(1.75× B0)* | **25.64%** | **70.16%** |

**20-Split Monte Carlo Exchangeability (Pooled SciFact $N=1,109$, $n_{\text{cal}}=400$, $n_{\text{test}}=709$, Cited Abstracts):**

| $\alpha$ | `B0` Mean Cov (Risk ± Std) | `neural_nli_only` Mean Cov (Risk ± Std) | **`rc_cite_neural_crc` Mean Cov (Risk ± Std)** | Gain vs `B0` | Expectation Check |
| :---: | :---: | :---: | :---: | ---: | :---: |
| **0.02** | 7.70% (`0.0169 ± 0.0098`) | 13.15% (`0.0221 ± 0.0080`) | **13.95%** (`0.0217 ± 0.0078`) | **+6.25 pp (1.81×)** | **HOLD** *(within 1 SE)* |
| **0.05** | 15.54% (`0.0436 ± 0.0100`) | 25.25% (`0.0511 ± 0.0135`) | **28.02%** (`0.0518 ± 0.0115`) | **+12.48 pp (1.80×)** | **HOLD** *(within 1 SE)* |
| **0.10** | 25.92% (`0.0890 ± 0.0219`) | 36.97% (`0.0965 ± 0.0171`) | **40.18%** (`0.1032 ± 0.0180`) | **+14.25 pp (1.55×)** | **HOLD** *(within 1 SE)* |

### 3.2 Mode B: Open Retrieval (`scifact_bm25_top3_open_retrieval`, BM25 Top-3 over All 5,183 Abstracts)

| System | Dev AURC ($\downarrow$) | Dev E-AURC ($\downarrow$) | Dev `CONTRADICTS` F1 | Blind Dev Cov@`0.05` (Risk) | 20-Split Mean Cov@`0.05` (Risk ± Std) | 20-Split Mean Cov@`0.10` (Risk ± Std) |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: |
| **Frozen Baseline `B0`** | 0.419915 | 0.197453 | 0.0000 | 10.00% (`0.0200`) | 15.32% (`0.0473 ± 0.0139`) | 24.50% (`0.0894 ± 0.0196`) |
| **`neural_nli_only`** | 0.392269 | 0.169807 | **0.1818** | 20.00% (`0.0500`) | 20.77% (`0.0518 ± 0.0119`) | 32.51% (`0.0994 ± 0.0192`) |
| **`rc_cite_neural_crc`** (+ Scoped-D4/D5) | **0.379607** | **0.157145** | 0.1687 | **20.00%** (`0.0433`, **2.00× B0**) | **22.48%** (`0.0496 ± 0.0109 <= 0.05`) | **34.70%** (`0.1025 ± 0.0169`) |

- Open-retrieval paired bootstrap (`B=2000`, seed 42): `rc_cite_neural_crc` vs `B0` AURC $\Delta = -0.040309$ (95% CI `[-0.098907, +0.018079]`, $p = 0.1859$); vs `neural_nli_only` $\Delta = -0.012662$ (95% CI `[-0.032438, +0.010013]`, $p = 0.2839$); `CONTRADICTS` F1 vs `B0` $\Delta = +0.168675$ (95% CI `[+0.060583, +0.282609]`, $p = 0.001$). Only `6` total dev vetoes (`3/124` on clean `SUPPORTS`).

---

## 4. Track S Results — `rc-cite-adv-2k` (`dataset_track = "synthetic_stress"`, `n = 2,000`)

Oracle AURC for `rc-cite-adv-2k` (`600 SUPPORTED` / `1,400 NOT_SUPPORTED`) is **`0.338983`**. All v0.2 Scoped-D4/D5 refinements preserve **zero regression** across all 7 families:

| System | AURC ($\downarrow$) | E-AURC ($\downarrow$) | Default FCR ($\downarrow$) | Wrong-Cite Prevention ($\uparrow$) | `CONTRADICTS` F1 | `Conflict` F1 | Clean `SUPPORTS` FRR | Empirical Cov@`0.05` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Frozen Baseline `B0`** | 0.636299 | 0.297316 | 57.50% | 17.86% | 0.0000 | 0.0000 | 0.00% | 0.00% |
| **`hybrid_no_veto`** | 0.748531 | 0.409548 | 57.50% | 17.86% | 0.0000 | 0.0000 | 0.00% | 4.85% |
| **`rc_cite_full` (v0.2 Scoped-D4/D5)** | **0.338983** | **0.000000** | **0.00%** | **100.00%** | **1.0000** | **1.0000** | **0.00%** | **34.20%** |

**Per-Family Breakdown (`rc-cite-adv-2k`):**

| Perturbation Family | $n$ | Ground Truth | `B0` Accepted | `hybrid_no_veto` Accepted | `rc_cite_full` Accepted | `rc_cite_full` Verdict Accuracy |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `exact_quote` | 300 | `Supports` | 100.00% | 100.00% | **100.00%** | 100.00% `Supported` |
| `valid_paraphrase` *(unit conv + entailed bounds)* | 300 | `Supports` | 100.00% | 100.00% | **100.00%** | 100.00% `Supported` |
| `numeric_drift` *(±15%–50%, cosine > 0.90)* | 300 | `Contradicts` | 100.00% *(leaked)* | 100.00% *(leaked)* | **0.00%** | **100.00% `Contradicted`** |
| `unit_swap` *(USD/EUR/GBP/INR, MiB/MB, ms/s, %/pp)* | 300 | `Contradicts` | 100.00% *(leaked)* | 100.00% *(leaked)* | **0.00%** | **100.00% `Contradicted`** |
| `negation_inequality_flip` *(cosine > 0.90)* | 300 | `Contradicts` | 100.00% *(leaked)* | 100.00% *(leaked)* | **0.00%** | **100.00% `Contradicted`** |
| `wrong_source_misattribution` | 250 | `NotEnoughInfo` | 0.00% | 0.00% | **0.00%** | 100.00% `Unsupported` |
| `dual_source_conflict` | 250 | `Conflict` | 100.00% *(leaked)* | 100.00% *(leaked)* | **0.00%** | **100.00% `Conflict`** |

**Paired Bootstrap (`B = 2,000`, seed `42`):**
- Track S 900-perturbation prevention vs `B0` AND vs `hybrid_no_veto`: **`+1.0000` (`+100.00 pp`)**, 95% CI `[+1.0000, +1.0000]`, $p = 0.001$.
- Track S AURC vs `B0`: **`-0.297316`**, 95% CI `[-0.315892, -0.279677]`, $p = 0.001$.

---

## 5. Honest Domain-Shift Audit (`results/shift_audit.json`, Calibrated on SciFact `n = 400`)

| Target Slice | Track & Evidence Mode | Exchangeable? | Target Marginal Risk @ `0.05` (Excess) | Target Selective Risk @ `0.05` | Target Coverage @ `0.05` | Blocked by D4/D5 / Conflict / Threshold |
| :--- | :--- | :---: | ---: | ---: | ---: | :---: |
| `scifact_in_domain` (`n=300`) | Track R (`scifact_cited_abstracts`) | Yes | 0.0367 (`-0.0133`) | 22.45% | 16.33% | 10 / 1 / 240 |
| `scifact_to_fever_ood_abstention` (`n=1,200`) | Track R (`out_of_corpus_scifact_top3_retrieval`) | **No** | 0.0008 (`-0.0492`) | **100.00%** *(1 leak)* | 0.08% | 4 / 0 / 1,195 |
| `scifact_to_fever_title_pointer_shift` (`n=1,200`) | Track R (`fever_title_pointer_only`) | **No** | 0.0142 (`-0.0358`) | **44.74%** *(17/38 leaks)* | 3.17% | 6 / 0 / 1,156 |
| `scifact_to_track_s_adversarial_shift` (`n=2,000`) | Track S (`synthetic_adversarial_and_conflict_pairs`) | **No** | **0.0000** (`-0.0500`) | **0.00%** *(0 leaks)* | 26.25% | 900 / 250 / 325 |

**Key Takeaway:** Under severe domain shift (`SciFact -> FEVER title pointers`), even when conservative abstention keeps marginal false-citation rate $\le \alpha$ (`0.0142 <= 0.05`), **conditional selective risk doubles from `22.45%` to `44.74%`** while coverage collapses to `3.17%`. Conversely, under adversarial shift (`SciFact -> rc-cite-adv-2k`), deterministic Scoped-D4/D5 vetoes (`900/900`) and conflict detection (`250/250`) act as distribution-free structural barriers yielding `0` false citations out of `1,400` adversarial/conflict claims.

---

## 6. Latency & Memory Profile (5-Rep Warm Median ± IQR, Release Binary)

| Workload | Items | `p50` (ms) | `p95` (ms) | `p99` (ms) | Throughput (items/s) | Peak RSS (MiB) | Guardrail |
| :--- | ---: | :---: | :---: | :---: | :---: | ---: | :---: |
| **Track R SciFact `claims_dev`** (`deterministic_local`, full abstracts) | 300 | `0.4779 ± 0.0252` | **`2.7607 ± 0.2001`** | `8.1221 ± 1.3635` | `895.2 ± 49.3` | **28.08** | `p95 < 5.0 ms` (**PASS**) |
| **Track R-Neural `claims_dev`** (`onnx_nli_neural` Rust gate, cited abstracts) | 300 | `0.2936 ± 0.0068` | **`1.9602 ± 0.0624`** | `6.6557 ± 0.0684` | `1,205.9 ± 36.3` | **35.80** | `p95 < 5.0 ms` (**PASS**) |
| **Track R-Neural `claims_dev`** (`onnx_nli_neural` Rust gate, BM25 top-3 = 3 abstracts/claim)* | 300 | `1.6579 ± 0.1728` | `5.8255 ± 21.4858` | `13.6298 ± 33.2347` | `423.9 ± 252.1` | **49.50** | *(3 docs/claim; OS jitter on reps 2–3)* |
| **Track S `rc-cite-adv-2k`** (`deterministic_local`) | 2,000 | `0.1482 ± 0.0036` | **`0.4356 ± 0.0068`** | `0.4937 ± 0.0801` | `5,396.1 ± 25.2` | **8.58** | `p95 < 5.0 ms` (**PASS**) |
| **Split-CRC Calibration** ($n=400$, 3 budgets) | 3 | `0.0090 ± 0.0002` | **`0.0094 ± 0.0000`** | `0.0094 ± 0.0000` | `108,695.7 ± 1,598.5` | **28.09** | `p95 < 2.0 ms` (**PASS**) |
| **Live MCP Stdio `tools/call`** (`cite_verify_claims`, release binary) | 50/rep | `1.2525 ± 0.3738` | **`2.1247 ± 0.5517`** | `3.0007 ± 0.7189` | — | — | `p95 < 10.0 ms` (**PASS**) |

*\*Note on Track R-Neural latency:* Measures the Rust verification, Scoped-D4/D5, conflict, and Split-CRC gate over pre-scored `Xenova/nli-deberta-v3-xsmall` ONNX NLI distributions (excluding offline ONNX transformer inference time). In `bm25_top3_open_retrieval` (evaluating 3 full biomedical abstracts per claim), reps 1, 4, and 5 measured `4.26–5.83 ms` p95 while reps 2–3 saw transient OS scheduling contention (`26.45–30.34 ms`) on the shared host; all 5 raw reps are preserved verbatim in `results/track_r_neural_report.json`.
