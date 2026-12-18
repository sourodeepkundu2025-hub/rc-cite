# `rc-cite` v0.3 Empirical Benchmarks & `/autoresearch` Ledger

> **Release:** `v0.3` (Gate 6 Theorem-1, Single-Engine Neural Verdict, Conflict Satisfiability & Statistical Hardening) · **Protocol Version:** `rc-cite-v0.3` · **Code Commit:** `8f9a864e2e22ccbb69a095581efc6165c6aef8e8`  
> **Backends Audited:** `deterministic_local` (config `5c962a684e05ea11`) & `onnx_nli_neural` (`Xenova/nli-deberta-v3-xsmall`, `onnx/model_quantized.onnx`, upstream `cross-encoder/nli-deberta-v3-xsmall` trained on SNLI+MNLI, config `aa6646819c9949fe`)  
> **Host Profile:** AMD Ryzen 7 5700U (8C/16T), 16 GB DDR4-3200, Windows 11, `rustc 1.100.1` (`x86_64-pc-windows-msvc`, `--release`)  
> **Scientific Contract:** Strictly separates **Track R (Real Public)** from **Track S (Synthetic Stress)** and **`deterministic_local`** from **`onnx_nli_neural`**, freezes Baseline `B0`, enforces exact IEEE-754 Split-CRC matching live `GateEngine`, reports **5-rep warm median ± IQR** latency + OS peak RSS (MiB) across every workload, uses `B = 10,000` paired bootstrap (seed `42`) + exact two-sided McNemar tests + Holm-Bonferroni adjustment, runs uncontaminated held-out `M = 200` Split-CRC (`ddof = 1`), and preserves every partial/null/shift finding verbatim.

---

## 1. Frozen Dataset & Artifact Provenance (`SHA-256`)

### Input Benchmarks & Pre-Scored Real Neural NLI Distributions

| Track | Dataset / Source | File / Generator | Records | SHA-256 (first 16 hex) |
| :--- | :--- | :--- | ---: | :--- |
| **Track R (`real_public`)** | AllenAI SciFact | `corpus.jsonl` | 5,183 abstracts | `b8d6c89624cb2ed7` |
| **Track R (`real_public`)** | AllenAI SciFact | `claims_train.jsonl` (400-claim disjoint CRC cal) | 809 claims | *(SciFact official split)* |
| **Track R (`real_public`)** | AllenAI SciFact | `claims_dev.jsonl` (blind test split) | 300 claims (124 SUP / 64 CON / 112 NEI) | `86f0435d08fdb65d` |
| **Track R-Neural (`real_public`)** | ONNX `Xenova/nli-deberta-v3-xsmall` (`onnx/model_quantized.onnx`) | `nli_scifact_train.jsonl` (SNLI+MNLI; zero SciFact/FEVER leakage) | 2,765 claim-doc pairs | `600f42939917ed8f` |
| **Track R-Neural (`real_public`)** | ONNX `Xenova/nli-deberta-v3-xsmall` (`onnx/model_quantized.onnx`) | `nli_scifact_dev.jsonl` (SNLI+MNLI; zero SciFact/FEVER leakage) | 1,023 claim-doc pairs | `4e8b386a5e0b0140` |
| **Track R (`real_public`)** | FEVER (`paper_dev`) | `paper_dev.jsonl` (stratified 1,200 shift slices) | 9,999 claims (400/class evaluated) | `4115870781000874` |
| **Track S (`synthetic_stress`)** | `rc-cite-adv-2k` | `rc-cite-adv-2k(seed=20261218)` | 2,000 pairs (7 stratified families) | `60496fdb0036ae5c` |

### Emitted Receipts (`results/SHA256SUMS.json`, 7/7 Verified at `git_sha = 8f9a864e`)

| Artifact | Backend | Bytes | SHA-256 |
| :--- | :--- | ---: | :--- |
| [`results/baseline_receipt.json`](../results/baseline_receipt.json) | `deterministic_local` | 3,647 | `405e79ad51ab11fed44c10e914e64b7288d6992133178c1fec2a211e71b548d5` |
| [`results/HYPOTHESIS_LOG.jsonl`](../results/HYPOTHESIS_LOG.jsonl) | `local + onnx_nli_neural` | 5,169 | `b032961cd141830248de489f43fe4618049fd4aa0bf1dbb388d9a66de803497d` |
| [`results/track_r_report.json`](../results/track_r_report.json) | `deterministic_local` | 52,933 | `bfc4a18f369550744397a44a1e3829c8a09d9bde95c68eaa466f365c854312fe` |
| [`results/track_r_neural_report.json`](../results/track_r_neural_report.json) | `onnx_nli_neural` | 175,237 | `28c90cec2b51a1f5c2379dd6b2b7921800a935083d66df5d6fa3dc975744c613` |
| [`results/track_s_report.json`](../results/track_s_report.json) | `deterministic_local` | 47,639 | `7ead738f6078075eeefaa6be1e85f22a3adfd8584e2a36c0539810561e9e7747` |
| [`results/shift_audit.json`](../results/shift_audit.json) | `deterministic_local` | 9,903 | `6d6e589377ac9f6bf62fd740a06ad8b2dec1dc5879786681923601706c6ab26a` |
| [`results/mcp_latency_receipt.json`](../results/mcp_latency_receipt.json) | `deterministic_local` | 898 | `edfaa3e75cd7e449afebc614d0bc139e4bb87f72c53ab0349a5df9b5622e7a57` |

---

## 2. Track R Results — Real AllenAI SciFact (`deterministic_local`, `claims_dev`, `n = 300`, blind)

### 2.1 Ranking & Selective Prediction Ablation (`H1`, `H2`, `H5a`)

Oracle AURC for SciFact `claims_dev` (`124 SUPPORTS` / `176 NOT_SUPPORTED`, base error rate `0.5867`) is **`0.222462`**.

| System | AURC ($\downarrow$) | E-AURC ($\downarrow$) | Default FCR ($\downarrow$) | Wrong-Cite Prevention ($\uparrow$) | `CONTRADICTS` P / R / F1 | Clean `SUPPORTS` FRR | Empirical Cov@`0.05` | Empirical Cov@`0.10` |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| **Frozen Baseline `B0`** (`word_coverage >= 0.40`) | 0.390624 | 0.168162 | 42.67% | 27.27% | 0.00 / 0.00 / 0.0000 | 2.42% | 18.67% | 28.00% |
| **`hybrid_no_veto`** (BM25+ + 256-d cosine + local NLI) | **0.374733** | **0.152271** | 12.67% | 78.41% | 0.00 / 0.00 / 0.0000 | 41.94% | **20.67%** | 32.67% |
| **`rc_cite_full` (v0.1 unscoped D4/D5)** | 0.399326 | 0.176864 | 9.33% | 84.09% | 0.44 / 0.17 / 0.2472 | 50.81% *(+9.68 pp)* | 18.00% | 32.00% |
| **`rc_cite_full` (v0.3 Scoped-D4/D5)** | 0.381893 | 0.159430 | **11.33%** | **80.68%** | 0.40 / 0.06 / **0.1081** | **44.35%** *(+2.42 pp)* | 20.00% | **33.00%** |

**Exact `B = 10,000` Bootstraps, McNemar & Holm-Bonferroni (`track_r_report.json`):**
- **Scoped-D4/D5 Biomedical FRR (`H5a`, zero dev peeking):** `claims_train` clean `SUPPORTS` direct vetoes `28/332 -> 0/332 (0.00%)`; blind `claims_dev` clean `SUPPORTS` direct vetoes **`4/124 = 3.23%`** (`95% CI [0.81%, 6.45%]`), FRR delta vs `hybrid_no_veto` **`+2.42 pp`** (`95% CI [0.00, +5.65 pp]`, $p = 0.0950$; down 4× from `+9.68 pp` in v0.1). Honestly classified **`PARTIAL`** (1 claim shy of `<= +2.00 pp`). Scoping trades local `CONTRADICTS` F1 (`0.2472 -> 0.1081`; v0.3 `0.1081` vs `B0 = 0.0000` yields raw $p = 0.0374$, $p_{\text{HB}} = 0.0748$ NS) and `+0.0072` AURC vs `hybrid_no_veto` for 4× fewer false biomedical vetoes.
- **`H2` Local AURC vs `B0`:** $\Delta = -0.008731$, `95% CI [-0.049656, +0.031181]`, $p = 0.6665$, $p_{\text{HB}} = 0.6665$ (**`PARTIAL_CI_STRADDLES_ZERO`**).
- **Blind Split-CRC Coverage vs `B0` (Holm-Bonferroni Significant!):**
  - Cov@`0.05`: **`16.33%` vs `11.00%`** (`+5.33 pp`, exact McNemar `b=24, c=8`, **$p = 0.0070 \to p_{\text{HB}} = 0.0280$**).
  - Cov@`0.10`: **`28.33%` vs `22.33%`** (`+6.00 pp`, exact McNemar `b=31, c=13`, **$p = 0.0096 \to p_{\text{HB}} = 0.0287$**).

### 2.2 Split-Conformal Risk Control (`H3`: Disjoint `claims_train` $n_{\text{cal}}=400 \to$ Blind `claims_dev` $n_{\text{test}}=300$)

| Risk Budget $\alpha$ | System | Exact $\hat{\lambda}(\alpha)$ (`f64`) | Cal Risk | Blind Dev Risk ($\le \alpha$?) | Blind Dev Coverage | Blind Dev Selective Risk | Blind Dev WCP |
| :---: | :--- | ---: | ---: | :---: | ---: | ---: | ---: |
| **0.02** | `B0` (CRC) | `8/9` (`0.888889`) | 0.0150 | 0.0100 (YES) | 6.00% | 16.67% | 98.30% |
| **0.02** | **`rc_cite_full` (CRC)** | `0.678619` | 0.0175 | **0.0200 (YES)** | **9.33%** | 21.43% | 96.59% |
| **0.05** | `B0` (CRC) | `5/6` (`0.833333...`) | 0.0475 | 0.0167 (YES) | 11.00% | 15.15% | 97.16% |
| **0.05** | **`rc_cite_full` (CRC)** | `0.599460` | 0.0475 | **0.0367 (YES)** | **16.33%** *(+5.33 pp)* | 22.45% | 93.75% |
| **0.10** | `B0` (CRC) | `0.750000` | 0.0875 | 0.0700 (YES) | 22.33% | 31.34% | 88.07% |
| **0.10** | **`rc_cite_full` (CRC)** | `0.484808` | 0.0975 | **0.0733 (YES)** | **28.33%** *(+6.00 pp)* | 25.88% | 87.50% |

### 2.3 Uncontaminated Held-Out `M = 200` Split-CRC (`claims_dev` ONLY, $n_{\text{cal}}=150$, $n_{\text{test}}=150$, `ddof = 1`, seed `42`)

Zero `claims_train` overlap (100% independent of Scoped-D4/D5 rule engineering):

| $\alpha$ | `rc_cite_full` Mean Risk ± SD (SE, $z$) | `B0` Mean Risk ± SD (SE, $z$) | `rc_cite_full` Mean Cov | `B0` Mean Cov | Expectation Check |
| :---: | :---: | :---: | ---: | ---: | :---: |
| **0.02** | **1.86% ± 1.54%** (`SE 0.11%, z=-1.29`) | 1.83% ± 1.39% (`SE 0.10%, z=-1.76`) | 8.29% | 10.24% | **HOLD** |
| **0.05** | **4.57% ± 2.42%** (`SE 0.17%, z=-2.54`) | 3.99% ± 2.16% (`SE 0.15%, z=-6.62`) | **18.48%** | 16.15% | **HOLD** |
| **0.10** | **9.62% ± 3.35%** (`SE 0.24%, z=-1.62`) | 8.66% ± 3.33% (`SE 0.24%, z=-5.68`) | **32.39%** | 26.02% | **HOLD** |

---

## 3. Track R-Neural Results — Real ONNX `Xenova/nli-deberta-v3-xsmall` + Scoped-D4/D5 + Split-CRC (`H5b`, `results/track_r_neural_report.json`)

Scored offline via [`scripts/score_scifact_onnx_nli.py`](scripts/score_scifact_onnx_nli.py) using INT8 quantized **`onnx/model_quantized.onnx`** (upstream `cross-encoder/nli-deberta-v3-xsmall`, trained on SNLI + MNLI with zero SciFact/FEVER train leakage; `2,765` train + `1,023` dev pairs, 50/50 blend of full-abstract and top-3 focus-sentence distributions). Single-engine `GateEngine` (`ModelBackend::OnnxNeural`, $\omega = (0.15, 0.10, 0.75)$) natively emits `Verdict::Contradicted` with zero CLI-only overrides.

### 3.1 Mode A: Cited Abstracts (`scifact_cited_abstracts`, `claims_dev`, `n = 300`, blind)

| System | AURC ($\downarrow$) | E-AURC ($\downarrow$) | `CONTRADICTS` P / R / F1 | Blind Cov@`0.02` (Risk) | Blind Cov@`0.05` (Risk) | Blind Cov@`0.10` (Risk) |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: |
| **Frozen Baseline `B0`** | 0.390624 | 0.168162 | 0.00 / 0.00 / 0.0000 | 6.00% (`0.0100`) | 11.00% (`0.0167`) | 22.33% (`0.0700`) |
| **`neural_nli_only`** (raw DeBERTa-v3 margin) | 0.379500 | 0.157038 | 0.53 / 0.44 / **0.4786** | 12.67% (`0.0167`) | 25.00% (`0.0500`) | 34.67% (`0.0900`) |
| **`neural_hybrid_no_veto`** (NLI + BM25+ + cosine) | **0.347913** | **0.125451** | 0.53 / 0.44 / **0.4786** | **13.00%** (`0.0167`) | 26.00% (`0.0400`) | **39.33%** (`0.0933`) |
| **`rc_cite_neural_crc`** (+ Scoped-D4/D5) | 0.359294 | 0.136832 | 0.47 / 0.44 / 0.4553 | 12.33% (`0.0167`) | **27.33%** (`0.0500`) | 39.00% (`0.1000`) |

- **Exact Scoped-D4/D5 Confusion Matrix Delta (Cited):** `12` total dev vetoes (`3` `SUPPORTS`, `3` `NEI`, `6` `CONTRADICTS`). Relative to `neural_nli_only` (`TP=28, FP=25`), Scoped-D4/D5 yields `TP=28, FP=31` (`+0` new TPs, `+6` FPs = `3 SUPPORTS + 3 NEI`; clean direct veto rate `3/124 = 2.42%`, `95% CI [0.00%, 5.65%]`). At matched CRC risk $\alpha = 0.05$, both `neural_nli_only` and `rc_cite_neural_crc` achieve identical `91.48%` (`161/176`) wrong-citation prevention, while `rc_cite_neural_crc` raises blind coverage `25.00% -> 27.33%` (recall `48.39% -> 54.03%`).
- **Matched Statistical Tests (`B = 10,000` Bootstrap + Exact McNemar + Holm-Bonferroni, 12-test family):**
  - `Cov@0.05` (`rc_cite_neural_crc` vs `B0`): **`+16.33 pp`** (`27.33% vs 11.00%`, **`2.48×`**), `95% CI [+11.00, +21.67 pp]`, McNemar `b=62, c=13`, **$p < 10^{-6}, p_{\text{HB}} < 10^{-6}$ (SIG)**.
  - `Cov@0.10` (`rc_cite_neural_crc` vs `B0`): **`+16.67 pp`** (`39.00% vs 22.33%`, `1.75×`), `95% CI [+10.67, +22.67 pp]`, McNemar `b=73, c=23`, **$p < 10^{-6}, p_{\text{HB}} < 10^{-6}$ (SIG)**.
  - `CONTRADICTS` F1 vs `B0`: `rc_cite_neural_crc` `+0.4553` (`95% CI [+0.3396, +0.5608]`, **$p = 0.0002, p_{\text{HB}} = 0.0020$ SIG**); `neural_nli_only` `+0.4786` (`95% CI [+0.3604, +0.5854]`, **$p = 0.0002, p_{\text{HB}} = 0.0020$ SIG**).
  - `Cov@0.05` vs `neural_nli_only`: `+2.33 pp` (`95% CI [-0.33, +5.33 pp]`, McNemar `p = 0.167, p_HB = 0.668` NS); `Cov@0.10` vs `neural_nli_only`: `+4.33 pp` (`95% CI [+0.33, +8.67 pp]`, boot `p = 0.0486`, McNemar `p = 0.0596, p_HB = 0.477` NS).
  - `AURC` comparisons: `rc_cite_neural_crc` vs `B0` `-0.0313` (`[-0.0900, +0.0251]`, $p = 0.275, p_{\text{HB}} = 0.825$ NS); `neural_hybrid_no_veto` vs `B0` `-0.0427` (`[-0.0989, +0.0124]`, $p = 0.129, p_{\text{HB}} = 0.646$ NS); `rc_cite_neural_crc` vs `neural_nli_only` `-0.0202` (`[-0.0393, +0.0012]`, $p = 0.063, p_{\text{HB}} = 0.477$ NS); `rc_cite_neural_crc` vs `neural_hybrid_no_veto` `+0.0114` (`[-0.0005, +0.0265]`, $p = 0.062, p_{\text{HB}} = 0.477$ NS).

**Uncontaminated Held-Out `M = 200` Split-CRC (`claims_dev` ONLY, $n_{\text{cal}}=150$, $n_{\text{test}}=150$, `ddof = 1`, Cited Abstracts):**

| $\alpha$ | `B0` Cov (Risk ± SD, $z$) | `neural_nli_only` Cov (Risk ± SD, $z$) | `neural_hybrid_no_veto` Cov (Risk ± SD, $z$) | **`rc_cite_neural_crc` Cov (Risk ± SD, $z$)** | Check |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0.02** | 10.24% (`1.83% ± 1.39%`, `-1.76`) | **12.85%** (`1.83% ± 1.60%`, `-1.47`) | 12.79% (`1.84% ± 1.59%`, `-1.45`) | 12.12% (`1.84% ± 1.59%`, `-1.45`) | **HOLD** |
| **0.05** | 16.15% (`3.99% ± 2.16%`, `-6.62`) | 23.07% (`4.67% ± 2.35%`, `-2.01`) | **25.96%** (`4.69% ± 2.58%`, `-1.72`) | 25.06% (`4.66% ± 2.51%`, `-1.94`) | **HOLD** |
| **0.10** | 26.02% (`8.66% ± 3.33%`, `-5.68`) | 34.86% (`9.53% ± 3.01%`, `-2.19`) | **39.55%** (`9.82% ± 3.49%`, `-0.74`) | 38.43% (`9.82% ± 3.62%`, `-0.69`) | **HOLD** |

*(Caveated pooled `M = 200` train+dev check [`n_cal=400/n_test=709`, containing 72.95% `claims_train`]: `rc_cite_neural_crc` achieves `13.08%` cov at `2.00% ± 0.92%` [`z=+0.00`], `27.08%` cov at `4.99% ± 1.45%` [`z=-0.12`], and `39.43%` cov at `9.90% ± 2.04%` [`z=-0.71`].)*

### 3.2 Mode B: Open Retrieval (`scifact_bm25_top3_open_retrieval`, BM25 Top-3 over All 5,183 Abstracts)

| System | Dev AURC ($\downarrow$) | Dev E-AURC ($\downarrow$) | Dev `CONTRADICTS` F1 | Blind Cov@`0.02` (Risk) | Blind Cov@`0.05` (Risk) | Blind Cov@`0.10` (Risk) | Uncontaminated `M=200` Cov@`0.05` (Risk ± SD) |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: | :---: |
| **Frozen Baseline `B0`** | 0.419915 | 0.197453 | 0.0000 | 6.67% (`0.0133`) | 10.00% (`0.0200`) | 18.33% (`0.0567`) | 15.47% (`4.17% ± 2.04%`) |
| **`neural_nli_only`** | 0.392269 | 0.169807 | **0.1818** | 10.67% (`0.0100`) | 20.00% (`0.0500`) | 28.67% (`0.1000`) | 18.62% (`4.42% ± 2.28%`) |
| **`neural_hybrid_no_veto`** | **0.364659** | **0.142197** | **0.1818** | **12.33%** (`0.0167`) | **20.33%** (`0.0433`) | **34.00%** (`0.1033`) | **20.62%** (`4.25% ± 2.14%`) |
| **`rc_cite_neural_crc`** (+ Scoped-D4/D5) | 0.378663 | 0.156201 | 0.1707 | 11.67% (`0.0167`) | 20.00% (`0.0433`, **2.00× B0**) | 32.67% (`0.1033`) | 19.80% (`4.25% ± 2.14%`) |

- **Open-Retrieval Statistical Summary (`B = 10,000` + McNemar + Holm-Bonferroni):**
  - Only `5` total dev vetoes (`2/124 = 1.61%` on `SUPPORTS`, `3` `NEI`, `0` `CONTRADICTS`).
  - `Cov@0.05` vs `B0`: **`+10.00 pp`** (`20.00% vs 10.00%`, exact McNemar `b=47, c=17`, **$p = 0.00023, p_{\text{HB}} = 0.0025$ SIG**) at risk `0.0433 <= 0.05`.
  - `Cov@0.10` vs `B0`: **`+14.33 pp`** (`32.67% vs 18.33%`, exact McNemar `b=66, c=23`, **$p = 0.000006, p_{\text{HB}} = 0.000072$ SIG**; single-split empirical risk `0.1033` slightly above `0.1000`, while `M = 200` uncontaminated dev mean risk is `9.77% ± 3.50%`, `z = -0.94 <= 0`).
  - `CONTRADICTS` F1 vs `B0`: `0.1707` (`p = 0.0016, p_HB = 0.0160` SIG); `neural_nli_only`: `0.1818` (`p = 0.0016, p_HB = 0.0160` SIG).
  - `AURC`: `neural_hybrid_no_veto` vs `B0` `-0.0553` (`[-0.1117, -0.0007]`, raw `p = 0.0490`, `p_HB = 0.343` NS); `rc_cite_neural_crc` vs `B0` `-0.0413` (`[-0.1010, +0.0169]`, `p = 0.169, p_HB = 0.843` NS); `rc_cite_neural_crc` vs `neural_nli_only` `-0.0136` (`p = 0.241, p_HB = 0.962` NS).

---

## 4. Track S Results — `rc-cite-adv-2k` (`dataset_track = "synthetic_stress"`, `n = 2,000`)

Oracle AURC for `rc-cite-adv-2k` (`600 SUPPORTED` / `1,400 NOT_SUPPORTED`) is **`0.338983`**. All v0.3 Theorem-1 & conflict-satisfiability fixes preserve **100% perfection** across all 7 families:

| System | AURC ($\downarrow$) | E-AURC ($\downarrow$) | Default FCR ($\downarrow$) | Wrong-Cite Prevention ($\uparrow$) | `CONTRADICTS` F1 | `Conflict` F1 | Clean `SUPPORTS` FRR | Empirical Cov@`0.05` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Frozen Baseline `B0`** | 0.636299 | 0.297316 | 57.50% | 17.86% | 0.0000 | 0.0000 | 0.00% | 0.00% |
| **`hybrid_no_veto`** | 0.748531 | 0.409548 | 57.50% | 17.86% | 0.0000 | 0.0000 | 0.00% | 4.85% |
| **`rc_cite_full` (v0.3 Scoped-D4/D5)** | **0.338983** | **0.000000** | **0.00%** | **100.00%** | **1.0000** | **1.0000** | **0.00%** | **34.20%** |

**Paired Bootstrap (`B = 10,000`, seed `42`):**
- Track S 900-perturbation prevention vs `B0` AND vs `hybrid_no_veto`: **`+1.0000` (`+100.00 pp`)**, `95% CI [+1.0000, +1.0000]`, $p = 0.0002$ (Monte Carlo floor $2/(B+1)$).
- Track S AURC vs `B0`: **`-0.297316`**, `95% CI [-0.3159, -0.2790]`, $p = 0.0002$.

---

## 5. Honest Domain-Shift Audit (`results/shift_audit.json`, Standalone `deterministic_local`, Calibrated on SciFact `n = 400`)

> **Backend Scope Note:** All four slices below evaluate the standalone **`deterministic_local`** verifier (`\hat{\lambda}(0.05) = 0.599460`). FEVER `paper_dev.jsonl` provides Wikipedia page-title pointers rather than full Wikipedia article bodies; `scifact_to_fever_ood_abstention` retrieves top-3 unweighted lexical-overlap SciFact abstracts, and `scifact_to_fever_title_pointer_shift` feeds normalized title strings (`"Wikipedia article pointer: {title}."`) containing no propositional prose.

| Target Slice | Track & Evidence Mode | Exchangeable? | Target Marginal Risk @ `0.05` (Excess) | Target Selective Risk @ `0.05` | Target Coverage @ `0.05` | Blocked by D4/D5 / Conflict / Threshold |
| :--- | :--- | :---: | ---: | ---: | ---: | :---: |
| `scifact_in_domain` (`n=300`) | Track R (`scifact_cited_abstracts`) | Yes | 0.0367 (`-0.0133`) | 22.45% | 16.33% | 10 / 1 / 240 |
| `scifact_to_fever_ood_abstention` (`n=1,200`) | Track R (`out_of_corpus_scifact_top3_retrieval`) | **No** | 0.0008 (`-0.0492`) | **100.00%** *(1 leak)* | 0.08% | 2 / 0 / 1,197 |
| `scifact_to_fever_title_pointer_shift` (`n=1,200`) | Track R (`fever_title_pointer_only`) | **No** | 0.0142 (`-0.0358`) | **44.74%** *(17/38 leaks)* | 3.17% | 6 / 0 / 1,156 |
| `scifact_to_track_s_adversarial_shift` (`n=2,000`) | Track S (`synthetic_adversarial_and_conflict_pairs`) | **No** | **0.0000** (`-0.0500`) | **0.00%** *(0 leaks)* | 26.25% | 900 / 250 / 325 |

---

## 6. Latency & Memory Profile (5-Rep Warm Median ± IQR, Release Binary, Frozen Receipts)

| Workload | Items | `p50` (ms) | `p95` (ms) | `p95` Rel-IQR | `p99` (ms) | Throughput (items/s) | Peak RSS (MiB) | Guardrail |
| :--- | ---: | :---: | :---: | ---: | :---: | :---: | ---: | :---: |
| **Track R SciFact `claims_dev`** (`deterministic_local`) | 300 | `0.5008 ± 0.0938` | **`2.9445 ± 0.1965`** | 6.7% | `9.1757 ± 2.3047` | `821.8 ± 70.8` | **28.22** | `p95 < 5.0 ms` (**PASS**) |
| **Track R-Neural `claims_dev`** (`onnx_nli_neural` Rust gate, cited)† | 300 | `0.2639 ± 0.0075` | **`1.8024 ± 0.1604`** | 8.9% | `6.0353 ± 0.1250` | `1,326.7 ± 22.1` | **34.07** | `p95 < 5.0 ms` (**PASS**) |
| **Track R-Neural `claims_dev`** (`onnx_nli_neural` Rust gate, BM25 top-3)† | 300 | `1.2930 ± 0.1726` | **`4.1395 ± 0.4437`** | 10.7% | `11.0541 ± 0.5660` | `545.3 ± 80.3` | **51.82** | `p95 < 5.0 ms` (**PASS**) |
| **Track S `rc-cite-adv-2k`** (`deterministic_local`) | 2,000 | `0.1384 ± 0.0283` | **`0.4007 ± 0.0142`** | 3.6% | `0.4789 ± 0.1230` | `5,660.0 ± 586.0` | **8.74** | `p95 < 5.0 ms` (**PASS**) |
| **Split-CRC Calibration** ($n=400$, 3 budgets) | 3 | `0.0090 ± 0.0003` | **`0.0096 ± 0.0002`** | 2.2% | `0.0096 ± 0.0003` | `107,526.9 ± 3,532.6` | **28.22** | `p95 < 2.0 ms` (**PASS**) |
| **Live MCP Stdio `tools/call`** (`cite_verify_claims`, frozen receipt) | 50/rep | `0.3101 ± 0.0100` | **`0.4071 ± 0.0951`** | 23.4% | `0.5805 ± 0.1408` | `3,047.8 ± 189.8` | **14.19** | `p95 < 10.0 ms` (**PASS**) |

*†Neural gate timings measure Rust verification, Scoped-D4/D5, conflict detection, and score fusion over pre-scored `Xenova/nli-deberta-v3-xsmall` (`onnx/model_quantized.onnx`) probability maps and exclude offline ONNX transformer inference time.*
