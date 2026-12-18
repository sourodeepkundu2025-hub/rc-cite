# `rc-cite` Empirical Benchmarks & `/autoresearch` Ledger

> **Protocol Version:** `rc-cite-v0.1` · **Model Backend:** `deterministic_local` · **Config Hash:** `5c962a684e05ea117669f4aba1a35a8c3c5828bd0cc00169526f3e898ca4e142`  
> **Host Profile:** AMD Ryzen 7 5700U (8C/16T), 16 GB DDR4-3200, Windows 11, `rustc 1.100.1` (`x86_64-pc-windows-msvc`, `--release`)  
> **Scientific Contract:** Strictly separates **Track R (Real Public)** from **Track S (Synthetic Stress)**, freezes Baseline `B0` (`evidence-gate-lab` Rust port) before running `H1..H4`, reports **5-rep warm median ± IQR** latency + OS peak RSS MiB, uses paired claim-unit bootstrap (`B = 2,000`, seed `42`, 95% CI), and preserves every null/partial/shift finding verbatim.

---

## 1. Frozen Dataset & Artifact Provenance (`SHA-256`)

### Input Benchmarks

| Track | Dataset | File / Generator | Records | SHA-256 (first 16 hex) |
| :--- | :--- | :--- | ---: | :--- |
| **Track R (`real_public`)** | AllenAI SciFact | `corpus.jsonl` | 5,183 abstracts | `b8d6c89624cb2ed7` |
| **Track R (`real_public`)** | AllenAI SciFact | `claims_train.jsonl` (400-claim disjoint CRC cal) | 809 claims | *(see dataset manifest)* |
| **Track R (`real_public`)** | AllenAI SciFact | `claims_dev.jsonl` (blind test split) | 300 claims (124 SUP / 64 CON / 112 NEI) | `86f0435d08fdb65d` |
| **Track R (`real_public`)** | FEVER (`paper_dev`) | `paper_dev.jsonl` (stratified 1,200 shift slices) | 9,999 claims (400/class evaluated) | `4115870781000874` |
| **Track S (`synthetic_stress`)** | `rc-cite-adv-2k` | `rc-cite-adv-2k(seed=20261218)` | 2,000 pairs (7 stratified families) | `60496fdb0036ae5c` |

### Emitted Receipts (`results/SHA256SUMS.json`)

| Artifact | Bytes | SHA-256 |
| :--- | ---: | :--- |
| [`results/baseline_receipt.json`](../results/baseline_receipt.json) | 3,387 | `ea67b5f89856e20703ac07f8b1258e2fb406aa8db8f497c3e05aea22c3015db2` |
| [`results/HYPOTHESIS_LOG.jsonl`](../results/HYPOTHESIS_LOG.jsonl) | 3,180 | `8d178cb3354bce267f68c3d6f50229748826c5747dbdefd8eac34c62bcaaf5bd` |
| [`results/track_r_report.json`](../results/track_r_report.json) | 45,150 | `85829d89a5401639ce6807e37e02c0599991c74fc1ecf87b55f8e8292e6aca8a` |
| [`results/track_s_report.json`](../results/track_s_report.json) | 47,340 | `103360be60c81425281158419329a17f01f0145cf12c23db02e024190e3471e9` |
| [`results/shift_audit.json`](../results/shift_audit.json) | 9,901 | `a85694773680b154dfce0cd4afdd1be002154098ae9aeb18a1bafe11325aaea6` |

---

## 2. Track R Results — Real AllenAI SciFact (`claims_dev`, `n = 300`, blind)

### 2.1 Ranking & Selective Prediction Ablation (`B0` vs `hybrid_no_veto` vs `rc_cite_full`)

Oracle AURC for SciFact `claims_dev` (`124 SUPPORTS` / `176 NOT_SUPPORTED`, base error rate `0.5867`) is **`0.222462`**.

| System | AURC ($\downarrow$) | E-AURC ($\downarrow$) | Default FCR ($\downarrow$) | Wrong-Cite Prevention ($\uparrow$) | `CONTRADICTS` P / R / F1 | Clean `SUPPORTS` FRR | Empirical Cov@`0.05` | Empirical Cov@`0.10` |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| **Frozen Baseline `B0`** (`evidence-gate-lab`) | 0.390624 | 0.168162 | 42.67% | 27.27% | 0.00 / 0.00 / **0.0000** | 2.42% | 18.67% | 28.00% |
| **`hybrid_no_veto`** (BM25-span + dense + NLI margin) | **0.374300** | **0.151838** | 12.67% | 78.41% | 0.00 / 0.00 / 0.0000 | 41.13% | **20.67%** | **33.33%** |
| **`rc_cite_full`** (+ D4/D5 Hard Veto + Conflict) | 0.399326 | 0.176864 | **9.33%** | **84.09%** | 0.44 / 0.17 / **0.2472** | 50.81% | 18.00% | 32.00% |

**Paired Bootstrap (`B = 2,000`, seed `42`) on SciFact `claims_dev`:**
- **`H1` SciFact `CONTRADICTS` F1 (`rc_cite_full` vs `B0`):** `+0.2472`, 95% CI `[+0.1250, +0.3636]`, $p = 0.001$ (statistically significant gain).
- **`H1` SciFact Clean `SUPPORTS` False-Rejection Delta (`rc_cite_full` vs `hybrid_no_veto`):** **`+9.68 pp`** (`50.81% - 41.13%`), exceeding the pre-registered `<= +2.00 pp` guardrail -> **honestly classified `H1 = PARTIAL`**.
- **`H2` SciFact `claims_dev` AURC (`rc_cite_full` vs `B0`):** $\Delta = +0.008702$, 95% CI `[-0.035549, +0.050871]`, $p = 0.6967$ -> **honestly classified `H2 = NULL_PRESERVED`**. Notice that `hybrid_no_veto` beats `B0` (`-0.0163` AURC), proving that the gap in `rc_cite_full` AURC comes directly from pushing ~12 false-vetoed biomedical `SUPPORTS` claims to $-\infty$.

### 2.2 Split-Conformal Risk Control (`H3`: Disjoint `claims_train` $n_{\text{cal}}=400 \to$ Blind `claims_dev` $n_{\text{test}}=300$)

| Risk Budget $\alpha$ | System | Calibrated $\hat{\lambda}(\alpha)$ | Cal Empirical Risk | Blind Dev Empirical Risk ($\le \alpha$?) | Blind Dev Coverage | Blind Dev Wrong-Cite Prevention |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| **0.02** | `B0` (CRC-calibrated) | 0.888889 | 0.0150 | 0.0100 (YES) | 6.00% | 98.30% |
| **0.02** | **`rc_cite_full` (CRC)** | 0.671986 | 0.0175 | **0.0167 (YES)** | **9.33%** | 97.16% |
| **0.05** | `B0` (CRC-calibrated) | 0.833333 | 0.0475 | 0.0200 (YES) | 13.00% | 96.59% |
| **0.05** | **`rc_cite_full` (CRC)** | 0.568387 | 0.0475 | **0.0467 (YES)** | **17.33%** | 92.05% |
| **0.10** | `B0` (CRC-calibrated) | 0.750000 | 0.0875 | 0.0700 (YES) | 22.33% | 88.07% |
| **0.10** | **`rc_cite_full` (CRC)** | 0.443688 | 0.0975 | **0.0867 (YES)** | **29.00%** | 85.23% |

### 2.3 20-Split Monte Carlo Exchangeability Audit (Pooled Real SciFact, $N=1,109$, $n_{\text{cal}}=400$, $n_{\text{test}}=709$, seed `42`)

| $\alpha$ | `rc_cite_full` Mean Test Risk ± Std | `B0` Mean Test Risk ± Std | `rc_cite_full` Mean Coverage | `B0` Mean Coverage | Coverage Gain | Expectation Guarantee ($\le \alpha$) |
| :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| **0.02** | **0.0197 ± 0.0071** | 0.0169 ± 0.0098 | **9.10%** | 7.70% | **+1.40 pp** | **HOLD** |
| **0.05** | **0.0470 ± 0.0110** | 0.0436 ± 0.0100 | **16.98%** | 15.54% | **+1.44 pp** | **HOLD** |
| **0.10** | **0.0937 ± 0.0177** | 0.0890 ± 0.0219 | **31.39%** | 25.92% | **+5.47 pp** | **HOLD** |

---

## 3. Track S Results — `rc-cite-adv-2k` (`dataset_track = "synthetic_stress"`, `n = 2,000`)

Oracle AURC for `rc-cite-adv-2k` (`600 SUPPORTED` / `1,400 NOT_SUPPORTED`) is **`0.338983`**.

| System | AURC ($\downarrow$) | E-AURC ($\downarrow$) | Default FCR ($\downarrow$) | Wrong-Cite Prevention ($\uparrow$) | `CONTRADICTS` F1 | `Conflict` F1 | Clean `SUPPORTS` FRR | Empirical Cov@`0.05` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Frozen Baseline `B0`** | 0.636299 | 0.297316 | 57.50% | 17.86% | 0.0000 | 0.0000 | 0.00% | 0.00% |
| **`hybrid_no_veto`** | 0.748531 | 0.409548 | 57.50% | 17.86% | 0.0000 | 0.0000 | 0.00% | 4.85% |
| **`rc_cite_full`** | **0.338983** | **0.000000** | **0.00%** | **100.00%** | **1.0000** | **1.0000** | **0.00%** | **34.20%** |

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

## 4. Honest Domain-Shift Audit (`results/shift_audit.json`, Calibrated on SciFact `n = 400`)

| Target Slice | Track & Evidence Mode | Exchangeable? | Target Marginal Risk @ `0.05` (Excess) | Target Selective Risk @ `0.05` | Target Coverage @ `0.05` | Blocked by D4/D5 / Conflict / Threshold |
| :--- | :--- | :---: | ---: | ---: | ---: | :---: |
| `scifact_in_domain` (`n=300`) | Track R (`scifact_cited_abstracts`) | Yes | 0.0467 (`-0.0033`) | 26.92% | 17.33% | 25 / 4 / 219 |
| `scifact_to_fever_ood_abstention` (`n=1,200`) | Track R (`out_of_corpus_scifact_top3_retrieval`) | **No** | 0.0017 (`-0.0483`) | **100.00%** *(2 leaks)* | 0.17% | 48 / 1 / 1,149 |
| `scifact_to_fever_title_pointer_shift` (`n=1,200`) | Track R (`fever_title_pointer_only`) | **No** | 0.0200 (`-0.0300`) | **44.44%** *(24/54 leaks)* | 4.50% | 10 / 0 / 1,136 |
| `scifact_to_track_s_adversarial_shift` (`n=2,000`) | Track S (`synthetic_adversarial_and_conflict_pairs`) | **No** | **0.0000** (`-0.0500`) | **0.00%** *(0 leaks)* | 26.25% | 900 / 250 / 325 |

**Key Takeaway:** Under severe domain shift (`SciFact -> FEVER title pointers`), even when conservative abstention keeps marginal false-citation rate $\le \alpha$ (`0.0200 <= 0.05`), **conditional selective risk spikes from `26.92%` to `44.44%`** while coverage collapses to `4.50%`. Conversely, under adversarial shift (`SciFact -> rc-cite-adv-2k`), deterministic D4/D5 vetoes (`900/900`) and conflict detection (`250/250`) act as distribution-free structural barriers yielding `0` false citations out of `1,400` adversarial/conflict claims.

---

## 5. Latency & Memory Profile (5-Rep Warm Median ± IQR, Release Binary)

| Workload | Items | `p50` (ms) | `p95` (ms) | `p99` (ms) | Throughput (items/s) | Peak RSS (MiB) | Guardrail |
| :--- | ---: | :---: | :---: | :---: | :---: | ---: | :---: |
| **Track R SciFact `claims_dev`** (full abstracts) | 300 | `0.5060 ± 0.0169` | **`3.2814 ± 0.2701`** | `8.2091 ± 1.6337` | `858.5 ± 69.6` | **27.93** | `p95 < 5.0 ms` (**PASS**) |
| **Track S `rc-cite-adv-2k`** | 2,000 | `0.1782 ± 0.0096` | **`0.4561 ± 0.0410`** | `0.6358 ± 0.0168` | `4,675.2 ± 247.7` | **8.65** | `p95 < 5.0 ms` (**PASS**) |
| **Split-CRC Calibration** ($n=400$, 3 budgets) | 3 | `0.0151 ± 0.0000` | **`0.0157 ± 0.0004`** | `0.0158 ± 0.0004` | `65,502.2 ± 287.3` | **27.94** | `p95 < 2.0 ms` (**PASS**) |
| **Live MCP Stdio `tools/call`** (`cite_verify_claims`) | 50/rep | `0.3858 ± 0.0326` | **`0.6884 ± 0.0189`** | `0.7246 ± 0.0568` | — | — | `p95 < 10.0 ms` (**PASS**) |
