#!/usr/bin/env python3
"""Deterministic ONNX Runtime scorer for Track R-Neural (AllenAI SciFact).

Scores every (claim, candidate abstract) pair in SciFact `claims_train.jsonl` and
`claims_dev.jsonl` using `Xenova/nli-deberta-v3-xsmall` (`onnx/model_quantized.onnx`,
upstream `cross-encoder/nli-deberta-v3-xsmall` trained on SNLI + MNLI with zero
SciFact/FEVER train leakage). Produces both full-abstract and top-3 focus-sentence
entailment/neutral/contradiction probabilities alongside deterministic BM25 top-3
retrieval rankings over all 5,183 corpus abstracts.

Usage:
    python -B scripts/score_scifact_onnx_nli.py \\
        --scifact-dir /path/to/scifact_claims \\
        --model-dir /path/to/nli-deberta-v3-xsmall \\
        --out-dir /path/to/output_dir
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import re
import time
from collections import Counter
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize_bm25(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class SimpleBM25:
    """Deterministic Okapi BM25 retriever (k1=1.2, b=0.75) over SciFact abstracts."""

    def __init__(
        self,
        doc_ids: list[str],
        doc_texts: list[str],
        k1: float = 1.2,
        b: float = 0.75,
    ) -> None:
        self.doc_ids = doc_ids
        self.n_docs = len(doc_ids)
        self.k1 = k1
        self.b = b
        self.doc_lens = np.zeros(self.n_docs, dtype=np.float32)
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for idx, text in enumerate(doc_texts):
            toks = tokenize_bm25(text)
            self.doc_lens[idx] = len(toks)
            for term, cnt in Counter(toks).items():
                self.postings.setdefault(term, []).append((idx, cnt))
        self.avgdl = float(np.mean(self.doc_lens)) if self.n_docs > 0 else 1.0
        self.idf: dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - len(plist) + 0.5) / (len(plist) + 0.5))
            for term, plist in self.postings.items()
        }

    def top_k(self, query: str, k: int = 3) -> list[tuple[str, float]]:
        scores: dict[int, float] = {}
        for term in set(tokenize_bm25(query)):
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = self.idf[term]
            for doc_idx, tf in plist:
                denom = tf + self.k1 * (
                    1.0 - self.b + self.b * float(self.doc_lens[doc_idx]) / self.avgdl
                )
                scores[doc_idx] = scores.get(doc_idx, 0.0) + idf * (tf * (self.k1 + 1.0)) / denom
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return [(self.doc_ids[idx], float(sc)) for idx, sc in ranked]


def softmax_rows(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def best_sentence_window(
    claim: str, title: str, sentences: list[str], top_m: int = 3
) -> tuple[str, list[int]]:
    q_toks = set(tokenize_bm25(claim))
    scored: list[tuple[float, int]] = []
    for idx, sent in enumerate(sentences):
        s_toks = set(tokenize_bm25(sent))
        overlap = len(q_toks & s_toks) / max(len(q_toks), 1)
        scored.append((overlap, idx))
    scored.sort(key=lambda x: (-x[0], x[1]))
    chosen_idx = sorted(idx for _, idx in scored[:top_m])
    snippet = " ".join(sentences[i] for i in chosen_idx)
    if title:
        snippet = f"{title}. {snippet}"
    return snippet, chosen_idx


def score_nli_pairs(
    sess: ort.InferenceSession,
    tokenizer: Tokenizer,
    pairs: list[tuple[str, str]],
    max_length: int,
    batch_size: int,
    pad_id: int,
) -> np.ndarray:
    tokenizer.enable_truncation(max_length=max_length)
    encoded = [tokenizer.encode(prem, hyp) for prem, hyp in pairs]
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i].ids))
    out = np.empty((len(pairs), 3), dtype=np.float32)

    for start in range(0, len(order), batch_size):
        batch_idx = order[start : start + batch_size]
        max_len = max(len(encoded[i].ids) for i in batch_idx)
        ids = np.full((len(batch_idx), max_len), pad_id, dtype=np.int64)
        mask = np.zeros((len(batch_idx), max_len), dtype=np.int64)
        for row_i, orig_i in enumerate(batch_idx):
            seq = encoded[orig_i].ids
            ids[row_i, : len(seq)] = seq
            mask[row_i, : len(seq)] = 1
        (logits,) = sess.run(["logits"], {"input_ids": ids, "attention_mask": mask})
        for row_i, orig_i in enumerate(batch_idx):
            out[orig_i] = logits[row_i]
    return out


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Score SciFact train/dev with ONNX DeBERTa-v3 NLI")
    parser.add_argument("--scifact-dir", type=pathlib.Path, required=True)
    parser.add_argument("--model-dir", type=pathlib.Path, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument("--onnx-file", type=str, default="onnx/model_quantized.onnx")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    id2label = {int(k): v.lower() for k, v in cfg["id2label"].items()}
    idx_contra = next(i for i, v in id2label.items() if "contra" in v)
    idx_entail = next(i for i, v in id2label.items() if "entail" in v)
    idx_neut = next(i for i, v in id2label.items() if "neut" in v)

    doc_ids: list[str] = []
    doc_texts: list[str] = []
    corpus_map: dict[str, dict[str, Any]] = {}
    with (args.scifact_dir / "corpus.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            did = str(obj["doc_id"])
            title = (obj.get("title") or "").strip()
            sents = [str(x).strip() for x in (obj.get("abstract") or []) if str(x).strip()]
            full_text = f"{title}. {' '.join(sents)}" if title else " ".join(sents)
            doc_ids.append(did)
            doc_texts.append(full_text)
            corpus_map[did] = {"title": title, "sentences": sents, "full_text": full_text}

    bm25 = SimpleBM25(doc_ids, doc_texts)
    tokenizer = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    pad_id = int(cfg.get("pad_token_id", 0))

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = args.threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(
        str(args.model_dir / args.onnx_file),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )

    manifest: dict[str, Any] = {
        "model": f"Xenova/nli-deberta-v3-xsmall ({args.onnx_file})",
        "id2label": id2label,
        "splits": {},
    }

    for split_name, fname in (("train", "claims_train.jsonl"), ("dev", "claims_dev.jsonl")):
        t0 = time.perf_counter()
        claims = [
            json.loads(line)
            for line in (args.scifact_dir / fname).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        meta_rows: list[dict[str, Any]] = []
        full_pairs: list[tuple[str, str]] = []
        focus_pairs: list[tuple[str, str]] = []

        for obj in claims:
            cid = int(obj["id"])
            claim_text = str(obj["claim"]).strip()
            cited_set = {str(d) for d in (obj.get("cited_doc_ids") or [])}
            ev_map = {str(k): v for k, v in (obj.get("evidence") or {}).items()}
            bm25_hits = bm25.top_k(claim_text, k=3)
            bm25_rank_map = {did: (rank, sc) for rank, (did, sc) in enumerate(bm25_hits, start=1)}

            seen: set[str] = set()
            cand_dids: list[str] = []
            for did in list(ev_map.keys()) + sorted(cited_set) + [d for d, _ in bm25_hits]:
                if did in corpus_map and did not in seen:
                    seen.add(did)
                    cand_dids.append(did)

            for did in cand_dids:
                doc = corpus_map[did]
                ev_entries = ev_map.get(did)
                if ev_entries:
                    lbls = sorted({str(e.get("label", "")).upper() for e in ev_entries})
                    gold_label = lbls[0] if len(lbls) == 1 else "+".join(lbls)
                    is_gold = True
                else:
                    gold_label = "NEI"
                    is_gold = False
                bm_rank, bm_score = bm25_rank_map.get(did, (None, None))
                focus_text, _ = best_sentence_window(claim_text, doc["title"], doc["sentences"], 3)
                meta_rows.append(
                    {
                        "claim_id": cid,
                        "doc_id": did,
                        "gold_label": gold_label,
                        "is_cited": did in cited_set,
                        "is_gold_evidence": is_gold,
                        "bm25_rank": bm_rank,
                        "bm25_score": round(bm_score, 6) if bm_score is not None else None,
                    }
                )
                full_pairs.append((doc["full_text"], claim_text))
                focus_pairs.append((focus_text, claim_text))

        full_probs = softmax_rows(
            score_nli_pairs(sess, tokenizer, full_pairs, 384, args.batch_size, pad_id)
        )
        focus_probs = softmax_rows(
            score_nli_pairs(sess, tokenizer, focus_pairs, 192, args.batch_size, pad_id)
        )

        out_path = args.out_dir / f"nli_scifact_{split_name}.jsonl"
        with out_path.open("w", encoding="utf-8") as out_f:
            for i, meta in enumerate(meta_rows):
                pe_f = float(full_probs[i, idx_entail])
                pn_f = float(full_probs[i, idx_neut])
                pc_f = float(full_probs[i, idx_contra])
                pe_s = float(focus_probs[i, idx_entail])
                pn_s = float(focus_probs[i, idx_neut])
                pc_s = float(focus_probs[i, idx_contra])
                row = {
                    "claim_id": meta["claim_id"],
                    "doc_id": meta["doc_id"],
                    "p_entail": round(pe_f, 6),
                    "p_neutral": round(pn_f, 6),
                    "p_contradict": round(pc_f, 6),
                    "margin": round(pe_f - pc_f, 6),
                    "focus_p_entail": round(pe_s, 6),
                    "focus_p_neutral": round(pn_s, 6),
                    "focus_p_contradict": round(pc_s, 6),
                    "focus_margin": round(pe_s - pc_s, 6),
                    "gold_label": meta["gold_label"],
                    "is_cited": meta["is_cited"],
                    "is_gold_evidence": meta["is_gold_evidence"],
                    "bm25_rank": meta["bm25_rank"],
                    "bm25_score": meta["bm25_score"],
                }
                out_f.write(json.dumps(row) + "\n")

        manifest["splits"][split_name] = {
            "n_claims": len(claims),
            "n_pairs": len(meta_rows),
            "sha256": sha256_file(out_path),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }

    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
