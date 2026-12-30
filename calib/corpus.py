"""Multi-domain calibration corpus builder, lexical-diversity selector, and validator."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
from typing import Any, Callable, Iterable, Iterator

import torch

from core.config import ModelSpec
from core.io import digest_file, read_json, write_json
from core.logging import init_logger

logger = init_logger(__name__)
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]|[^\s]")


@dataclass
class DomainSpec:
    """Sampling specification for a single source domain in a multi-domain corpus."""

    name: str
    path: Path
    kind: str = "text"  # "text" | "chat" | "instruction"
    calib_tokens: int = 160_000
    heldout_tokens: int = 20_000
    text_field: str = "text"
    length_buckets: tuple[int, ...] = (512, 1024, 2048)
    min_tokens: int = 64


def _normalize_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()


def _format_record(row: dict[str, Any], domain: DomainSpec, tokenizer: Any | None = None) -> str:
    if domain.kind == "chat" and "messages" in row:
        msgs = row["messages"]
        if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
            try:
                return str(
                    tokenizer.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=False
                    )
                )
            except Exception:
                pass
        return "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in msgs)
    if domain.kind == "instruction" or ("instruction" in row and "output" in row):
        inst = str(row.get("instruction", "")).strip()
        inp = str(row.get("input", "")).strip()
        out = str(row.get("output", "")).strip()
        user_msg = f"{inst}\n{inp}".strip() if inp else inst
        if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
            try:
                return str(
                    tokenizer.apply_chat_template(
                        [
                            {"role": "user", "content": user_msg},
                            {"role": "assistant", "content": out},
                        ],
                        tokenize=False,
                        add_generation_prompt=False,
                    )
                )
            except Exception:
                pass
        return f"User: {user_msg}\nAssistant: {out}"
    return str(row.get(domain.text_field, ""))


def rank_by_lexical_diversity(
    texts: list[str],
    *,
    max_candidates: int | None = None,
) -> list[int]:
    """Rank candidate samples by long-tail vocabulary richness and type-token diversity."""
    if not texts:
        return []
    tokenized = [_TOKEN_RE.findall(t.lower()) for t in texts]
    doc_freq: Counter[str] = Counter()
    for toks in tokenized:
        doc_freq.update(set(toks))
    n_docs = max(len(texts), 1)
    scored: list[tuple[float, int]] = []
    for idx, toks in enumerate(tokenized):
        if not toks:
            scored.append((0.0, idx))
            continue
        uniq = set(toks)
        idf_mean = sum(math.log((n_docs + 1.0) / (doc_freq[w] + 1.0)) + 1.0 for w in uniq) / len(uniq)
        diversity = len(uniq) / math.sqrt(len(toks))
        scored.append((idf_mean * diversity, idx))
    scored.sort(key=lambda item: item[0], reverse=True)
    order = [idx for _, idx in scored]
    return order[:max_candidates] if max_candidates is not None else order


def _load_raw_texts(domain: DomainSpec, tokenizer: Any | None = None) -> list[str]:
    path = Path(domain.path)
    texts: list[str] = []
    if path.suffix in (".jsonl", ".json"):
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    txt = _format_record(json.loads(line), domain, tokenizer)
                    if txt.strip():
                        texts.append(txt)
    else:
        for block in path.read_text(encoding="utf-8").split("\n\n"):
            if block.strip():
                texts.append(block.strip())
    return texts


def build_multidomain_corpus(
    domains: list[DomainSpec],
    output_dir: Path | str,
    *,
    encode_fn: Callable[[str], list[int]] | None = None,
    decode_fn: Callable[[list[int]], str] | None = None,
    tokenizer: Any | None = None,
    excluded_texts: Iterable[str] = (),
    enable_diversity_ranking: bool = True,
    seed: int = 42,
) -> Path:
    """Build a SHA-256 verified multi-domain calibration corpus with heldout splits."""
    out = Path(output_dir)
    (out / "calib").mkdir(parents=True, exist_ok=True)
    (out / "heldout").mkdir(parents=True, exist_ok=True)

    if encode_fn is None:
        if tokenizer is not None:
            encode_fn = lambda s: tokenizer.encode(s, add_special_tokens=False)
            decode_fn = lambda ids: tokenizer.decode(ids, skip_special_tokens=False)
        else:
            encode_fn = lambda s: list(range(len(_TOKEN_RE.findall(s))))
            decode_fn = None

    excluded_hashes = {_normalize_hash(t) for t in excluded_texts if t.strip()}
    rng = random.Random(seed)
    verification_domains: dict[str, Any] = {}
    domain_summaries: dict[str, Any] = {}

    for dom in domains:
        raw = _load_raw_texts(dom, tokenizer)
        deduped: list[str] = []
        seen: set[str] = set()
        collisions = 0
        for txt in raw:
            h = _normalize_hash(txt)
            if h in excluded_hashes:
                collisions += 1
                continue
            if h not in seen:
                seen.add(h)
                deduped.append(txt)

        if enable_diversity_ranking:
            ordered = [deduped[i] for i in rank_by_lexical_diversity(deduped)]
        else:
            ordered = list(deduped)
            rng.shuffle(ordered)

        half_budget = dom.calib_tokens // 2
        budgets = {"a": half_budget, "b": dom.calib_tokens - half_budget, "heldout": dom.heldout_tokens}
        collected: dict[str, list[dict[str, Any]]] = {"a": [], "b": [], "heldout": []}
        totals = {"a": 0, "b": 0, "heldout": 0}
        buckets = dom.length_buckets or (2048,)

        sample_idx = 0
        for txt in ordered:
            active_splits = [sp for sp in ("a", "b", "heldout") if totals[sp] < budgets[sp]]
            if not active_splits:
                break
            ids = encode_fn(txt)
            if len(ids) < dom.min_tokens:
                continue
            target_len = buckets[sample_idx % len(buckets)]
            if len(ids) > target_len and decode_fn is not None:
                ids = ids[:target_len]
                txt = decode_fn(ids)
            sp = active_splits[sample_idx % len(active_splits)]
            collected[sp].append({"domain": dom.name, "split": sp, "tokens": len(ids), "text": txt})
            totals[sp] += len(ids)
            sample_idx += 1

        split_verif: dict[str, Any] = {}
        for half in ("a", "b"):
            fp = out / "calib" / f"{dom.name}_{half}.jsonl"
            with fp.open("w", encoding="utf-8") as f:
                for row in collected[half]:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            split_verif[half] = {
                "rows": len(collected[half]),
                "tokens": totals[half],
                "file_sha256": digest_file(fp),
            }

        held_fp = out / "heldout" / f"{dom.name}.jsonl"
        with held_fp.open("w", encoding="utf-8") as f:
            for row in collected["heldout"]:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        verification_domains[dom.name] = split_verif
        domain_summaries[dom.name] = {
            "kind": dom.kind,
            "source_path": str(dom.path),
            "candidates_after_dedup": len(deduped),
            "evaluation_collisions_excluded": collisions,
            "tokens": totals,
            "length_buckets": list(buckets),
            "diversity_ranking": enable_diversity_ranking,
        }
        logger.info(
            "Domain '%s': calib=%d tokens, heldout=%d tokens, collisions_excluded=%d",
            dom.name,
            totals["a"] + totals["b"],
            totals["heldout"],
            collisions,
        )

    manifest_path = out / "manifest.json"
    write_json(
        manifest_path,
        {
            "format": "multidomain_calib_v1",
            "seed": seed,
            "diversity_ranking": enable_diversity_ranking,
            "domains": domain_summaries,
            "verification": {"domains": verification_domains},
        },
    )
    return manifest_path


def iter_corpus_rows(corpus_path: Path | str) -> Iterator[tuple[str, int | None, str]]:
    """Yield ``(text, expected_tokens_or_none, domain)`` from a corpus directory or JSONL."""
    path = Path(corpus_path)
    if path.is_dir():
        manifest = read_json(path / "manifest.json")
        for domain, splits in manifest["verification"]["domains"].items():
            for half in ("a", "b"):
                if half not in splits:
                    continue
                fp = path / "calib" / f"{domain}_{half}.jsonl"
                expected_sha = splits[half].get("file_sha256")
                if expected_sha and digest_file(fp) != expected_sha:
                    raise ValueError(f"Calibration file SHA-256 mismatch: {fp}")
                for line in fp.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        row = json.loads(line)
                        yield str(row["text"]), row.get("tokens"), str(row.get("domain", domain))
    else:
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    yield str(row["text"]), row.get("tokens"), str(row.get("domain", "default"))


def validate_acts_dir(
    acts_dir: Path | str,
    spec: ModelSpec,
    *,
    require_all_experts: bool = True,
) -> dict[int, Any]:
    """Verify dumped activation directory integrity and routing coverage."""
    root = Path(acts_dir)
    meta = torch.load(root / "meta.pt", map_location="cpu", weights_only=True)
    if set(meta.keys()) != set(spec.routed_layers):
        raise ValueError(
            f"Layer mismatch in meta.pt: got {sorted(meta.keys())}, expected {spec.routed_layers}"
        )
    for layer in spec.routed_layers:
        row = meta[layer]
        hits = row["dumped_per_expert"]
        if hits.shape != (spec.num_experts,):
            raise ValueError(f"Invalid expert hit shape at layer {layer}: {tuple(hits.shape)}")
        if require_all_experts and int(hits.min()) < 1:
            raise ValueError(
                f"Layer {layer} has {int((hits < 1).sum())} unvisited experts; supply more text"
            )
        if int(hits.sum()) != int(row["dumped_tokens"]) * spec.top_k:
            raise ValueError(
                f"Routing hit sum mismatch at layer {layer}: "
                f"sum={int(hits.sum())}, expected={int(row['dumped_tokens']) * spec.top_k}"
            )
        parts = list(root.glob(f"layer{layer}_part*.pt"))
        if not parts or any(not (root / f"layer{layer}_part{j}.pt").is_file() for j in range(len(parts))):
            raise ValueError(f"Incomplete activation shard numbering at layer {layer}")
    return meta
