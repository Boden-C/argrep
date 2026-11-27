"""Retrieve cross-prompt demonstrations by dense cosine similarity."""

import argparse
from pathlib import Path
import sys

from common import read_by_id, read_essays, write_jsonl


def cohort(essays, audit_paths, target, demo_pool="passed"):
    """Return the demonstration and target IDs for an audit subset."""
    if not audit_paths:
        if target == "failed":
            raise ValueError("--target failed requires --audits")
        return sorted(essays), sorted(essays)
    passed = set(essays)
    for path in audit_paths:
        audits = read_by_id(path)
        if audits.keys() != essays.keys():
            raise ValueError(f"{path}: audit and essay IDs must match")
        if any(type(row.get("passed_all")) is not bool for row in audits.values()):
            raise ValueError(f"{path}: each audit needs a boolean passed_all")
        passed &= {essay_id for essay_id, row in audits.items() if row["passed_all"]}
    groups = {"passed": sorted(passed), "failed": sorted(essays.keys() - passed), "all": sorted(essays)}
    return groups[demo_pool], groups[target]


def select(ids, path):
    """Apply an explicit ID list without silently changing its cohort."""
    if path is None:
        return ids
    selected = read_by_id(path).keys()
    if selected - set(ids):
        raise ValueError(f"{path}: IDs outside the selected cohort")
    return [essay_id for essay_id in ids if essay_id in selected]


def main():
    """Run cross-prompt retrieval."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("essays")
    parser.add_argument("output")
    parser.add_argument("--audits", nargs="+", help="One or more audit files; an essay must pass every file")
    parser.add_argument("--target", choices=("passed", "failed", "all"), default="passed")
    parser.add_argument("--demo-pool", choices=("passed", "failed", "all"), default="passed")
    parser.add_argument("--target-ids", help="Restrict targets to the given JSONL IDs")
    parser.add_argument("--demo-ids", help="Restrict demonstration candidates to the given JSONL IDs")
    parser.add_argument("--prompt-id", help="Retrieve targets from one held-out prompt")
    parser.add_argument("--embedding-model", default="BAAI/bge-m3")
    parser.add_argument("--embedding-input", choices=("essay", "prompt-essay"), default="essay")
    parser.add_argument("--device", help="Embedding device; defaults to CUDA if available, otherwise CPU")
    parser.add_argument("--fp16", action="store_true", help="Use half precision embeddings on GPU")
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args()
    if Path(args.output).exists():
        parser.error(f"output already exists: {args.output}")
    if args.k < 0 or min(args.batch_size, args.max_length) < 1:
        parser.error("-k must be nonnegative and embedding sizes must be positive")
    essays = read_essays(args.essays)
    if args.demo_pool == "failed" and not args.audits:
        parser.error("--demo-pool failed requires --audits")
    pool, targets = cohort(essays, args.audits, args.target, args.demo_pool)
    pool, targets = select(pool, args.demo_ids), select(targets, args.target_ids)
    if args.prompt_id is not None:
        targets = [essay_id for essay_id in targets if essays[essay_id]["prompt_id"] == args.prompt_id]
    if not targets:
        parser.error("no target essays")
    if args.k == 0:
        write_jsonl(args.output, ({"id": essay_id, "demos": []} for essay_id in targets))
        return
    eligible = {}
    for prompt_id in sorted({essays[essay_id]["prompt_id"] for essay_id in targets}):
        eligible[prompt_id] = [essay_id for essay_id in pool if essays[essay_id]["prompt_id"] != prompt_id]
        if len(eligible[prompt_id]) < args.k:
            parser.error(f"prompt {prompt_id!r} has fewer than {args.k} cross-prompt demonstrations")

    from FlagEmbedding import BGEM3FlagModel
    import torch

    ids = sorted(set(pool) | set(targets))
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    model = BGEM3FlagModel(args.embedding_model, devices=device, use_fp16=args.fp16)
    texts = [essays[essay_id]["essay"] for essay_id in ids]
    if args.embedding_input == "prompt-essay":
        texts = [f"{essays[essay_id]['prompt']}\n\n{text}" for essay_id, text in zip(ids, texts)]
    vectors = model.encode(
        texts,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )["dense_vecs"]
    indices = {essay_id: index for index, essay_id in enumerate(ids)}
    rows = []
    for essay_id in targets:
        candidates = eligible[essays[essay_id]["prompt_id"]]
        similarities = vectors[[indices[candidate] for candidate in candidates]] @ vectors[indices[essay_id]]
        demos = sorted(zip(candidates, similarities), key=lambda pair: (-pair[1], pair[0]))[: args.k]
        rows.append({"id": essay_id, "demos": [candidate for candidate, _ in demos]})
    write_jsonl(args.output, rows)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
