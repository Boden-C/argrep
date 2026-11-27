"""Normalize and audit supplied essay argument trees."""

import argparse
from pathlib import Path
import sys

from common import RetryableChatError, add_model_args, backoff, chat_json, compact, read_by_id, read_essays, run_rows, run_signature


NORMALIZE = """You are normalizing node text in a supplied argument tree.

Essay text:
{essay_text}

Exact-span argument tree:
{argument_graph}

Task:
Rewrite only each node's `t` value as a concise, self-contained proposition.

Normalization rules:
- Preserve the proposition expressed by the source span.
- Resolve pronouns and underspecified references when the essay supplies the referent.
- Remove filler and repetition only when doing so does not change meaning.
- Repair fragmented wording only enough to form a complete proposition.
- Preserve negation, modality, uncertainty, attribution, scope, argumentative gaps, and the original level of support.
- Do not add facts, evidence, warrants, causal links, assumptions, or stronger conclusions.
- Do not merge, split, add, delete, or reorder nodes.
- Keep every node ID and component type unchanged.
- Keep every edge endpoint, relation type, and edge order unchanged.
- Preserve the input JSON structure and key names.

Return JSON only in the same graph schema:
{{
  "n": [
    {{"i": <same integer>, "t": "<normalized proposition>", "y": "<same node type>"}}
  ],
  "a": [
    {{"c": <same conclusion ID>, "p": [<same supporting node IDs>], "r": "<same relation>"}}
  ]
}}

Requirements:
- Output valid JSON only.
- Change only node-text values under `t`.
- Preserve the exact number and order of nodes and edges.
- Recheck every normalized node against the essay before returning it."""

CHECKS = {
    "central_claim": "The graph's major-claim node correctly represents the essay's overall position.",
    "node_faithfulness": (
        "The essay supports every node. Nodes do not invent, omit from the proposition, "
        "or materially change its meaning. Apply this to normalized text and exact spans."
    ),
    "node_role": "Each major claim, claim, and premise has the appropriate component type.",
    "relation_attachment": "Every premise or claim is attached to the claim it actually supports or attacks.",
    "relation_direction_type": "Every edge has the correct direction and is correctly labeled as support or attack.",
    "major_coverage": "No central argumentative branch is omitted in a way that misrepresents the essay.",
}
AUDIT_EXAMPLE = compact({
    "checks": {
        key: {"pass": True, "target": None, "reason": None, "essay_evidence": None}
        for key in CHECKS
    },
    "passed_all": True,
}).replace("{", "{{").replace("}", "}}")

AUDIT = """You are a blinded evaluator of a supplied essay argument graph.

Judge only the candidate graph against the essay. You are not given and must not infer the graph-generation procedure, node-text condition, or essay-scoring results.

Essay text:
{essay_text}

Candidate graph:
{candidate_graph}

Apply exactly these six binary checks. A check passes only if its condition is met:
""" + "\n".join(f"- {key}: {rule}" for key, rule in CHECKS.items()) + """

Evaluate the graph itself even though the essay is available to the scorer.
Do not reward fluent wording, compactness, graph size, or essay quality.
Return a JSON object with checks (an object keyed by the six names above) and passed_all (boolean).
Each check has pass (boolean), target, reason, and essay_evidence. For a failed check, identify the
node, link or omission, state the reason, and quote a short essay span. For a passed check, use null
for target, reason, and essay_evidence. Set passed_all to true exactly when all six pass.
Do not add an overall subjective quality score.
Use the exact structure below, replacing the example values with your own judgments.
""" + AUDIT_EXAMPLE


def require(valid, message):
    if not valid:
        raise ValueError(message)


def validate_links(raw_links, nodes):
    """Verify references, single parents, connectivity, and acyclicity."""
    require(isinstance(raw_links, list), "expected a list of links a")
    ids = {node["i"] for node in nodes}
    claims = {node["i"] for node in nodes if node["y"] in ("major_claim", "claim")}
    root = next(node["i"] for node in nodes if node["y"] == "major_claim")
    parent = {}
    links = []
    for link in raw_links:
        require(isinstance(link, dict) and link.keys() == {"c", "p", "r"}, "each link needs c, p, and r")
        conclusion, premises, relation = link["c"], link["p"], link["r"]
        require(type(conclusion) is int and conclusion in claims, "link conclusion must name a claim or major claim")
        require(isinstance(premises, list) and premises, "each link needs a nonempty list of premise IDs")
        require(relation in ("support", "attack"), "invalid relation type")
        for node_id in premises:
            require(type(node_id) is int and node_id in ids - {root}, "invalid premise reference")
            require(node_id != conclusion and node_id not in parent, "each non-root must have one parent")
            parent[node_id] = conclusion
        links.append({"c": conclusion, "p": premises, "r": relation})
    require(parent.keys() == ids - {root}, "every non-root must connect to a parent")
    for node_id in parent:
        seen = set()
        while node_id != root:
            require(node_id not in seen, "links contain a cycle")
            seen.add(node_id)
            node_id = parent[node_id]
    return links


def validate_tree(graph, essay=None):
    """Validate and canonicalize an imported tree without reordering its nodes."""
    require(isinstance(graph, dict) and graph.keys() == {"n", "a"}, "expected a compact argument tree")
    raw_nodes = graph["n"]
    require(isinstance(raw_nodes, list), "expected a list of nodes")
    require(all(isinstance(node, dict) and node.keys() == {"i", "t", "y"} for node in raw_nodes),
            "each node needs i, t, and y")
    nodes = []
    ids = set()
    for node in raw_nodes:
        node_id, text, role = node["i"], node["t"], node["y"]
        require(type(node_id) is int and node_id not in ids, "expected unique integer node IDs")
        require(isinstance(text, str) and text.strip(), f"empty node {node_id}")
        require(role in ("major_claim", "claim", "premise"), f"invalid role for node {node_id}")
        require(essay is None or text in essay, f"node {node_id} is not a verbatim essay span")
        ids.add(node_id)
        nodes.append({"i": node_id, "t": text, "y": role})
    require(sum(node["y"] == "major_claim" for node in nodes) == 1, "expected one major claim")
    return {"n": nodes, "a": validate_links(graph["a"], nodes)}


def normalize_graph(exact, normalized):
    """Verify that normalization changed node text only; restore key order."""
    normalized = validate_tree(normalized)
    require(len(exact["n"]) == len(normalized["n"]) and exact["a"] == normalized["a"],
            "normalization changed nodes or links")
    nodes = []
    for original, rewritten in zip(exact["n"], normalized["n"]):
        require(isinstance(rewritten, dict) and rewritten.keys() == original.keys() == {"i", "t", "y"},
                "invalid normalized node fields")
        require(type(rewritten["i"]) is int and rewritten["i"] == original["i"] and rewritten["y"] == original["y"],
                "normalization changed node order, ID, or role")
        text = rewritten["t"]
        require(isinstance(text, str) and text.strip(), "expected nonempty normalized text")
        nodes.append({**original, "t": text})
    return {**exact, "n": nodes}


def audit_graph(obj):
    """Validate the six binary judgments and their supporting evidence fields."""
    require(obj.keys() == {"checks", "passed_all"}, "expected checks and passed_all")
    checks = obj["checks"]
    require(isinstance(checks, dict) and checks.keys() == CHECKS.keys(), "expected all six named checks")
    evidence = {"target", "reason", "essay_evidence"}
    for name, check in checks.items():
        require(isinstance(check, dict) and check.keys() == evidence | {"pass"}, f"invalid check {name}")
        require(type(check["pass"]) is bool, f"invalid pass flag in {name}")
        if check["pass"]:
            require(all(check[key] is None for key in evidence), f"passed check {name} must use null evidence")
        else:
            require(all(isinstance(check[key], str) and check[key].strip() for key in evidence),
                    f"failed check {name} needs a target, reason, and quote")
    passed = all(check["pass"] for check in checks.values())
    require(obj["passed_all"] is passed, "passed_all disagrees with the individual checks")
    return obj


def ask(args, prompt, validate):
    """Request JSON, giving the model validation feedback on retries."""
    feedback = ""
    total = args.max_retries + 1
    for attempt in range(total):
        messages = [
            {"role": "system", "content": "Follow the task instructions and return valid JSON only."},
            {"role": "user", "content": prompt + feedback},
        ]
        try:
            return validate(chat_json(args, messages))
        except RetryableChatError as exc:
            error = exc
            backoff(attempt, total)
        except ValueError as exc:
            error = exc
            feedback = f"\nThe previous attempt failed: {exc}. Correct it and return JSON only."
    raise ValueError(f"no valid response after {total} attempts: {error}")


def template(path, default):
    return Path(path).read_text(encoding="utf-8") if path else default


def main():
    """Run one graph stage for the supplied essays."""
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for stage in ("normalize", "audit"):
        cli = stages.add_parser(stage)
        cli.add_argument("essays")
        cli.add_argument("graphs", help="Supplied graph JSONL with id and graph fields")
        cli.add_argument("output")
        cli.add_argument("--template", help="Fields: {id}, {prompt_id}, {prompt}, {essay_text}, {graph_json}, {argument_graph}, {candidate_graph}")
        cli.add_argument("--max-retries", type=int, default=2)
        cli.add_argument("--workers", type=int, default=4)
        cli.add_argument("--prompt-id", help="Process one prompt for a separate output shard")
        cli.add_argument("--resume", action="store_true", help="Save progress and allow retrying the same command and output")
        add_model_args(cli)
    args = parser.parse_args()
    if args.max_retries < 0 or args.workers < 1:
        parser.error("invalid retry or worker count")
    if not args.resume and Path(args.output).exists():
        parser.error(f"output already exists: {args.output}")

    essays = read_essays(args.essays)
    if args.prompt_id is not None:
        essays = {essay_id: row for essay_id, row in essays.items() if row["prompt_id"] == args.prompt_id}
        require(essays, f"no essays match prompt {args.prompt_id!r}")
    candidates = read_by_id(args.graphs)
    require(candidates.keys() >= essays.keys(), "a selected essay has no supplied graph")
    if args.prompt_id is None:
        require(candidates.keys() == essays.keys(), "essay and graph IDs must match")
    stage_prompt = template(args.template, NORMALIZE if args.stage == "normalize" else AUDIT)

    def process(essay_id):
        row = essays[essay_id]
        values = {key: row[key] for key in ("id", "prompt_id", "prompt")}
        values["essay_text"] = row["essay"]
        try:
            graph = candidates[essay_id]["graph"]
            if args.stage == "normalize":
                graph = validate_tree(graph, row["essay"])
            formatted = compact(graph)
            prompt = stage_prompt.format(**values, graph_json=formatted, argument_graph=formatted, candidate_graph=formatted)
            if args.stage == "audit":
                return {"id": essay_id, **ask(args, prompt, audit_graph)}
            normalized = ask(args, prompt, lambda obj: normalize_graph(graph, obj))
            return {"id": essay_id, "graph": normalized}
        except (RuntimeError, ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{essay_id}/{args.stage}: {exc}") from exc

    signature = None
    if args.resume:
        signature = run_signature(args, (__file__, args.essays, args.graphs, args.template))
    run_rows(args.output, essays, process, lambda row: row["id"], args.workers, signature)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
