"""Score one essay trait per chat with cross-prompt demonstrations."""

import argparse
from itertools import product
import json
from pathlib import Path
import sys

from common import RetryableChatError, add_model_args, backoff, chat_json, compact, read_by_id, read_essays, run_rows, run_signature
from graphs import normalize_graph, validate_tree


TRAITS = {
    "thesis_clarity": ("Thesis Clarity", "How clearly the author explains the essay's thesis."),
    "persuasiveness": ("Persuasiveness", "How convincingly the essay argues for its thesis."),
    "development": ("Development", "How well the essay develops its main ideas with elaboration and examples."),
    "prompt_adherence": ("Prompt Adherence", "How closely the essay addresses its prompt."),
    "organization": ("Organization", "How well the essay is organized."),
    "coherence": ("Coherence", "How well the essay transitions between ideas."),
    "cohesion": ("Cohesion", "How well words and phrases connect segments."),
    "sentence_structure": ("Sentence Structure", "Whether the essay uses suitably complex and varied sentence structures."),
    "vocabulary": ("Vocabulary", "Whether the essay uses appropriate and advanced vocabulary."),
    "technical_quality": ("Technical Quality", "Whether the essay uses correct grammar, mechanics, spelling, and punctuation."),
    "overall_quality": ("Overall Quality", "Overall quality of the essay."),
}

LABELS = tuple(f"{step / 2:.1f}" for step in range(2, 9))
SCORES = {float(label) for label in LABELS}
INPUT_NAMES = {
    "essay": "essay text",
    "list": "essay+list",
    "exact": "essay+tree",
    "normalized": "essay+tree",
}
INPUT_RULES = {
    "essay": """- Score only the final user essay.
- Use the examples as quality anchors, not as a score prior.
- Compare the target essay's quality to the examples.""",
    "list": """- Score only the final user item.
- Use the normalized propositions to locate claims and reasons.
- Base the score on the original essay.
- Use examples as quality anchors, not as a score prior.""",
    "exact": """- Score only the final user item.
- Use both essay text and graph.
- Use both inputs. The graph helps reveal claims, reasons, support, and omissions.
- Use the graph actively to understand the essay better, but prioritize the essay.
- The graph should not raise the score unless the essay itself contains the relevant explanation, support, or argumentative development.
- Score the original essay, not graph neatness.
- A clean graph is not evidence of a high-quality essay.
- A node or edge shows a point exists; it does not prove strong development.
- Use examples as quality anchors, not as a score prior.
- If essay and graph conflict, prefer the essay.""",
}
SYSTEM = """You are scoring one ICLE essay trait from {input_name} examples.

Requested trait: `{trait_name}`

Use only these raw scores: {score_values}.

Trait definition:
`{trait_name}`: {trait_definition}

Essay prompt for the target item:
{essay_prompt}

{conversation_note}

Input use:
{input_rules}

Scoring discipline:
- Do not default to the middle.
- Pick the nearest half-step from evidence.
- Before finalizing, test the adjacent lower and higher scores where available.
- Use middle scores only when evidence supports it.
- Penalize missing, thin, vague, or off-task evidence.
- Reward clear, specific, developed, well-controlled evidence.

Return JSON only with exactly this shape:
{{
  "score": "<one allowed score>"
}}

Requirements:
- Output valid JSON only.
- The only key must be score.
- The score string must be exactly one of: {score_values}.
"""


def score_label(value):
    """Return the canonical half-point label for an input human score."""
    if isinstance(value, bool):
        raise ValueError(f"invalid human score {value!r}")
    try:
        number = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"invalid human score {value!r}") from exc
    if number not in SCORES:
        raise ValueError(f"invalid human score {value!r}")
    return f"{number:.1f}"


ITEM = "Essay prompt:\n{prompt}\n\nEssay text:\n{essay}{representation_block}"


def list_order(essay, exact_tree, explicit):
    """Resolve essay order without changing either tree's presentation order."""
    nodes = exact_tree["n"]
    if explicit is not None:
        if (not isinstance(explicit, list) or any(type(i) is not int for i in explicit)
                or len(explicit) != len(nodes) or set(explicit) != {node["i"] for node in nodes}):
            raise ValueError("list order must give each node ID once")
        return explicit
    end = 0
    for node in nodes:
        start = essay.find(node["t"], end)
        if start < 0:
            break
        end = start + len(node["t"])
    else:
        return [node["i"] for node in nodes]
    positions = {}
    for node in nodes:
        text = node["t"]
        start = essay.index(text)
        if essay.find(text, start + 1) >= 0 or start in positions:
            raise ValueError("ambiguous essay order; supply --list-order")
        positions[start] = node["i"]
    return [positions[start] for start in sorted(positions)]


def item(essay, condition, graph, args, template, order=None):
    """Render an essay with the selected representation."""
    representation = label = ""
    if condition == "list":
        text = {node["i"]: node["t"] for node in graph["n"]}
        propositions = [text[node_id] for node_id in order]
        representation = compact(propositions)
        if args.list_format == "numbered":
            representation = "\n".join(f"{index}. {text}" for index, text in enumerate(propositions, 1))
        elif args.list_format == "lines":
            representation = "\n".join(propositions)
        label = "Normalized propositions"
    elif condition != "essay":
        representation = json.dumps(graph, ensure_ascii=False, indent=2) if args.pretty_graph else compact(graph)
        label = "Argument graph"
    block = f"\n\n{label}:\n{representation}" if label else ""
    return template.format(
        prompt=essay["prompt"], essay=essay["essay"], condition=condition,
        representation=representation, representation_block=block,
    )


def main():
    """Build the fixed demonstration chats and score the targets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("essays")
    parser.add_argument("retrieval")
    parser.add_argument("output")
    parser.add_argument("--conditions", nargs="+", choices=tuple(INPUT_NAMES), default=["essay", "list", "exact", "normalized"])
    parser.add_argument("--traits", nargs="+", choices=tuple(TRAITS), default=list(TRAITS))
    parser.add_argument("--exact")
    parser.add_argument("--normalized")
    parser.add_argument("--prompt-id", help="Score one held-out prompt from the supplied retrieval file")
    parser.add_argument("--list-format", choices=("json", "lines", "numbered"), default="json")
    parser.add_argument("--list-order", help="JSONL with essay id and node_ids in essay order")
    parser.add_argument("--pretty-graph", action="store_true", help="Indent both tree inputs")
    parser.add_argument(
        "--system-template", type=Path,
        help="Fields: trait_name, trait_definition, essay_prompt, score_values, input_name, input_rules, condition, conversation_note",
    )
    parser.add_argument("--conversation-note", default="The earlier user and assistant turns contain scored examples.")
    parser.add_argument("--item-template", type=Path, help="Fields: prompt, essay, condition, representation, representation_block")
    parser.add_argument("--system-in-user", action="store_true", help="Put the instructions at the start of the first user turn")
    parser.add_argument("--render-only", action="store_true", help="Write rendered chat messages instead of requesting predictions")
    parser.add_argument("--shots", type=int, help="Require this many demonstrations for each target")
    parser.add_argument("--run-name", help="Prediction label when comparing configurations of the same served model")
    parser.add_argument("--resume", action="store_true", help="Save progress and allow retrying the same command and output")
    parser.add_argument("--attempts", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    add_model_args(parser)
    args = parser.parse_args()
    if min(args.attempts, args.workers) < 1:
        parser.error("--attempts and --workers must be positive")
    if args.shots is not None and args.shots < 0:
        parser.error("--shots must be nonnegative")
    if len(set(args.conditions)) != len(args.conditions) or len(set(args.traits)) != len(args.traits):
        parser.error("repeated conditions or traits")
    if "exact" in args.conditions and not args.exact:
        parser.error("exact condition requires --exact")
    if {"list", "normalized"} & set(args.conditions) and not args.normalized:
        parser.error("list and normalized conditions require --normalized")
    if "list" in args.conditions and not (args.exact or args.list_order):
        parser.error("list condition requires --exact or an explicit --list-order")
    if not args.resume and Path(args.output).exists():
        parser.error(f"output already exists: {args.output}")

    essays = read_essays(args.essays)
    retrieval = read_by_id(args.retrieval)
    if retrieval.keys() - essays.keys():
        raise ValueError("retrieval contains unknown essay IDs")
    if args.prompt_id is not None:
        retrieval = {essay_id: row for essay_id, row in retrieval.items() if essays[essay_id]["prompt_id"] == args.prompt_id}
        if not retrieval:
            raise ValueError(f"no retrieval rows match prompt {args.prompt_id!r}")
    exact = read_by_id(args.exact) if args.exact else {}
    normalized = read_by_id(args.normalized) if args.normalized else {}
    list_orders = read_by_id(args.list_order) if args.list_order else {}
    template = args.system_template.read_text(encoding="utf-8") if args.system_template else SYSTEM
    item_template = args.item_template.read_text(encoding="utf-8") if args.item_template else ITEM
    used = set(retrieval)
    for essay_id, row in retrieval.items():
        demos = row.get("demos")
        if (
            not isinstance(demos, list)
            or (args.shots is not None and len(demos) != args.shots)
            or any(not isinstance(demo, str) or demo not in essays for demo in demos)
            or len(demos) != len(set(demos))
            or any(essays[demo]["prompt_id"] == essays[essay_id]["prompt_id"] for demo in demos)
        ):
            raise ValueError(f"invalid cross-prompt retrieval for essay {essay_id!r}")
        used.update(demos)
    texts = {}
    gold = {}
    for essay_id in sorted(used):
        essay = essays[essay_id]
        exact_tree = normalized_tree = None
        if "exact" in args.conditions or (args.exact and {"list", "normalized"} & set(args.conditions)):
            if essay_id not in exact:
                raise ValueError(f"missing exact graph for essay {essay_id!r}")
            exact_tree = validate_tree(exact[essay_id]["graph"], essay["essay"])
        if {"list", "normalized"} & set(args.conditions):
            if essay_id not in normalized:
                raise ValueError(f"missing normalized graph for essay {essay_id!r}")
            normalized_tree = normalized[essay_id]["graph"]
            if exact_tree is not None:
                normalized_tree = normalize_graph(exact_tree, normalized_tree)
            else:
                normalized_tree = validate_tree(normalized_tree)
        order = None
        if "list" in args.conditions:
            try:
                explicit = list_orders[essay_id]["node_ids"] if args.list_order else None
                if args.list_order and explicit is None:
                    raise ValueError("node_ids must be a list")
                order = list_order(essay["essay"], exact_tree or normalized_tree, explicit)
            except (KeyError, ValueError) as exc:
                raise ValueError(f"{essay_id!r}/list: {exc}") from exc
        for condition in args.conditions:
            graph = exact_tree if condition == "exact" else normalized_tree
            texts[essay_id, condition] = item(essay, condition, graph, args, item_template, order)
        for trait in args.traits:
            if trait not in essay["scores"]:
                raise ValueError(f"missing {trait} score for essay {essay_id!r}")
            gold[essay_id, trait] = score_label(essay["scores"][trait])
    def score_one(task):
        essay_id, condition, trait = task
        essay = essays[essay_id]
        demos = retrieval[essay_id]["demos"]
        name, definition = TRAITS[trait]
        system = template.format(
            trait_name=name,
            trait_definition=definition,
            essay_prompt=essay["prompt"],
            score_values=", ".join(LABELS),
            input_name=INPUT_NAMES[condition],
            input_rules=INPUT_RULES["exact" if condition == "normalized" else condition],
            condition=condition,
            conversation_note=args.conversation_note if demos else "",
        )
        messages = []
        for demo in demos:
            messages.extend((
                {"role": "user", "content": texts[demo, condition]},
                {"role": "assistant", "content": compact({"score": gold[demo, trait]})},
            ))
        messages.append({"role": "user", "content": texts[essay_id, condition]})
        if args.system_in_user:
            messages[0]["content"] = system + "\n\n" + messages[0]["content"]
        else:
            messages.insert(0, {"role": "system", "content": system})
        if args.render_only:
            return {"id": essay_id, "condition": condition, "trait": trait, "demos": demos, "messages": messages}
        for attempt in range(args.attempts):
            try:
                result = chat_json(args, messages)
                if result.keys() != {"score"} or result["score"] not in LABELS:
                    raise ValueError(f"invalid score response: {result!r}")
                return {
                    "id": essay_id, "prompt_id": essay["prompt_id"], "model": args.run_name or args.model,
                    "condition": condition, "trait": trait, "gold": float(gold[essay_id, trait]),
                    "score": float(result["score"]), "demos": demos,
                }
            except RetryableChatError as exc:
                error = exc
                backoff(attempt, args.attempts)
            except ValueError as exc:
                error = exc
                if messages[-1]["content"].endswith(texts[essay_id, condition]):
                    messages[-1]["content"] += '\n\nReturn only a JSON object with a single "score" key and an allowed string value.'
            except RuntimeError as exc:
                error = exc
                break
        raise ValueError(f"{essay_id}/{condition}/{trait}: {error}")

    signature = None
    if args.resume:
        signature = run_signature(args, (
            __file__, Path(__file__).with_name("graphs.py"), args.essays, args.retrieval,
            args.exact, args.normalized, args.system_template, args.item_template, args.list_order,
        ))
    run_rows(
        args.output, product(retrieval, args.conditions, args.traits), score_one,
        lambda row: (row["id"], row["condition"], row["trait"]), args.workers, signature,
    )


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError) as exc:
        sys.exit(str(exc))
