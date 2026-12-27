#!/usr/bin/env python3
"""Generate the fixed 600/100/100 AutomationBench task split without model calls.

Use --task-source native in the official runtime to read ordinary domain loaders.
The dependency-free ast mode reads only loader-listed task builders' literal IDs;
it does not execute builders or import the evaluation stack.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import random
import subprocess
import sys
import tomllib


PUBLIC_DOMAINS = ("sales", "marketing", "operations", "support", "finance", "hr")
DOMAINS = (*PUBLIC_DOMAINS, "simple")
DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[2]
    / "configs/automationbench/task_split_seed42.json"
)


def ast_tasks(source: Path, domain: str) -> list[dict]:
    tree = ast.parse((source / "automationbench/domains" / domain / "tasks.py").read_text())
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    loader = functions[f"get_{domain}_dataset"]
    lists = [
        node.value for node in loader.body
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.List)
        and any(isinstance(t, ast.Name) and t.id in ("tasks", "task_fns") for t in node.targets)
    ]
    if len(lists) != 1:
        raise ValueError(f"{domain}: expected one ordinary loader task list")
    rows = []
    for entry in lists[0].elts:
        name = entry.func.id if isinstance(entry, ast.Call) else entry.id
        returns = [node.value for node in functions[name].body if isinstance(node, ast.Return)]
        if len(returns) != 1 or not isinstance(returns[0], ast.Dict):
            raise ValueError(f"{domain}/{name}: expected a direct task dictionary")
        fields = {
            ast.literal_eval(key): value
            for key, value in zip(returns[0].keys, returns[0].values)
        }
        rows.append({
            "task_id": ast.literal_eval(fields["task"]),
            "example_id": ast.literal_eval(fields["example_id"]),
            "domain": domain,
        })
    return rows


def native_tasks(source: Path, domain: str) -> list[dict]:
    sys.path.insert(0, str(source))
    from automationbench.domains import get_domain_dataset

    rows = []
    for row in get_domain_dataset(domain):
        info = row["info"]
        if isinstance(info, str):
            info = json.loads(info)
        rows.append({
            "task_id": info["task_name"],
            "example_id": row["example_id"],
            "domain": domain,
        })
    return rows


def generate(source: Path, task_source: str, source_commit: str | None = None) -> dict:
    read_tasks = native_tasks if task_source == "native" else ast_tasks
    tasks = {domain: read_tasks(source, domain) for domain in DOMAINS}
    all_rows = [row for domain in DOMAINS for row in tasks[domain]]
    for domain in DOMAINS:
        expected = 200 if domain == "simple" else 100
        if len(tasks[domain]) != expected:
            raise ValueError(f"{domain}: expected {expected} tasks, got {len(tasks[domain])}")
        if any(not row["task_id"].startswith(domain + ".") for row in tasks[domain]):
            raise ValueError(f"{domain}: missing or unexpected task-name prefix")
    if len({row["task_id"] for row in all_rows}) != 800:
        raise ValueError("Duplicate or missing task_id")
    if len({(row["domain"], row["example_id"]) for row in all_rows}) != 800:
        raise ValueError("Duplicate or missing domain/example_id pair")

    rng = random.Random(42)
    quota_domains = list(PUBLIC_DOMAINS)
    rng.shuffle(quota_domains)
    quotas = dict(zip(quota_domains, [(67, 17, 16)] * 2 + [(67, 16, 17)] * 2 + [(66, 17, 17)] * 2))
    splits = {"train": list(tasks["simple"]), "valid": [], "test": []}
    domain_counts = {"simple": {"train": 200, "valid": 0, "test": 0}}
    for domain in PUBLIC_DOMAINS:
        rows = sorted(tasks[domain], key=lambda row: row["task_id"])
        rng.shuffle(rows)
        train, valid, test = quotas[domain]
        splits["train"].extend(rows[:train])
        splits["valid"].extend(rows[train:train + valid])
        splits["test"].extend(rows[train + valid:])
        domain_counts[domain] = dict(zip(splits, (train, valid, test)))
    for rows in splits.values():
        rows.sort(key=lambda row: (DOMAINS.index(row["domain"]), row["task_id"]))
    split_ids = [row["task_id"] for rows in splits.values() for row in rows]
    if len(split_ids) != 800 or set(split_ids) != {row["task_id"] for row in all_rows}:
        raise ValueError("Split coverage or disjointness failed")
    counts = {name: len(rows) for name, rows in splits.items()}
    if counts != {"train": 600, "valid": 100, "test": 100}:
        raise ValueError(f"Unexpected split totals: {counts}")
    if source_commit is None:
        source_commit = subprocess.check_output(
            ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
        ).strip()
    version = tomllib.loads((source / "pyproject.toml").read_text())["project"]["version"]
    return {
        "benchmark": "AutomationBench",
        "source": {
            "repository": "https://github.com/zapier/AutomationBench",
            "commit": source_commit,
            "version": version,
        },
        "seed": 42,
        "split_unit": "task_name",
        "task_id_field": "info.task_name",
        "public_domain_order": list(PUBLIC_DOMAINS),
        "quota_domain_order": quota_domains,
        "algorithm": "Python random.Random(42): shuffle public domain order for quota allocation; then shuffle task-name-sorted tasks per explicit public domain order. All simple tasks train only. Output sorted by domain and task name.",
        "counts": counts,
        "domain_counts": domain_counts,
        "splits": splits,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Official AutomationBench checkout")
    parser.add_argument("--task-source", choices=("native", "ast"), default="native")
    parser.add_argument("--source-commit", help="Explicit source commit for an audited export without .git")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true", help="Compare generated manifest to existing output")
    args = parser.parse_args()
    manifest = generate(args.source.resolve(), args.task_source, args.source_commit)
    if args.check:
        if json.loads(args.output.read_text()) != manifest:
            raise ValueError(f"Generated split differs from {args.output}")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"output": str(args.output), "task_source": args.task_source, "counts": manifest["counts"], "checked": args.check}))


if __name__ == "__main__":
    main()
