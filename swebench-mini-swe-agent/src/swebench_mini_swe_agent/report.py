"""Print resolve rate and F2P/P2P test metrics for one run, or compare two runs.

The harness stores each rollout's test counts in its score's artifacts. This
script reads them back through AC2 analytics, averages each task's rollouts,
and reports the mean over tasks with ± one standard error. Given two runs, it
also reports the paired difference (second minus first) on the tasks both ran.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from collections.abc import Callable

from ac2.sdk import Client
from pydantic import JsonValue

# Each metric maps one rollout's test counts to a value, or None when the
# rollout has no counts for it (for example a task with no P2P tests).
Counts = dict[str, int]
METRICS: dict[str, Callable[[float, Counts | None], float | None]] = {
    "Resolved": lambda score, tests: float(score >= 1),
    "All F2P passed": lambda score, tests: (
        None
        if tests is None or not tests["fail_to_pass_total"]
        else float(tests["fail_to_pass_passed"] == tests["fail_to_pass_total"])
    ),
    "Avg F2P passed": lambda score, tests: (
        None
        if tests is None or not tests["fail_to_pass_total"]
        else tests["fail_to_pass_passed"] / tests["fail_to_pass_total"]
    ),
    "No P2P broken": lambda score, tests: (
        None
        if tests is None or not tests["pass_to_pass_total"]
        else float(tests["pass_to_pass_passed"] == tests["pass_to_pass_total"])
    ),
    "Avg P2P passed": lambda score, tests: (
        None
        if tests is None or not tests["pass_to_pass_total"]
        else tests["pass_to_pass_passed"] / tests["pass_to_pass_total"]
    ),
}


def load_rollouts(
    client: Client, run_id: str
) -> list[tuple[str, float, Counts | None]]:
    """Return (task ID, score, test counts) for every scored rollout of a run."""
    rows = (
        client.analytics.scores(run_ids=[run_id])
        .filter(parent_score_id="")
        .select("datapoint_id", "score", "artifacts")
        .iter_rows()
    )
    return [
        (str(row["datapoint_id"]), float(row["score"]), _tests(row["artifacts"]))
        for row in rows
    ]


def per_task(
    rollouts: list[tuple[str, float, Counts | None]],
) -> dict[str, dict[str, float]]:
    """Average each metric over a task's rollouts, skipping rollouts without a value."""
    values: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for task_id, score, tests in rollouts:
        for name, metric in METRICS.items():
            value = metric(score, tests)
            if value is not None:
                values[task_id][name].append(value)
    return {
        task_id: {name: sum(v) / len(v) for name, v in metrics.items()}
        for task_id, metrics in values.items()
    }


def mean_se(values: list[float]) -> str:
    """Format a mean over tasks, in percent, with ± one standard error."""
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return f"{100 * mean:.1f}"
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
    return f"{100 * mean:.1f} ± {100 * sd / math.sqrt(n):.1f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run_ids", nargs="+", help="One eval or training run ID, or two to compare."
    )
    parser.add_argument("--project", default="swebench-mini-swe-agent")
    args = parser.parse_args()
    if len(args.run_ids) > 2:
        parser.error("Pass one run ID, or two to compare.")

    client = Client(project=args.project)
    runs = [per_task(load_rollouts(client, run_id)) for run_id in args.run_ids]
    for run_id, tasks in zip(args.run_ids, runs, strict=True):
        if not tasks:
            parser.error(f"No scored rollouts found for {run_id}.")

    header = ["Metric", *args.run_ids]
    if len(runs) == 2:
        header.append("Change (paired)")
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for name in METRICS:
        cells = []
        for tasks in runs:
            values = [m[name] for m in tasks.values() if name in m]
            cells.append(f"{mean_se(values)} (n={len(values)})" if values else "–")
        if len(runs) == 2:
            first, second = runs
            diffs = [
                second[t][name] - first[t][name]
                for t in first.keys() & second.keys()
                if name in first[t] and name in second[t]
            ]
            cells.append(f"{mean_se(diffs)} (n={len(diffs)})" if diffs else "–")
        print(f"| {name} | " + " | ".join(cells) + " |")
    print(
        "\nPercent of tasks, averaging each task's rollouts first; ± is one standard "
        "error over tasks, and n is the number of tasks. Errored rollouts have no "
        "score and are left out."
    )


def _tests(artifacts: JsonValue) -> Counts | None:
    if isinstance(artifacts, str):
        artifacts = json.loads(artifacts) if artifacts else {}
    tests = artifacts.get("tests") if isinstance(artifacts, dict) else None
    return tests if isinstance(tests, dict) else None


if __name__ == "__main__":
    main()
