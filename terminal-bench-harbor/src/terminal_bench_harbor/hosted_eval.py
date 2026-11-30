from __future__ import annotations

import argparse

from ac2.runtime import ModelConfiguration
from ac2.sdk import Client, CustomHarnessConfig, EvalConfig

from terminal_bench_harbor.harness import AGENTS, TerminalBenchHarness


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default="terminal-bench-harbor")
    parser.add_argument("--dataset", default="terminal-bench-smoke")
    parser.add_argument("--model", default="gpt-5.6-luna")
    parser.add_argument("--agent", choices=AGENTS, default="opencode")
    args = parser.parse_args()

    client = Client(project=args.project)
    run = client.eval.run(
        EvalConfig(
            harness=TerminalBenchHarness(agent=args.agent),
            dataset=args.dataset,
            name="terminal-bench-harbor-hosted",
            custom_harness=CustomHarnessConfig(
                model=ModelConfiguration(model=args.model),
            ),
            secrets=["MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"],
        )
    )
    print(run.eval_id)


if __name__ == "__main__":
    main()
