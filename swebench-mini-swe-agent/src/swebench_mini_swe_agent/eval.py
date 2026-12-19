from __future__ import annotations

import argparse

from ac2.runtime import ModelConfiguration
from ac2.sdk import Client, CustomHarnessConfig, EvalConfig

from swebench_mini_swe_agent.harness import SwebenchHarness


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default="swebench-mini-swe-agent")
    parser.add_argument("--dataset", default="swebench-mini-swe-agent-smoke")
    parser.add_argument("--model", default="gpt-6-luna")
    parser.add_argument("--max-parallel", type=int, default=1)
    args = parser.parse_args()

    client = Client(project=args.project)
    run = client.eval.run(
        EvalConfig(
            harness=SwebenchHarness(),
            dataset=args.dataset,
            max_parallel=args.max_parallel,
            name="swebench-mini-swe-agent",
            custom_harness=CustomHarnessConfig(
                model=ModelConfiguration(model=args.model),
            ),
            # Harbor creates each task's sandbox on Modal.
            secrets=["MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"],
        )
    )
    print(run.eval_id)


if __name__ == "__main__":
    main()
