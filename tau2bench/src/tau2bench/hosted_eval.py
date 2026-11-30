from __future__ import annotations

import argparse

from ac2.runtime import ModelConfiguration
from ac2.sdk import Client, CustomHarnessConfig, EvalConfig

from tau2bench.harness import Tau2Harness


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default="tau2bench")
    parser.add_argument("--dataset", default="tau2bench-airline-test")
    parser.add_argument("--model", default="gpt-5.6-luna")
    args = parser.parse_args()

    client = Client(project=args.project)
    run = client.eval.run(
        EvalConfig(
            harness=Tau2Harness(),
            dataset=args.dataset,
            name="tau2bench-hosted",
            custom_harness=CustomHarnessConfig(
                model=ModelConfiguration(model=args.model),
            ),
            secrets=["OPENAI_API_KEY"],
        )
    )
    print(run.eval_id)


if __name__ == "__main__":
    main()
