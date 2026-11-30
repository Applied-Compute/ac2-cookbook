from __future__ import annotations

import argparse

from ac2.runtime import ModelConfiguration
from ac2.sdk import Client, CustomHarnessConfig, DatasetSource, EvalConfig

from geo3k_vlm.harness import Geo3kHarness


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default="geo3k-vlm")
    parser.add_argument("--model", default="gpt-5.6-luna")
    args = parser.parse_args()

    client = Client(project=args.project)
    run = client.eval.run(
        EvalConfig(
            harness=Geo3kHarness(),
            dataset=DatasetSource(dataset="geo3k-validation", num_tasks=8),
            max_parallel=8,
            name="geo3k-vlm-hosted",
            custom_harness=CustomHarnessConfig(
                model=ModelConfiguration(model=args.model),
            ),
        )
    )
    print(run.eval_id)


if __name__ == "__main__":
    main()
