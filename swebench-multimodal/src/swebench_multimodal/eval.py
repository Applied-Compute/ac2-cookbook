from __future__ import annotations

import argparse

from ac2.runtime import ModelConfiguration
from ac2.sdk import Client, CustomHarnessConfig, EvalConfig

from swebench_multimodal.harness import SwebenchMultimodalHarness


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default="swebench-multimodal")
    parser.add_argument("--dataset", default="swebench-multimodal-smoke")
    parser.add_argument("--model", default="gpt-6-luna")
    args = parser.parse_args()

    client = Client(project=args.project)
    run = client.eval.run(
        EvalConfig(
            harness=SwebenchMultimodalHarness(),
            dataset=args.dataset,
            name="swebench-multimodal",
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
