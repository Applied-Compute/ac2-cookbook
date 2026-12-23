from __future__ import annotations

import argparse

from ac2.sdk import Client, ExperimentConfig, RunConfig
from ac2.sdk.run_config import (
    EvalConfig,
    RolloutConfig,
    StepConfig,
    TasksConfig,
    TrainDatasetConfig,
)

from swebench_multimodal.harness import SwebenchMultimodalHarness


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default="swebench-multimodal")
    parser.add_argument("--dataset", default="swebench-multimodal-smoke")
    parser.add_argument("--model", default="Qwen/Qwen3.8-27B-VL")
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--samples-per-problem", type=int, default=2)
    parser.add_argument("--problem-batch-size", type=int, default=1)
    args = parser.parse_args()

    client = Client(project=args.project)
    run = client.train.run(
        RunConfig(
            model=args.model,
            name="swebench-multimodal",
            # Harbor creates each task's sandbox on Modal.
            secrets=["MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"],
            experiment_cfg=ExperimentConfig(
                step=StepConfig(
                    num_train_steps=args.steps,
                    samples_per_problem=args.samples_per_problem,
                    problem_batch_size=args.problem_batch_size,
                ),
                tasks=TasksConfig(
                    datasets=(TrainDatasetConfig(ac2_dataset_name=args.dataset),),
                    harness=SwebenchMultimodalHarness(),
                ),
                rollout=RolloutConfig(
                    n_inference_replicas=1,
                    # Counts tool output too; rollouts here often pass 100K tokens.
                    max_response_len=131072,
                    # Sandbox build (30 min), then OpenCode and the tests (50 min each).
                    sample_timeout=9000,
                    global_sampling_concurrency=args.samples_per_problem
                    * args.problem_batch_size,
                ),
                eval=EvalConfig(mode="off"),
            ),
        )
    )
    print(run.train_id)


if __name__ == "__main__":
    main()
