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

from geo3k_vlm.harness import Geo3kHarness


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default="geo3k-vlm")
    parser.add_argument("--steps", type=int, default=1)
    args = parser.parse_args()

    client = Client(project=args.project)
    run = client.train.run(
        RunConfig(
            model="Qwen/Qwen3.5-9B-VL",
            name="geo3k-vlm-hosted",
            experiment_cfg=ExperimentConfig(
                step=StepConfig(
                    num_train_steps=args.steps,
                    samples_per_problem=4,
                    problem_batch_size=8,
                ),
                rollout=RolloutConfig(
                    n_inference_replicas=1,
                    global_sampling_concurrency=32,
                    max_response_len=8192,
                ),
                eval=EvalConfig(mode="off"),
                tasks=TasksConfig(
                    datasets=(TrainDatasetConfig(ac2_dataset_name="geo3k-train"),),
                    harness=Geo3kHarness(),
                ),
            ),
        )
    )
    print(run.train_id)


if __name__ == "__main__":
    main()
