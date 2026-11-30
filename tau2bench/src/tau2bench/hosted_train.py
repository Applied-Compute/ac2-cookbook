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

from tau2bench.harness import Tau2Harness


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default="tau2bench")
    parser.add_argument("--dataset", default="tau2bench-airline-train")
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--steps", type=int, default=1)
    args = parser.parse_args()

    client = Client(project=args.project)
    run = client.train.run(
        RunConfig(
            model=args.model,
            name="tau2bench-hosted",
            secrets=["OPENAI_API_KEY"],
            experiment_cfg=ExperimentConfig(
                step=StepConfig(
                    num_train_steps=args.steps,
                    samples_per_problem=4,
                    problem_batch_size=2,
                ),
                rollout=RolloutConfig(
                    n_inference_replicas=1,
                    global_sampling_concurrency=8,
                ),
                eval=EvalConfig(mode="off"),
                tasks=TasksConfig(
                    datasets=(TrainDatasetConfig(ac2_dataset_name=args.dataset),),
                    harness=Tau2Harness(),
                ),
            ),
        )
    )
    print(run.train_id)


if __name__ == "__main__":
    main()
