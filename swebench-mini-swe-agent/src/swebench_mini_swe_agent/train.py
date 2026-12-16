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

from swebench_mini_swe_agent.harness import SwebenchHarness


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default="swebench-mini-swe-agent")
    parser.add_argument("--dataset", default="swebench-mini-swe-agent-smoke")
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--samples-per-problem", type=int, default=2)
    parser.add_argument("--problem-batch-size", type=int, default=1)
    args = parser.parse_args()

    client = Client(project=args.project)
    run = client.train.run(
        RunConfig(
            model=args.model,
            name="swebench-mini-swe-agent-smoke",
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
                    harness=SwebenchHarness(),
                ),
                rollout=RolloutConfig(
                    n_inference_replicas=1,
                    max_response_len=32768,
                    # Sandbox build (30 min), then mini-swe-agent and the tests (50 min each).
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
