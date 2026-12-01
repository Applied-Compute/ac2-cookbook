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

from terminal_bench_harbor.harness import AGENTS, TerminalBenchHarness

# Also given to the harness, so Terminus 2 summarizes within it.
MAX_RESPONSE_LEN = 65536


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default="terminal-bench-harbor")
    parser.add_argument("--dataset", default="terminal-bench-smoke")
    parser.add_argument("--model", default="Qwen/Qwen3.6-35B-A3B")
    parser.add_argument("--agent", choices=AGENTS, default="opencode")
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--samples-per-problem", type=int, default=2)
    parser.add_argument("--problem-batch-size", type=int, default=1)
    args = parser.parse_args()

    harness = TerminalBenchHarness(agent=args.agent, max_response_len=MAX_RESPONSE_LEN)

    client = Client(project=args.project)
    run = client.train.run(
        RunConfig(
            model=args.model,
            name="terminal-bench-harbor",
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
                    harness=harness,
                ),
                rollout=RolloutConfig(
                    n_inference_replicas=1,
                    max_response_len=MAX_RESPONSE_LEN,
                    # Some tasks give the agent two hours or more, plus the sandbox build and tests.
                    sample_timeout=10800,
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
