# Terminal-Bench through Harbor, hosted by AC2

[Terminal-Bench](https://www.tbench.ai/) 2.0 or 2.1 as a
[harness](https://docs.appliedcompute.com/platform/harnesses) that AC2 hosts,
whose API is a front for an execution system. For each task the harness starts
a [Harbor](https://github.com/harbor-framework/harbor) job; Harbor runs the
agent you choose (OpenCode or mini-swe-agent) against a Modal
sandbox and then runs the task's tests. AC2 serves the harness in a sandbox for
the job, supplies the model endpoint for the agent, records the trace, and
stores the score the harness returns.

The harness also grades: the score is the reward Harbor's verifier writes. If
the agent process fails, for example because the model endpoint rejects its
calls, the harness reports the rollout as failed with no output and no score. A
trial that ends at the task's agent timeout keeps its reward.

You need the AC2 CLI, a [Modal](https://modal.com) account with a token ID and
secret from its workspace settings, and an OpenAI API key for the eval's model.
Training calls the model being trained and needs no key.

## Set up the project

Install AC2 first ([docs](https://docs.appliedcompute.com)): have an agent follow [agents.md](https://platform.appliedcompute.com/agents.md), or run `curl -fsSL https://api.appliedcompute.com/install.sh | sh`.

```bash
ac2 project init
uv sync
uv run python upload_dataset.py
ac2 secrets put --key MODAL_TOKEN_ID --value <modal-token-id>
ac2 secrets put --key MODAL_TOKEN_SECRET --value <modal-token-secret>
ac2 secrets put --key OPENAI_API_KEY --value <openai-api-key>
```

`upload_dataset.py` downloads Terminal-Bench 2.0 through Harbor and
creates the `terminal-bench` dataset with all 89 tasks and
`terminal-bench-smoke` with three short ones (`fix-git`,
`openssl-selfsigned-cert`, and `regex-log`). The eval job calls the eval's
model, `gpt-6-luna`, so the OpenAI key is stored in AC2; the agent only
receives a key scoped to its rollout.

Pass `--version 2.1` to upload Terminal-Bench 2.1 instead, as
`terminal-bench-2-1` and `terminal-bench-2-1-smoke` with the same three tasks.
The version is only an upload flag: each task records its Harbor dataset, the
pinned version, and the task name, so the harness runs either.

## Run the eval

```bash
uv run python -m terminal_bench_harbor.eval
```

It runs the three tasks in `terminal-bench-smoke` on `gpt-6-luna` through
the harness and prints the eval ID. Check the result with
`ac2 eval get <eval-id>`. Each task starts its own Modal sandbox and gives the
agent 15 minutes. Pass `--model` for another model, and
`--dataset terminal-bench-2-1-smoke` for the Terminal-Bench 2.1 tasks.

`--agent` sets the agent Harbor runs for every rollout:

- `opencode`, the default, runs the OpenCode CLI in the sandbox.
- `mini-swe-agent` installs mini-swe-agent in the sandbox and runs it there.

Pass `--dataset terminal-bench` or `--dataset terminal-bench-2-1` to run all 89
tasks. Terminal-Bench sets each task's agent timeout, and some tasks allow the
agent two hours or more. AC2 waits two hours for a rollout and then records it
as an error. The harness contract has no cancel call, so the Harbor trial and
its Modal sandbox keep running until Harbor's own timeout.

## Report test metrics

Each Terminal-Bench task is graded by one pytest file, and the task counts as
solved only when every test in it passes. The harness also records how many of
the tests passed, so you can see partial progress, not just the solve rate:

```bash
uv run python -m terminal_bench_harbor.report <eval-id>
```

The output looks like this, here for a small eval:

```text
| Metric | eval_... |
|---|---|
| Solved | 33.3 ± 33.3 (n=3) |
| All tests passed | 33.3 ± 33.3 (n=3) |
| Avg tests passed | 72.2 ± 14.7 (n=3) |
```

Each value is a percent of tasks: the script averages each task's rollouts
first, then reports the mean over tasks with ± one standard error. Pass two run
IDs, for example two agents or a base model and a trained checkpoint, to add a
paired change column computed on the tasks both runs scored. It also accepts a
training run ID.

Terminal-Bench has no fail-to-pass and pass-to-pass split: every test checks
the finished task. For the F2P and P2P version of these metrics, see
[swebench-opencode](../swebench-opencode/) or
[swebench-mini-swe-agent](../swebench-mini-swe-agent/). A rollout whose tests
wrote no report has no test counts, so it counts toward Solved but not the test
metrics. Errored rollouts have no score and are left out of every row.

## Run training

Terminal-Bench task files carry a canary string asking that benchmark data never
appear in training corpora. A model trained on these tasks can no longer be
evaluated cleanly on Terminal-Bench 2.0 or 2.1, which share tasks.

```bash
uv run python -m terminal_bench_harbor.train --dataset terminal-bench-2-1-smoke
```

It runs one training step of `Qwen/Qwen3.6-35B-A3B` with two rollouts of one task and
prints the training run ID. Check the run with `ac2 train get <train-id>`. It
takes the same `--agent` and `--dataset` flags as the eval; pass `--steps`,
`--samples-per-problem`, or `--problem-batch-size` to run more. The rollouts of
a step all start at once, each in its own Modal sandbox.

Each rollout gets a `max_response_len` of 65,536 tokens.

## How it works

Each job pushes your project and passes it `TerminalBenchHarness` with the agent
you chose. AC2 installs the project in a sandbox and serves the harness there.
The job selects the two Modal secrets, so only that sandbox sees them. One
sandbox, with 4 CPUs and 16 GiB, serves every rollout of the job, and the agent
runs in each task's Modal sandbox.
Everything the harness imports must be in the project's `dependencies`.

`TerminalBenchHarness` in
[`src/terminal_bench_harbor/harness.py`](src/terminal_bench_harbor/harness.py)
is the whole AC2 integration. AC2 calls its six routes:

- `/submit` receives the task and a model URL and key scoped to the rollout. It
  starts a Harbor job for the one Terminal-Bench task named in the task's
  `env_params`, creates a rollout ID, and returns it. `Idempotency-Key` makes a
  retried request return the same ID.
- `/get_status` reports `running` until the Harbor job finishes, then
  `completed`, or `failed` with Harbor's error message.
- `/collect_outputs` returns Harbor's job and trial IDs and the verifier
  rewards, or `null` for a trial with no usable reward. Harbor runs the tests
  even when the trial reports an error; the harness discards that reward unless
  the error is the agent timeout.
- `/submit_grading`, `/get_grading_status`, and `/collect_score` are the grading
  half. Harbor has already run the tests by the time the rollout finishes, so
  grading completes at once and `/collect_score` returns the verifier reward. A
  trial with no usable reward fails grading.

The task's tests run pytest with `--ctrf /logs/verifier/ctrf.json`, which Harbor
copies into the trial directory. `_test_counts` reads the summary from that
file, and `/collect_score` returns the passed and total test counts in the
score's `artifacts` next to the rewards. AC2 stores artifacts with each score,
and [`report.py`](src/terminal_bench_harbor/report.py) reads them back with
`client.analytics.scores(...)`.

`_run_harbor` builds the Harbor agent for `--agent` and points it at the URL
and key from `/submit`. The agent's model calls therefore go to the model
selected for the job, and AC2 records them even though the agent runs outside
the AC2 job.

- `opencode` gets one OpenCode provider whose `baseURL` is the URL and whose
  key is read from the sandbox environment.
- `mini-swe-agent` reads the URL and key from `OPENAI_BASE_URL` and
  `OPENAI_API_KEY` in the sandbox environment.

The harness keeps its Harbor jobs and outputs in memory, in the job's one
harness sandbox.

To put your own execution system behind the same routes, replace `_run_harbor`
with the call that submits work to your scheduler, `HarborDataset` with the
task settings your harness needs, and `RolloutOutput` with what you want
recorded.

`upload_dataset.py` gives each AC2 task the task instruction as its input and
the Harbor dataset, the dataset version's content hash, and the task name as
`env_params`.

## Source and license

The tasks are Harbor's
[`terminal-bench/terminal-bench-2`](https://hub.harborframework.com/datasets/terminal-bench/terminal-bench-2)
and
[`terminal-bench/terminal-bench-2-1`](https://hub.harborframework.com/datasets/terminal-bench/terminal-bench-2-1)
datasets. Terminal-Bench
[2.0](https://github.com/harbor-framework/terminal-bench-2/blob/main/LICENSE)
and [2.1](https://github.com/harbor-framework/terminal-bench-2-1/blob/main/LICENSE)
are released under the Apache License 2.0.
