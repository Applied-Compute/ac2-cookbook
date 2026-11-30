# OpenCode on SWE-bench through Harbor on a self-hosted harness

A [self-hosted harness](https://docs.appliedcompute.com/platform/custom-harnesses/self-hosted)
that runs the unmodified OpenCode CLI on
[SWE-bench Verified](https://www.swebench.com/) tasks. For each task the harness
starts a [Harbor](https://github.com/harbor-framework/harbor) job; Harbor runs
OpenCode in a Modal sandbox built from the task's SWE-bench image and then runs
the task's tests. AC2 serves the model OpenCode calls and records the trace.

The harness also grades: the score is the reward Harbor's verifier writes, 1
when the task is resolved and 0 otherwise. If the agent process fails, for
example because the model endpoint rejects its calls, the harness reports the
rollout as failed with no output and no score, so an outage is not counted as a
wrong answer.

Use it as the starting point for a coding agent that needs a sandbox per
rollout: in [`harness.py`](src/swebench_opencode/harness.py), replace Harbor's
`opencode` agent in `_run_harbor` with your agent, or the Harbor dataset with
your own tasks.

The harness is a `Harness` class. You can serve it yourself behind the
connector, as below, or [hand it to AC2](#run-it-on-ac2-instead), which hosts it
in a sandbox for the job.

You need the AC2 CLI, Harness Connector credentials, and:

- A [Modal](https://modal.com) account. The sandboxes run there and Modal bills
  you for them.
- An OpenAI API key for the eval's model, `gpt-5.6-luna`. Training calls the
  model being trained and needs no key.

## Set up the project

Install AC2 first ([docs](https://docs.appliedcompute.com)): have an agent follow [agents.md](https://platform.appliedcompute.com/agents.md), or run `curl -fsSL https://api.appliedcompute.com/install.sh | sh`.

```bash
ac2 project init
uv sync --extra harness
uv run modal setup
uv run python upload_dataset.py
ac2 secrets put --key OPENAI_API_KEY --value <openai-api-key>
```

`modal setup` stores a Modal token on your machine; it is never sent to AC2.
`upload_dataset.py` downloads two SWE-bench Verified tasks through Harbor
(`astropy__astropy-12907` and `django__django-11099`) and uploads them to the
`swebench-opencode-smoke` dataset. Pass `--instance-id <id>` one or more times
to choose other tasks.

## Start your services

Start the Harness API on `http://127.0.0.1:8000`:

```bash
uv run --extra harness uvicorn harness_server:app
```

Start the connector in a second terminal. An organization admin creates its
credentials once with `ac2 harness credentials create`.

```bash
export AC2_SERVICE_CLIENT_ID=svc_...
export AC2_SERVICE_CLIENT_SECRET=...

ac2 harness connect \
  --project-id <project-id> \
  --upstream http://127.0.0.1:8000
```

`<project-id>` is the `prj_...` ID in your project's URL on the platform. Add
`--transport https` if your network only allows plain HTTPS. Keep both running.

## Run the eval

In a third terminal, without the connector variables:

```bash
uv run python -m swebench_opencode.eval
```

It runs the two tasks through your harness, one at a time, and prints the eval
ID. Check the result with `ac2 eval get <eval-id>`. The first rollout of a task
is slower because Modal builds an image from the task's public SWE-bench image.

## Run training

With the Harness API and connector still running:

```bash
uv run python -m swebench_opencode.train
```

It runs one training step of `Qwen/Qwen3-4B` with two rollouts of one task
through your harness and prints the training run ID. Check the run with
`ac2 train get <train-id>`. Pass `--steps`, `--samples-per-problem`, or
`--problem-batch-size` to run more. `global_sampling_concurrency` is set to the
number of rollouts in a step, so they all reach your harness at once, each in
its own sandbox.

## Run it on AC2 instead

AC2 can host the same `SwebenchHarness`, so you need neither the Harness API nor
the connector. Harbor still starts each task's sandbox on Modal, so store a
token ID and secret from your Modal workspace settings as AC2 secrets once, then
pass the harness to the job:

```bash
ac2 secrets put --key MODAL_TOKEN_ID --value <modal-token-id>
ac2 secrets put --key MODAL_TOKEN_SECRET --value <modal-token-secret>
uv run python -m swebench_opencode.hosted_eval
uv run python -m swebench_opencode.hosted_train
```

The job pushes your project, and AC2 installs it in a sandbox and serves
`SwebenchHarness` there. The jobs select the two Modal secrets, so only that
sandbox sees them. That sandbox has no `git`, so the tasks come from a Harbor Hub
package, which Harbor downloads over HTTPS, rather than a git-backed registry
dataset. One sandbox, with 4 CPUs and 16 GiB, serves every rollout of
the job; OpenCode and the tests still run in each task's Modal sandbox.
Everything the harness imports is in the project's `dependencies`, not an
optional extra.

## How it works

`SwebenchHarness` in [`harness.py`](src/swebench_opencode/harness.py) is the
whole AC2 integration, and [`harness_server.py`](harness_server.py) serves it
when you run it yourself. AC2 calls its six routes:

- `/submit` receives the task and a model URL and key scoped to the rollout. It
  starts a Harbor job for the one SWE-bench task named in the task's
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

Harbor's verifier grades with the `swebench` package, as the official SWE-bench
harness does. The task's settings give OpenCode and the tests 50 minutes each.

`_run_harbor` configures Harbor's `opencode` agent with one OpenCode provider
whose `baseURL` is the URL from `/submit` and whose key is read from the
sandbox environment. OpenCode's model calls therefore go to the model selected
for the job, and AC2 records them even though the sandbox is outside the AC2
job.

The server keeps its Harbor jobs and outputs in memory. Store them in a
database before you restart the server mid-run or run more than one replica.

`upload_dataset.py` gives each AC2 task the issue text as its input and the
Harbor dataset, its ref, and the task name as `env_params`.

## Source and license

The tasks are the Harbor Hub dataset `swe-bench/swe-bench-verified`, built from
[SWE-bench Verified](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified).
SWE-bench is released under the
[MIT License](https://github.com/SWE-bench/SWE-bench/blob/main/LICENSE).
