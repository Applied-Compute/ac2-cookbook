# Terminal-Bench through Harbor on a self-hosted harness

[Terminal-Bench](https://www.tbench.ai/) 2.0 or 2.1 as a
[self-hosted harness](https://docs.appliedcompute.com/platform/custom-harnesses/self-hosted)
whose API is a front for an execution system you already run. For each task the
harness starts a [Harbor](https://github.com/harbor-framework/harbor) job;
Harbor runs the agent you choose (OpenCode, Terminus 2, or mini-swe-agent)
against a Modal sandbox and then runs the task's tests. AC2 supplies the model
endpoint for the agent, records the trace, and stores the score your harness
returns.

The harness also grades: the score is the reward Harbor's verifier writes. If
the agent process fails, for example because the model endpoint rejects its
calls, the harness reports the rollout as failed with no output and no score. A
trial that ends at the task's agent timeout keeps its reward.

You need the AC2 CLI, Harness Connector credentials, a
[Modal](https://modal.com) account, and an OpenAI API key for the eval's model.
AC2 can also [host the harness](#run-it-on-ac2-instead), in which case you need
neither the Harness API nor the connector.

## Set up the project

Install AC2 first ([docs](https://docs.appliedcompute.com)): have an agent follow [agents.md](https://platform.appliedcompute.com/agents.md), or run `curl -fsSL https://api.appliedcompute.com/install.sh | sh`.

```bash
ac2 project init
uv sync --extra harness
uv run modal setup
uv run --extra harness python upload_dataset.py
ac2 secrets put --key OPENAI_API_KEY --value <openai-api-key>
```

`modal setup` opens a browser to log in and saves a Modal token on your
machine. `upload_dataset.py` downloads Terminal-Bench 2.0 through Harbor and
creates the `terminal-bench` dataset with all 89 tasks and
`terminal-bench-smoke` with three short ones (`fix-git`,
`openssl-selfsigned-cert`, and `regex-log`). The eval job calls the eval's
model, `gpt-5.6-luna`, so the OpenAI key is stored in AC2; the agent only
receives a key scoped to its rollout.

Pass `--version 2.1` to upload Terminal-Bench 2.1 instead, as
`terminal-bench-2-1` and `terminal-bench-2-1-smoke` with the same three tasks.
The version is only an upload flag: each task records its Harbor dataset, the
pinned version, and the task name, so the harness runs either.

## Start your services

Start the Harness API on `http://127.0.0.1:8000`:

```bash
uv run --extra harness python harness_server.py
```

`--agent` sets the agent Harbor runs for every rollout:

- `opencode`, the default, runs the OpenCode CLI in the sandbox.
- `terminus-2` runs Harbor's Terminus 2 on your machine. It drives a tmux
  session in the sandbox and summarizes its history when its context runs low.
- `mini-swe-agent` installs mini-swe-agent in the sandbox and runs it there.

Start the connector in a second terminal. An organization admin creates its
credentials once with `ac2 harness credentials create`.

```bash
export AC2_SERVICE_CLIENT_ID=svc_...
export AC2_SERVICE_CLIENT_SECRET=...

ac2 harness connect \
  --project-id <project-id> \
  --upstream http://127.0.0.1:8000
```

`<project-id>` is the `prj_...` ID in your project's URL on the platform.

Add `--transport https` if your network only allows plain HTTPS. Keep both
running.

## Run the eval

In a third terminal, without the connector variables:

```bash
uv run python -m terminal_bench_harbor.eval
```

It runs the three tasks in `terminal-bench-smoke` on `gpt-5.6-luna` through
your harness and prints the eval ID. Check the result with
`ac2 eval get <eval-id>`. Each task starts its own Modal sandbox and gives the
agent 15 minutes. Pass `--model` for another model, and
`--dataset terminal-bench-2-1-smoke` for the Terminal-Bench 2.1 tasks.

Pass `--dataset terminal-bench` or `--dataset terminal-bench-2-1` to run all 89
tasks. Terminal-Bench sets each task's agent timeout, and some tasks allow the
agent two hours or more. AC2 waits two hours for a rollout and then records it
as an error. The harness contract has no cancel call, so the Harbor trial and
its Modal sandbox keep running until Harbor's own timeout.

The example stops at eval: Terminal-Bench task files carry a canary string
asking that benchmark data never appear in training corpora.

## Run it on AC2 instead

AC2 can host the same `TerminalBenchHarness`, so you need neither the Harness
API nor the connector. Harbor still starts each task's sandbox on Modal, so
store a token ID and secret from your Modal workspace settings as AC2 secrets
once, then pass the harness to the eval:

```bash
ac2 secrets put --key MODAL_TOKEN_ID --value <modal-token-id>
ac2 secrets put --key MODAL_TOKEN_SECRET --value <modal-token-secret>
uv run python -m terminal_bench_harbor.hosted_eval --agent terminus-2
```

It takes the same `--dataset` and `--model` flags as `eval.py`. The job pushes
your project, and AC2 installs it in a sandbox and serves
`TerminalBenchHarness` there with the agent you pass. The eval selects the two
Modal secrets, so only that sandbox sees them. One sandbox, with 4 CPUs and
16 GiB, serves every rollout of the eval: Terminus 2 runs there, while OpenCode
and mini-swe-agent run in each task's Modal sandbox. Everything the harness
imports is in the project's `dependencies`, not an optional extra.

## How it works

`TerminalBenchHarness` in
[`src/terminal_bench_harbor/harness.py`](src/terminal_bench_harbor/harness.py)
is the whole AC2 integration, and [`harness_server.py`](harness_server.py)
serves it when you run it yourself. AC2 calls its six routes:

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

`_run_harbor` builds the Harbor agent for `--agent` and points it at the URL
and key from `/submit`. The agent's model calls therefore go to the model
selected for the job, and AC2 records them even though the agent runs outside
the AC2 job.

- `opencode` gets one OpenCode provider whose `baseURL` is the URL and whose
  key is read from the sandbox environment.
- `terminus-2` calls the model from the harness process through LiteLLM. The
  key goes in `llm_kwargs` rather than an environment variable, so concurrent
  rollouts each use their own. Terminus 2 cannot look up the context size of
  the model AC2 serves, so `max_input_tokens` (128,000 by default) and
  `TERMINUS_MAX_OUTPUT_TOKENS` set when it summarizes; lower them for a model
  with a smaller context.
- `mini-swe-agent` reads the URL and key from `OPENAI_BASE_URL` and
  `OPENAI_API_KEY` in the sandbox environment.

The server keeps its Harbor jobs and outputs in memory. To run more than one
replica or survive a restart, store the idempotency keys, the mapping from
rollout ID to job ID, and the outputs in a database.

To put your own execution system behind the same routes, replace `_run_harbor`
with the call that submits work to your scheduler, `HarborDataset` with the
task settings your server needs, and `RolloutOutput` with what you want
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
