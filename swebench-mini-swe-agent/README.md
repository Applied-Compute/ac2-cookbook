# mini-swe-agent on SWE-bench through Harbor, hosted by AC2

A [harness](https://docs.appliedcompute.com/platform/harnesses) that runs the
[mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) on
[SWE-bench Verified](https://www.swebench.com/) tasks. mini-swe-agent is a
small bash-only agent: each turn the model writes one shell command, and the
agent runs it and returns the output. For each task the harness
starts a [Harbor](https://github.com/harbor-framework/harbor) job; Harbor runs
mini-swe-agent in a Modal sandbox built from the task's SWE-bench image and then
runs the task's tests. AC2 hosts the harness, serves the model mini-swe-agent
calls, and
records the trace.

The harness also grades: the score is the reward Harbor's verifier writes, 1
when the task is resolved and 0 otherwise. If the agent process fails, for
example because the model endpoint rejects its calls, the harness reports the
rollout as failed with no output and no score, so an outage is not counted as a
wrong answer.

Use it as the starting point for a coding agent that needs a sandbox per
rollout: in [`harness.py`](src/swebench_mini_swe_agent/harness.py), replace
Harbor's `mini-swe-agent` agent in `_run_harbor` with your agent, or the Harbor
dataset with
your own tasks.

You need the AC2 CLI and:

- A [Modal](https://modal.com) account. The sandboxes run there and Modal bills
  you for them. Create a token ID and secret in your Modal workspace settings.
- An OpenAI API key for the eval's model, `gpt-6-luna`. Training calls the
  model being trained and needs no key.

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

`upload_dataset.py` downloads two SWE-bench Verified tasks through Harbor
(`astropy__astropy-12907` and `django__django-11099`) and uploads them to the
`swebench-mini-swe-agent-smoke` dataset. Pass `--instance-id <id>` one or more times
to choose other tasks.

## Run the eval

```bash
uv run python -m swebench_mini_swe_agent.eval
```

It runs the two tasks through the harness, one at a time, and prints the eval
ID. Check the result with `ac2 eval get <eval-id>`. The first rollout of a task
is slower because Modal builds an image from the task's public SWE-bench image,
and every rollout installs mini-swe-agent in its sandbox before it starts.

## Report test metrics

A SWE-bench task counts as resolved only when every graded test passes. Two
groups of tests are graded:

- **Fail-to-pass (F2P)** tests fail on the original code and must pass after
  the fix. They check the requested behaviour.
- **Pass-to-pass (P2P)** tests pass on the original code and must keep passing.
  They catch regressions elsewhere in the repository.

The harness records how many of each passed with every score, so you can see
partial progress and regressions, not just the resolve rate:

```bash
uv run python -m swebench_mini_swe_agent.report <eval-id>
```

The output looks like this, here for a small eval:

```text
| Metric | eval_... |
|---|---|
| Resolved | 50.0 ± 50.0 (n=2) |
| All F2P passed | 50.0 ± 50.0 (n=2) |
| Avg F2P passed | 75.0 ± 25.0 (n=2) |
| No P2P broken | 100.0 ± 0.0 (n=2) |
| Avg P2P passed | 100.0 ± 0.0 (n=2) |
```

Each value is a percent of tasks: the script averages each task's rollouts
first, then reports the mean over tasks with ± one standard error. Pass two run
IDs, for example a base model's eval and a trained checkpoint's, to add a
paired change column computed on the tasks both runs scored. It also accepts a
training run ID.

- **Resolved:** the rollout's reward is 1.
- **All F2P passed** and **Avg F2P passed:** whether every F2P test passed, and
  the share that did.
- **No P2P broken** and **Avg P2P passed:** whether every P2P test still
  passed, and the share that did.

A rollout whose tests produced no parseable output has no test counts, so it
counts toward Resolved but not the test metrics. Errored rollouts have no score
and are left out of every row.

## Run training

```bash
uv run python -m swebench_mini_swe_agent.train
```

It runs one training step of `Qwen/Qwen3-4B` with two rollouts of one task
through the harness and prints the training run ID. Check the run with
`ac2 train get <train-id>`. Pass `--steps`, `--samples-per-problem`, or
`--problem-batch-size` to run more. `global_sampling_concurrency` is set to the
number of rollouts in a step, so they all reach the harness at once, each in
its own sandbox.

## How it works

Each job pushes your project and passes it `SwebenchHarness`. AC2 installs the
project in a sandbox and serves the harness there; one sandbox, with 4 CPUs and
16 GiB, serves every rollout of the job, while mini-swe-agent and the tests run in
each task's Modal sandbox. The jobs select the two Modal secrets, so only the
harness sandbox sees them. Everything the harness imports must be in the
project's `dependencies`. The harness sandbox has no `git`, so the tasks come
from a Harbor Hub package, which Harbor downloads over HTTPS, rather than a
git-backed registry dataset.

`SwebenchHarness` in [`harness.py`](src/swebench_mini_swe_agent/harness.py) is the
whole AC2 integration. AC2 calls its six routes:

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
harness does, and saves the package's report, including which F2P and P2P tests
passed, as `verifier/report.json` in the trial directory. `_test_counts` reads
that file, and `/collect_score` returns the counts in the score's `artifacts`
next to the rewards. AC2 stores artifacts with each score, and
[`report.py`](src/swebench_mini_swe_agent/report.py) reads them back with
`client.analytics.scores(...)`. To report other metrics, add them to the
artifacts the same way. The task's settings give mini-swe-agent and the tests 50
minutes each.

`_run_harbor` configures Harbor's `mini-swe-agent` agent, pinned to version
2.4.6, with the model name `openai/model` and the URL and key from `/submit` in
`OPENAI_BASE_URL` and `OPENAI_API_KEY`. Harbor installs mini-swe-agent in the
task's sandbox and runs it there with its default configuration, so its
commands run in the SWE-bench environment. Its model calls go through LiteLLM's
OpenAI-compatible client to the model selected for the job, and AC2 records
them even though the sandbox is outside the AC2 job. To change the agent's
prompts or limits, pass mini-swe-agent's `config` (a dict in its YAML config
format) in the agent's `kwargs`.

The harness keeps its Harbor jobs and outputs in memory, in the job's one
harness sandbox.

`upload_dataset.py` gives each AC2 task the issue text as its input and the
Harbor dataset, its ref, and the task name as `env_params`.

## Source and license

The tasks are the Harbor Hub dataset `swe-bench/swe-bench-verified`, built from
[SWE-bench Verified](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified).
SWE-bench is released under the
[MIT License](https://github.com/SWE-bench/SWE-bench/blob/main/LICENSE).
mini-swe-agent is released under the
[MIT License](https://github.com/SWE-agent/mini-swe-agent/blob/main/LICENSE.md).
