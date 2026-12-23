# OpenCode on SWE-bench Multimodal through Harbor, hosted by AC2

A [harness](https://docs.appliedcompute.com/platform/harnesses) that runs the
unmodified OpenCode CLI on
[SWE-bench Multimodal](https://www.swebench.com/multimodal.html) tasks with a
vision-language model. The tasks are JavaScript issues (Chart.js, p5.js,
marked, react-pdf, and wp-calypso), most of whose reports include screenshots.
For each task the harness starts a
[Harbor](https://github.com/harbor-framework/harbor) job; Harbor runs OpenCode
in a Modal sandbox built from the task's SWE-bench image and then runs the
task's tests. AC2 hosts the harness, serves the model OpenCode calls, and
records the trace.

While OpenCode runs, the sandbox can reach only the model's host, so the agent
cannot download the upstream fix. The screenshots therefore ship inside each
task: the issue text points at files in `/testbed/issue_screenshots/`, and
OpenCode's `read` tool sends an image file to the model as an image.

The harness also grades: the score is the reward Harbor's verifier writes, 1
when the task is resolved and 0 otherwise. If the agent process fails, for
example because the model endpoint rejects its calls, the harness reports the
rollout as failed with no output and no score, so an outage is not counted as a
wrong answer.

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

`upload_dataset.py` reads the dev split of SWE-bench Multimodal at a pinned
revision, downloads each issue's screenshots, and creates three datasets:

- `swebench-multimodal-train`: 75 tasks.
- `swebench-multimodal-heldout`: 19 tasks for evaluation, every fifth of the
  tasks that are not smoke tasks.
- `swebench-multimodal-smoke`: three training tasks, `chartjs__Chart.js-8162`,
  `diegomura__react-pdf-433`, and `markedjs__marked-1435`.

The dev split has 102 tasks. Eight are left out. Five have tests that fail
with the gold patch applied or pass without any change:

- `Automattic__wp-calypso-21635`: the gold patch adds the `cpf` npm package,
  which the image does not have and the eval script does not install.
- `diegomura__react-pdf-1552`: its `FAIL_TO_PASS` test file is renamed by the
  test patch, so the test never reports a result.
- `processing__p5.js-3709`: with the gold patch, the existing WebGL test
  `blendModes change pixel colors as expected` fails.
- `processing__p5.js-3680` and `processing__p5.js-4561`: their tests pass
  without any change to the code.

Two have existing tests that fail on some runs with the gold patch applied,
on a timeout or a download: `processing__p5.js-5771` failed in four of six runs
and `processing__p5.js-5855` in one of five. The other 11 p5.js tasks passed
every run.

The last, `Automattic__wp-calypso-23991`, has a 10 MB GIF as its screenshot.
The task is then 14 MB, over the 8 MB that AC2 accepts in the request that
carries a task to the harness, so its rollouts fail with HTTP 413.

Of the 94 tasks kept, 87 have at least one screenshot in the issue; seven
Chart.js tasks have none. The upload is about 34 MB, most of it screenshots. The
510-task test split is not used because its tests are not public.

Running the upload again adds nothing. If you change how `upload_dataset.py`
builds a task, upload into a new project: a changed task is added beside the
old one, not in place of it.

## Run the eval

```bash
uv run python -m swebench_multimodal.eval
```

It runs the three smoke tasks through the harness on `gpt-6-luna` and prints
the eval ID. Check the result with `ac2 eval get <eval-id>`. Pass
`--dataset swebench-multimodal-heldout` for the held-out tasks, and `--model`
for another model. The first rollout of a task is slower because Modal builds
an image from the task's public SWE-bench image.

## Run training

```bash
uv run python -m swebench_multimodal.train
```

It runs one training step of `Qwen/Qwen3.8-27B-VL` with two rollouts of one
smoke task and prints the training run ID. Check the run with
`ac2 train get <train-id>`. Pass `--dataset swebench-multimodal-train`,
`--steps`, `--samples-per-problem`, or `--problem-batch-size` to run more. The
`-VL` suffix on the model name enables image training. Each rollout gets a
`max_response_len` of 131,072 tokens, which counts what the tools return as
well as what the model writes.

## How it works

Each job pushes your project and passes it `SwebenchMultimodalHarness`. AC2
installs the project in a sandbox and serves the harness there; OpenCode and
the tests run in each task's Modal sandbox. The jobs select the two Modal
secrets, so only the harness sandbox sees them. Everything the harness imports
must be in the project's `dependencies`.

Harbor has no SWE-bench Multimodal dataset, so `upload_dataset.py` builds each
Harbor task the way Harbor's SWE-bench adapter does and stores the whole task
directory in the AC2 task's `env_params`, with the screenshots base64-encoded:

- `environment/Dockerfile` starts from the task's prebuilt
  `swebench/sweb.eval.x86_64.*` image, installs ripgrep, and copies the
  screenshots to `/testbed/issue_screenshots/`. OpenCode's `grep` and `glob`
  tools download ripgrep on first use, which fails once the network is off.
  The repository is `/testbed`. The image makes every file executable, so the
  Dockerfile turns off git's `core.fileMode`; otherwise `git status` and
  `git diff` list every file. The repository's `.git/info/exclude` hides the
  screenshots from git. With the screenshots outside the repository,
  `gpt-6-luna` looked for them inside it.
- `instruction.md` is the issue text with each screenshot URL replaced by the
  file's path, and a closing sentence that points at the screenshots.
  Without that sentence `gpt-6-luna` did not open the screenshots. A link that
  is not an image stays a URL.
- `task.toml` has the adapter's timeouts and resources, and unlike the adapter
  sets `network_mode = "no-network"` for the agent. The harness adds the host of
  the model URL to the allowlist, so while OpenCode runs the sandbox reaches
  that host and nothing else. With open internet access, `Qwen/Qwen3.8-27B-VL`
  downloaded the upstream fix from GitHub in every rollout it solved. Other
  links in an issue, such as attached sample files, are unreachable too. The
  sandbox is online while Harbor installs OpenCode and while the tests run,
  in the same sandbox, so a process the agent left running would be online
  during the tests.
- `tests/eval.sh` is the `swebench` package's eval script for the task, and
  `tests/parse.py` grades its log with `swebench`'s report code, as the
  official SWE-bench harness does. Some eval scripts install packages or
  download test fixtures, so the tests need network access.
- `solution/solve.sh` applies the gold patch, for Harbor's `oracle` agent.

`SwebenchMultimodalHarness` in [`harness.py`](src/swebench_multimodal/harness.py)
is the whole AC2 integration. AC2 calls its six routes:

- `/submit` receives the task and a model URL and key scoped to the rollout. It
  writes the task directory from `env_params`, starts a Harbor job for it,
  creates a rollout ID, and returns it. `Idempotency-Key` makes a retried
  request return the same ID.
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

`_run_harbor` configures Harbor's `opencode` agent with one OpenCode provider
whose `baseURL` is the URL from `/submit` and whose key is read from the
sandbox environment. The provider's model declares image input, so when
OpenCode reads a screenshot it sends the image to the model in a user message.
Without that declaration OpenCode replaces the image with an error message.
The task images pin the repository's Node version with nvm in `/usr/local/nvm`,
so the agent's environment sets `NVM_DIR` and clears `NODE_VERSION`, and
Harbor installs OpenCode's own Node in `~/.nvm`. `BASH_ENV` names a file the
Dockerfile writes that puts the repository's Node first on `PATH`, so the
commands OpenCode runs use the same Node as the tests.
The task's settings give OpenCode and the tests 50 minutes each.

The harness keeps its Harbor jobs and outputs in memory, in the job's one
harness sandbox.

## Source and license

The tasks come from the dev split of
[SWE-bench Multimodal](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Multimodal).
SWE-bench is released under the
[MIT License](https://github.com/SWE-bench/SWE-bench/blob/main/LICENSE). The
screenshots are the ones attached to each task's GitHub issue.
