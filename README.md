# AC2 Cookbook

Runnable examples for evaluating and training agents on
[AC2](https://docs.appliedcompute.com/) with your own harness.

Each benchmark example is a
[harness](https://docs.appliedcompute.com/platform/harnesses) that AC2 hosts:
the job passes a `Harness` class from your project, and AC2 runs it in a
sandbox, serves the model, and runs the eval or training job.
[byoh-smoke-example](byoh-smoke-example/) also shows the
[self-hosted](https://docs.appliedcompute.com/platform/custom-harnesses/self-hosted)
setup, where the harness runs on your infrastructure behind the Harness
Connector.

## Getting started

Install AC2 ([docs](https://docs.appliedcompute.com)): have an agent follow
[agents.md](https://platform.appliedcompute.com/agents.md), or run
`curl -fsSL https://api.appliedcompute.com/install.sh | sh`. The installer logs
you in and gives `uv` access to the AC2 package index, which every example's
`uv sync` installs `ac2` from. If `uv sync` cannot authenticate, run
`ac2 login` again.

You also need:

- An OpenAI API key for the evals' model, stored as an AC2 secret.
- A [Modal](https://modal.com) account for `swebench-opencode`,
  `swebench-mini-swe-agent` and `terminal-bench-harbor`, which run their
  sandboxes there. Their READMEs store a Modal token ID and secret as AC2
  secrets.
- Harness Connector credentials, only to run `byoh-smoke-example` self-hosted.
  An organization admin creates them once with `ac2 harness credentials create`.

Start with [byoh-smoke-example](byoh-smoke-example/). It runs the smallest
harness on three questions, so you can check your setup before you run a
benchmark.

## Examples

Apart from the smoke example, each one uses a public benchmark. Every benchmark
README follows the same steps: set up the project, run the eval, then run
training. The benchmark READMEs end with How it works.

| Directory | Benchmark | Shows |
| --- | --- | --- |
| [byoh-smoke-example](byoh-smoke-example/) | Three factual questions | The smallest harness: one model call per rollout |
| [swebench-opencode](swebench-opencode/) | SWE-bench Verified | A coding agent (OpenCode) run through Harbor on Modal, with F2P/P2P test metrics |
| [swebench-mini-swe-agent](swebench-mini-swe-agent/) | SWE-bench Verified | A bash-only coding agent (mini-swe-agent) run through Harbor on Modal, with F2P/P2P test metrics |
| [tau2bench](tau2bench/) | tau2-bench (airline, retail) | A customer-service agent |
| [terminal-bench-harbor](terminal-bench-harbor/) | Terminal-Bench | A terminal agent run through Harbor on Modal, with per-test metrics |
| [geo3k-vlm](geo3k-vlm/) | Geometry3K | Training a vision-language model |

## How AC2 runs a harness

- **Harness**: a `Harness` subclass in your project. Its six methods start a
  rollout (one attempt at one task), report its status, collect its outputs,
  and grade it.
- **Hosting**: the eval or training config takes an instance of the class. The
  job pushes your project, and AC2 installs it in a sandbox and serves the
  harness there for the job, so everything the harness imports must be in the
  project's `dependencies`. Secrets the harness needs, such as the Modal token,
  are selected on the job with `secrets=[...]`.
- **Model endpoint**: each rollout request carries a URL and key. Your agent
  sends its model calls there; AC2 serves the model selected for the job (in
  training, the model being trained) and records the trace.
- **Grading**: the harness scores each rollout and returns the score to AC2.
  It can return extra per-rollout metrics in the score's `artifacts`; the
  SWE-bench and Terminal-Bench examples record test pass counts there and read
  them back with a `report` module.

The [harness docs](https://docs.appliedcompute.com/platform/harnesses) describe
the class and its methods. To run the same class on your own infrastructure
instead, see [byoh-smoke-example](byoh-smoke-example/), which serves it behind
the Harness Connector.
