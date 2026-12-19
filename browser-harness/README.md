# BrowserHarness

Give a browser agent a small theater booking task. The agent reads an accessibility
snapshot, fills in a guest name and clicks a show. A private reservation list determines
the score. The model never receives the answer key.

## Try it locally

Follow the [cookbook setup](../README.md#getting-started) for AC2 package index access.
Run these commands from this directory.

```sh
uv sync --extra harness
uv run --extra harness playwright install chromium
uv run --extra harness python -m unittest -v test_browser
```

The test uses a real headless browser and scripted model responses. It needs no model key
or AC2 job. Both scripts say “Booked!” but only the one that reserved the correct show
scores 1. The test also checks a wrong show, invalid grading inputs and cleanup.
If Chrome is already installed, skip the browser download and set `BROWSER_CHANNEL=chrome`.

## Build on the example

| To change | Edit |
| --- | --- |
| User request and private grading inputs | [example.py](src/browser_harness/example.py) |
| Pages, form handlers and private app state | [site.py](src/browser_harness/site.py) |
| Browser tools, observations and eight-turn budget | [agent.py](src/browser_harness/agent.py) |
| Rollout lifecycle and outcome checks | [harness.py](src/browser_harness/harness.py) |

Each rollout starts with a fresh browser and a new ticket desk. Playwright serves two
routes in memory and aborts all other requests. The browser runs without page JavaScript.
The agent uses text observations and exact accessible names. Start by adding a show in
`SHOWS` and a matching task, then test both a correct and an incorrect booking.

## Connect a model

Run the harness on a machine with Chromium installed.

```sh
uv run --extra harness uvicorn harness_server:app --host 127.0.0.1 --port 8000
```

Follow the [self-hosted smoke example](../byoh-smoke-example/README.md) for the connector
and eval setup. Use your own project and dataset names. In its dataset upload script,
import `ticket_task` from `browser_harness.example` and pass `tasks=[ticket_task()]` to
`client.datasets.add_tasks`. Use that dataset for your eval. The model must support
Chat Completions function calls. The agent uses AC2’s `CompletionClient` with the relay URL and credential supplied for
each rollout. Browser results use `FunctionCallOutput` with the matching call ID. A live eval can incur charges.

Keep this demo in a single process so grading can read the same in-memory state.
For an AC2-hosted job, provision the browser binary and system libraries in the runtime.
This example does not install them at rollout time or run generated server code.
