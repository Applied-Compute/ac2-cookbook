from __future__ import annotations

import argparse

import uvicorn

from terminal_bench_harbor.harness import AGENTS, TerminalBenchHarness


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--agent", choices=AGENTS, default="opencode")
    args = parser.parse_args()
    app = TerminalBenchHarness(agent=args.agent).app()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
