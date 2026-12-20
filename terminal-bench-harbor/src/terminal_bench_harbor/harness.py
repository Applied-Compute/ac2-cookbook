from __future__ import annotations

import asyncio
import json
import math
import tempfile
import uuid
from pathlib import Path
from urllib.parse import urlparse

from ac2.harness import (
    GradingStatus,
    GradingStatusResponse,
    Harness,
    InvalidHarnessRequestError,
    RolloutStatus,
    ScoreResponse,
    StatusResponse,
    SubmitGradingRequest,
    SubmitRequest,
    SubmitResponse,
    UnknownRolloutError,
)
from ac2.runtime.harbor.sandbox import AC2_SANDBOX_ENVIRONMENT
from harbor.job import Job
from harbor.models.job.config import DatasetConfig, JobConfig
from harbor.models.job.result import JobResult
from harbor.models.trial.config import AgentConfig, EnvironmentConfig
from harbor.trial.errors import AgentTimeoutError
from pydantic import BaseModel, ConfigDict, ValidationError

AGENTS = ("opencode", "mini-swe-agent")


class HarborDataset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    ref: str
    task_name: str


class RolloutOutput(BaseModel):
    trial_uri: str
    reward: float
    tests: dict[str, int] | None


class TerminalBenchHarness(Harness):
    """Runs each task as a Harbor job with one agent and scores it with Harbor's verifier reward."""

    def __init__(self, agent: str = "opencode") -> None:
        if agent not in AGENTS:
            raise ValueError(f"agent must be one of {AGENTS}, got {agent!r}")
        self._agent = agent
        self._rollouts: dict[str, asyncio.Task[RolloutOutput]] = {}

    async def submit(self, request: SubmitRequest) -> SubmitResponse:
        try:
            dataset = HarborDataset.model_validate(request.task.env_params or {})
        except ValidationError as exc:
            raise InvalidHarnessRequestError(
                "Invalid Harbor dataset configuration"
            ) from exc
        rollout_id = f"rollout_{uuid.uuid4().hex}"
        self._rollouts[rollout_id] = asyncio.create_task(
            run_rollout(request, dataset, self._agent)
        )
        return SubmitResponse(rollout_id=rollout_id)

    async def get_status(self, rollout_id: str) -> StatusResponse:
        rollout = self._rollout(rollout_id)
        if not rollout.done():
            return StatusResponse(status=RolloutStatus.running)
        if rollout.exception() is not None:
            return StatusResponse(
                status=RolloutStatus.failed, error_message=_error_message(rollout)
            )
        return StatusResponse(status=RolloutStatus.completed)

    async def collect_outputs(self, rollout_id: str) -> dict[str, object] | None:
        rollout = self._rollout(rollout_id)
        if rollout.exception() is not None:
            return None
        return rollout.result().model_dump()

    async def submit_grading(self, request: SubmitGradingRequest) -> None:
        # Harbor ran the tests at the end of the rollout, so the score is already known.
        self._rollout(request.rollout_id)

    async def get_grading_status(self, rollout_id: str) -> GradingStatusResponse:
        rollout = self._rollout(rollout_id)
        if rollout.exception() is not None:
            return GradingStatusResponse(
                status=GradingStatus.failed, error_message=_error_message(rollout)
            )
        return GradingStatusResponse(status=GradingStatus.completed)

    async def collect_score(self, rollout_id: str) -> ScoreResponse:
        output = self._rollout(rollout_id).result()
        return ScoreResponse(
            score=output.reward,
            reasoning=f"Harbor verifier reward={output.reward}",
            artifacts={"tests": output.tests, "trial_uri": output.trial_uri},
        )

    async def stop(self, rollout_id: str) -> None:
        if (rollout := self._rollouts.pop(rollout_id, None)) is not None:
            # Harbor terminates the trial's sandbox when its job is cancelled.
            rollout.cancel()

    def _rollout(self, rollout_id: str) -> asyncio.Task[RolloutOutput]:
        if rollout_id not in self._rollouts:
            raise UnknownRolloutError(f"Unknown rollout {rollout_id}")
        return self._rollouts[rollout_id]


async def run_rollout(
    request: SubmitRequest, dataset: HarborDataset, agent: str
) -> RolloutOutput:
    job = await Job.create(
        JobConfig(
            job_name=uuid.uuid4().hex,
            jobs_dir=Path(tempfile.gettempdir()) / "terminal-bench-harbor",
            n_concurrent_trials=1,
            quiet=True,
            agents=[_agent_config(request, agent)],
            environment=EnvironmentConfig(import_path=AC2_SANDBOX_ENVIRONMENT),
            datasets=[
                DatasetConfig(
                    name=dataset.name, ref=dataset.ref, task_names=[dataset.task_name]
                )
            ],
        )
    )
    return _output(await job.run())


def _agent_config(request: SubmitRequest, agent: str) -> AgentConfig:
    if agent == "mini-swe-agent":
        return AgentConfig(
            name="mini-swe-agent",
            # "openai/" sends model calls to the OpenAI-compatible endpoint AC2 serves.
            model_name="openai/model",
            kwargs={"version": "2.4.6"},
            env={
                "OPENAI_API_KEY": request.ac_api_key,
                "OPENAI_BASE_URL": request.ac_api_url,
            },
        )
    opencode_config = {
        "$schema": "https://opencode.ai/config.json",
        "agent": {"title": {"disable": True}},
        "provider": {
            "ac2": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "AC2 custom harness",
                "options": {
                    "apiKey": "{env:AC2_ROLLOUT_API_KEY}",
                    "baseURL": request.ac_api_url,
                },
                "models": {"model": {"name": "Model selected by AC2"}},
            }
        },
    }
    return AgentConfig(
        name="opencode",
        model_name="ac2/model",
        kwargs={"version": "1.18.10", "opencode_config": opencode_config},
        env={"AC2_ROLLOUT_API_KEY": request.ac_api_key},
    )


def _output(result: JobResult) -> RolloutOutput:
    (trial,) = result.trial_results
    error = trial.exception_info
    # A trial that ends at the agent timeout keeps its reward; any other agent error fails the rollout.
    if error is not None and error.exception_type != AgentTimeoutError.__name__:
        raise RuntimeError(error.exception_message)
    reward = (
        trial.verifier_result.rewards.get("reward") if trial.verifier_result else None
    )
    if reward is None or not math.isfinite(reward):
        raise RuntimeError("Harbor verifier did not produce a reward")
    return RolloutOutput(
        trial_uri=trial.trial_uri,
        reward=reward,
        tests=_test_counts(Path(urlparse(trial.trial_uri).path)),
    )


def _test_counts(trial_dir: Path) -> dict[str, int] | None:
    """Count passing tests in the CTRF report the task's pytest run writes."""
    try:
        summary = json.loads((trial_dir / "verifier" / "ctrf.json").read_text())[
            "results"
        ]["summary"]
    except (OSError, ValueError, KeyError):
        return None
    return {"passed": summary["passed"], "total": summary["tests"]}


def _error_message(rollout: asyncio.Task[RolloutOutput]) -> str:
    exc = rollout.exception()
    return f"{type(exc).__name__}: {exc}"[:2000]
