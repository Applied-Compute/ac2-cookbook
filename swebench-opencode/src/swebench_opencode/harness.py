from __future__ import annotations

import asyncio
import json
import math
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlparse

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
from harbor.job import Job
from harbor.models.environment_type import EnvironmentType
from harbor.models.job.config import DatasetConfig, JobConfig
from harbor.models.job.result import JobResult
from harbor.models.trial.config import AgentConfig, EnvironmentConfig
from harbor.trial.errors import AgentTimeoutError
from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError


class HarborDataset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    ref: str
    task_name: str


class TestCounts(BaseModel):
    """How many of the task's graded tests passed.

    Fail-to-pass (F2P) tests fail before the fix and must pass after it.
    Pass-to-pass (P2P) tests pass before the fix and must keep passing.
    """

    model_config = ConfigDict(extra="forbid")

    fail_to_pass_passed: int
    fail_to_pass_total: int
    pass_to_pass_passed: int
    pass_to_pass_total: int


class RolloutOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str | None = None
    trial_id: str | None = None
    trial_uri: str | None = None
    rewards: dict[str, float | int] | None = None
    tests: TestCounts | None = None
    error: str | None = None


@dataclass
class _Rollout:
    execution: asyncio.Task[JobResult]
    output: RolloutOutput | None = None


class SwebenchHarness(Harness):
    """Runs each task as a Harbor job with OpenCode and scores it with Harbor's verifier reward."""

    def __init__(self) -> None:
        self._rollouts: dict[str, _Rollout] = {}

    async def submit(self, request: SubmitRequest) -> SubmitResponse:
        try:
            dataset = HarborDataset.model_validate(request.task.env_params or {})
        except ValidationError as exc:
            raise InvalidHarnessRequestError(
                "Invalid Harbor dataset configuration"
            ) from exc

        rollout_id = f"swebench_{uuid.uuid4().hex}"
        execution = asyncio.create_task(_run_harbor(rollout_id, request, dataset))
        self._rollouts[rollout_id] = _Rollout(execution=execution)
        return SubmitResponse(rollout_id=rollout_id)

    async def get_status(self, rollout_id: str) -> StatusResponse:
        if not self._rollout(rollout_id).execution.done():
            return StatusResponse(status=RolloutStatus.running)
        output = await self._outputs(rollout_id)
        return StatusResponse(
            status=RolloutStatus.failed if output.error else RolloutStatus.completed,
            error_message=output.error and output.error[:2000],
        )

    async def collect_outputs(self, rollout_id: str) -> JsonValue:
        output = await self._outputs(rollout_id)
        return output.model_dump() if _reward(output) is not None else None

    async def submit_grading(self, request: SubmitGradingRequest) -> None:
        self._rollout(request.rollout_id)

    async def get_grading_status(self, rollout_id: str) -> GradingStatusResponse:
        output = await self._outputs(rollout_id)
        if _reward(output) is None:
            return GradingStatusResponse(
                status=GradingStatus.failed,
                error_message=output.error and output.error[:2000],
            )
        return GradingStatusResponse(status=GradingStatus.completed)

    async def collect_score(self, rollout_id: str) -> ScoreResponse:
        output = await self._outputs(rollout_id)
        reward = _reward(output)
        if reward is None:
            raise InvalidHarnessRequestError("No Harbor reward")
        reasoning = f"Harbor verifier reward={reward}"
        if (tests := output.tests) is not None:
            reasoning += (
                f"; F2P {tests.fail_to_pass_passed}/{tests.fail_to_pass_total}"
                f", P2P {tests.pass_to_pass_passed}/{tests.pass_to_pass_total}"
            )
        return ScoreResponse(
            score=reward,
            reasoning=reasoning,
            # AC2 stores artifacts with the score; report.py reads the test counts back.
            artifacts={
                "rewards": output.rewards,
                "tests": output.tests.model_dump() if output.tests else None,
                "trial_uri": output.trial_uri,
            },
        )

    async def _outputs(self, rollout_id: str) -> RolloutOutput:
        rollout = self._rollout(rollout_id)
        if rollout.output is not None:
            return rollout.output
        try:
            result = await asyncio.shield(rollout.execution)
        except Exception as exc:
            output = RolloutOutput(error=f"{type(exc).__name__}: {exc}")
        else:
            output = _output_from_result(result)
        rollout.output = output
        return output

    def _rollout(self, rollout_id: str) -> _Rollout:
        rollout = self._rollouts.get(rollout_id)
        if rollout is None:
            raise UnknownRolloutError(f"Unknown rollout {rollout_id}")
        return rollout


def _reward(output: RolloutOutput) -> float | None:
    reward = (output.rewards or {}).get("reward")
    if reward is None or not math.isfinite(reward):
        return None
    return reward


def _output_from_result(result: JobResult) -> RolloutOutput:
    if len(result.trial_results) != 1:
        return RolloutOutput(
            job_id=str(result.id),
            error=f"Harbor produced {len(result.trial_results)} trial results; expected one",
        )

    trial = result.trial_results[0]
    exception = trial.exception_info
    agent_failed = (
        exception is not None and exception.exception_type != AgentTimeoutError.__name__
    )
    output = RolloutOutput(
        job_id=str(result.id),
        trial_id=str(trial.id),
        trial_uri=trial.trial_uri,
        rewards=trial.verifier_result.rewards
        if trial.verifier_result is not None and not agent_failed
        else None,
        error=exception.exception_message if exception is not None else None,
    )
    if output.rewards is not None:
        output.tests = _test_counts(trial.trial_uri)
    if not output.error and _reward(output) is None:
        output.error = "Harbor verifier did not produce a reward"
    return output


def _test_counts(trial_uri: str) -> TestCounts | None:
    """Count passing F2P and P2P tests from the SWE-bench verifier's report.

    The verifier grades with the swebench package and saves its report to
    /logs/verifier/report.json, which Harbor copies into the trial directory.
    Returns None when the tests produced no parseable output.
    """
    report_path = Path(unquote(urlparse(trial_uri).path)) / "verifier" / "report.json"
    try:
        report = json.loads(report_path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(report, dict) or len(report) != 1:
        return None
    status = next(iter(report.values())).get("tests_status")
    if not status:
        return None
    f2p = status.get("FAIL_TO_PASS", {})
    p2p = status.get("PASS_TO_PASS", {})
    return TestCounts(
        fail_to_pass_passed=len(f2p.get("success", [])),
        fail_to_pass_total=len(f2p.get("success", [])) + len(f2p.get("failure", [])),
        pass_to_pass_passed=len(p2p.get("success", [])),
        pass_to_pass_total=len(p2p.get("success", [])) + len(p2p.get("failure", [])),
    )


async def _run_harbor(
    rollout_id: str, request: SubmitRequest, dataset: HarborDataset
) -> JobResult:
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
    job = await Job.create(
        JobConfig(
            job_name=rollout_id,
            jobs_dir=Path(tempfile.gettempdir()) / "swebench-opencode",
            n_concurrent_trials=1,
            quiet=True,
            agents=[
                AgentConfig(
                    name="opencode",
                    model_name="ac2/model",
                    kwargs={"version": "1.18.10", "opencode_config": opencode_config},
                    env={"AC2_ROLLOUT_API_KEY": request.ac_api_key},
                )
            ],
            environment=EnvironmentConfig(type=EnvironmentType.MODAL),
            datasets=[
                DatasetConfig(
                    name=dataset.name,
                    ref=dataset.ref,
                    task_names=[dataset.task_name],
                )
            ],
        )
    )
    return await job.run()
