from __future__ import annotations

import asyncio
import base64
import math
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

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
from harbor.models.job.config import JobConfig
from harbor.models.job.result import JobResult
from harbor.models.trial.config import AgentConfig, EnvironmentConfig, TaskConfig
from harbor.trial.errors import AgentTimeoutError
from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError


class HarborTask(BaseModel):
    """A Harbor task directory: text files, plus base64 files such as screenshots."""

    model_config = ConfigDict(extra="forbid")

    name: str
    files: dict[str, str]
    binary_files: dict[str, str] = {}


class RolloutOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str | None = None
    trial_id: str | None = None
    trial_uri: str | None = None
    rewards: dict[str, float | int] | None = None
    error: str | None = None


@dataclass
class _Rollout:
    execution: asyncio.Task[JobResult]
    output: RolloutOutput | None = None


class SwebenchMultimodalHarness(Harness):
    """Runs each task as a Harbor job with OpenCode on a vision model and scores it with Harbor's verifier reward."""

    def __init__(self) -> None:
        self._rollouts: dict[str, _Rollout] = {}

    async def submit(self, request: SubmitRequest) -> SubmitResponse:
        try:
            task = HarborTask.model_validate(request.task.env_params or {})
        except ValidationError as exc:
            raise InvalidHarnessRequestError("Invalid Harbor task") from exc

        rollout_id = f"swebench_mm_{uuid.uuid4().hex}"
        execution = asyncio.create_task(_run_harbor(rollout_id, request, task))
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
        return ScoreResponse(
            score=reward,
            reasoning=f"Harbor verifier reward={reward}",
            artifacts={"rewards": output.rewards, "trial_uri": output.trial_uri},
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
    if not output.error and _reward(output) is None:
        output.error = "Harbor verifier did not produce a reward"
    return output


def _write_task(task: HarborTask, task_dir: Path) -> None:
    for name, text in task.files.items():
        (task_dir / name).parent.mkdir(parents=True, exist_ok=True)
        (task_dir / name).write_text(text)
    for name, data in task.binary_files.items():
        (task_dir / name).parent.mkdir(parents=True, exist_ok=True)
        (task_dir / name).write_bytes(base64.b64decode(data))


async def _run_harbor(
    rollout_id: str, request: SubmitRequest, task: HarborTask
) -> JobResult:
    jobs_dir = Path(tempfile.gettempdir()) / "swebench-multimodal"
    task_dir = jobs_dir / "tasks" / rollout_id / task.name
    _write_task(task, task_dir)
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
                "models": {
                    "model": {
                        "name": "Model selected by AC2",
                        # Lets OpenCode's read tool send the screenshots to the model.
                        "modalities": {"input": ["text", "image"], "output": ["text"]},
                    }
                },
            }
        },
    }
    job = await Job.create(
        JobConfig(
            job_name=rollout_id,
            jobs_dir=jobs_dir,
            n_concurrent_trials=1,
            quiet=True,
            agents=[
                AgentConfig(
                    name="opencode",
                    model_name="ac2/model",
                    kwargs={"version": "1.18.10", "opencode_config": opencode_config},
                    env={
                        "AC2_ROLLOUT_API_KEY": request.ac_api_key,
                        # Gives OpenCode its own nvm; the image's nvm pins the repo's Node.
                        "NVM_DIR": "/root/.nvm",
                        "NODE_VERSION": "",
                        # OpenCode runs on its Node 22; its shells go back to the repo's Node.
                        "BASH_ENV": "/etc/repo-node.sh",
                    },
                    # The task turns the network off while OpenCode runs.
                    extra_allowed_hosts=[urlsplit(request.ac_api_url).hostname],
                )
            ],
            environment=EnvironmentConfig(type=EnvironmentType.MODAL),
            tasks=[TaskConfig(path=task_dir)],
        )
    )
    try:
        return await job.run()
    finally:
        shutil.rmtree(task_dir.parent, ignore_errors=True)
