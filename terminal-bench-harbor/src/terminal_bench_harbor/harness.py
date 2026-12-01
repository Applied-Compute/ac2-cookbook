from __future__ import annotations

import asyncio
import math
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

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

AGENTS = ("opencode", "terminus-2", "mini-swe-agent")


class HarborDataset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    ref: str
    task_name: str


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


class TerminalBenchHarness(Harness):
    """Runs each task as a Harbor job with one agent and scores it with Harbor's verifier reward."""

    # Pass the job's max_response_len so Terminus 2 summarizes within it; without it,
    # Terminus 2 assumes a model with a 128k context.
    def __init__(
        self, agent: str = "opencode", max_response_len: int | None = None
    ) -> None:
        if agent not in AGENTS:
            raise ValueError(f"agent must be one of {AGENTS}, got {agent!r}")
        self._agent = agent
        self._max_response_len = max_response_len
        self._rollouts: dict[str, _Rollout] = {}

    async def submit(self, request: SubmitRequest) -> SubmitResponse:
        try:
            dataset = HarborDataset.model_validate(request.task.env_params or {})
        except ValidationError as exc:
            raise InvalidHarnessRequestError(
                "Invalid Harbor dataset configuration"
            ) from exc

        rollout_id = f"tbench_{uuid.uuid4().hex}"
        execution = asyncio.create_task(
            _run_harbor(
                rollout_id, request, dataset, self._agent, self._max_response_len
            )
        )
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


def _terminus_sizes(max_response_len: int | None) -> tuple[int, int, int]:
    """The context Terminus 2 assumes, its reply cap, and the free tokens at which it summarizes."""
    if max_response_len is None:
        # The summary and answer calls need at least 2 * 16,384 + 4,000 free.
        return 128_000, 16_384, 36_864
    # A reply with thinking needs room. AC2 also counts the model's thinking from earlier
    # turns, which Terminus 2 cannot see and which can be several times its visible history,
    # so Terminus 2 summarizes once its visible history reaches 1/8 of max_response_len.
    reply = max_response_len // 4
    summarize_at_free = 2 * reply + 4_096
    return max_response_len // 8 + summarize_at_free, reply, summarize_at_free


async def _run_harbor(
    rollout_id: str,
    request: SubmitRequest,
    dataset: HarborDataset,
    agent: str,
    max_response_len: int | None,
) -> JobResult:
    if agent == "opencode":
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
        agent_config = AgentConfig(
            name="opencode",
            model_name="ac2/model",
            kwargs={"version": "1.18.10", "opencode_config": opencode_config},
            env={"AC2_ROLLOUT_API_KEY": request.ac_api_key},
        )
    elif agent == "terminus-2":
        input_tokens, output_tokens, summarize_at_free = _terminus_sizes(
            max_response_len
        )
        # Terminus 2 calls the model from this process, so the rollout's key goes to LiteLLM.
        agent_config = AgentConfig(
            name="terminus-2",
            model_name="openai/model",
            kwargs={
                "api_base": request.ac_api_url,
                "llm_kwargs": {
                    "api_key": request.ac_api_key,
                    "max_tokens": output_tokens,
                },
                "proactive_summarization_threshold": summarize_at_free,
                "model_info": {
                    "max_input_tokens": input_tokens,
                    "max_output_tokens": output_tokens,
                },
            },
        )
    else:
        agent_config = AgentConfig(
            name="mini-swe-agent",
            model_name="openai/model",
            kwargs={"version": "2.4.6"},
            env={
                "OPENAI_API_KEY": request.ac_api_key,
                "OPENAI_BASE_URL": request.ac_api_url,
            },
        )
    job = await Job.create(
        JobConfig(
            job_name=rollout_id,
            jobs_dir=Path(tempfile.gettempdir()) / "terminal-bench-harbor",
            n_concurrent_trials=1,
            quiet=True,
            agents=[agent_config],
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
