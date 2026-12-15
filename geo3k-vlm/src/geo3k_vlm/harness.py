from __future__ import annotations

import asyncio
import uuid

from ac2.harness import (
    GradingStatus,
    GradingStatusResponse,
    Harness,
    RolloutStatus,
    ScoreResponse,
    StatusResponse,
    SubmitGradingRequest,
    SubmitRequest,
    SubmitResponse,
    UnknownRolloutError,
)
from ac2.runtime import Message
from math_verify import LatexExtractionConfig, parse, verify
from openai import AsyncOpenAI
from pydantic import BaseModel

SYSTEM_PROMPT = (
    "Solve the geometry problem using the image. Show your reasoning, "
    r"then put your final answer in \boxed{...}."
)


class RolloutOutput(BaseModel):
    answer: str
    finish_reason: str


# AC2 can repeat status and score requests, so a finished rollout stays this long.
FINISHED_ROLLOUT_RETENTION_SECONDS = 60 * 60


class Geo3kHarness(Harness):
    """Asks the model each geometry question with its diagram and checks the final answer with math-verify."""

    def __init__(self) -> None:
        self._rollouts: dict[str, asyncio.Task[RolloutOutput]] = {}
        self._scores: dict[str, ScoreResponse] = {}

    async def submit(self, request: SubmitRequest) -> SubmitResponse:
        rollout_id = f"rollout_{uuid.uuid4().hex}"
        self._rollouts[rollout_id] = asyncio.create_task(run_rollout(request))
        return SubmitResponse(rollout_id=rollout_id)

    async def get_status(self, rollout_id: str) -> StatusResponse:
        rollout = self._rollout(rollout_id)
        if not rollout.done():
            return StatusResponse(status=RolloutStatus.running)
        if (error := rollout.exception()) is not None:
            self._forget_later(rollout_id)
            return StatusResponse(
                status=RolloutStatus.failed,
                error_message=f"{type(error).__name__}: {error}"[:2000],
            )
        if rollout.result().finish_reason == "length":
            return StatusResponse(status=RolloutStatus.truncated)
        return StatusResponse(status=RolloutStatus.completed)

    async def collect_outputs(self, rollout_id: str) -> dict[str, str] | None:
        rollout = self._rollout(rollout_id)
        if rollout.exception() is not None:
            return None
        return rollout.result().model_dump()

    async def submit_grading(self, request: SubmitGradingRequest) -> None:
        rollout = self._rollout(request.rollout_id)
        if rollout.exception() is not None:
            return
        result = rollout.result()
        if result.finish_reason == "length":
            self._scores[request.rollout_id] = ScoreResponse(
                score=0.0, reasoning="Response reached the length cap."
            )
            return
        expected = str((request.task.grader_params or {})["answer"])
        score = answer_score(result.answer, expected)
        self._scores[request.rollout_id] = ScoreResponse(
            score=score,
            reasoning="Final answer matches."
            if score
            else "Final answer does not match.",
        )

    async def get_grading_status(self, rollout_id: str) -> GradingStatusResponse:
        rollout = self._rollout(rollout_id)
        if rollout.done() and (error := rollout.exception()) is not None:
            return GradingStatusResponse(
                status=GradingStatus.failed,
                error_message=f"{type(error).__name__}: {error}"[:2000],
            )
        if rollout_id not in self._scores:
            raise UnknownRolloutError(f"Rollout {rollout_id} is not graded")
        return GradingStatusResponse(status=GradingStatus.completed)

    async def collect_score(self, rollout_id: str) -> ScoreResponse:
        if rollout_id not in self._scores:
            raise UnknownRolloutError(f"Rollout {rollout_id} has no score")
        self._forget_later(rollout_id)
        return self._scores[rollout_id]

    def _forget_later(self, rollout_id: str) -> None:
        asyncio.get_running_loop().call_later(
            FINISHED_ROLLOUT_RETENTION_SECONDS, self._forget, rollout_id
        )

    def _forget(self, rollout_id: str) -> None:
        self._rollouts.pop(rollout_id, None)
        self._scores.pop(rollout_id, None)

    def _rollout(self, rollout_id: str) -> asyncio.Task[RolloutOutput]:
        if rollout_id not in self._rollouts:
            raise UnknownRolloutError(f"Unknown rollout {rollout_id}")
        return self._rollouts[rollout_id]


async def run_rollout(request: SubmitRequest) -> RolloutOutput:
    messages = [Message.model_validate(item) for item in request.task.input]
    async with AsyncOpenAI(
        api_key=request.ac_api_key, base_url=request.ac_api_url
    ) as model:
        completion = await model.chat.completions.create(
            model="policy",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                *({"role": m.role, "content": m.content} for m in messages),
            ],
        )
    choice = completion.choices[0]
    return RolloutOutput(
        answer=choice.message.content or "", finish_reason=choice.finish_reason
    )


def answer_score(response: str, expected: str) -> float:
    gold = parse(f"${expected}$", extraction_config=[LatexExtractionConfig()])
    predicted = parse(response, extraction_config=[LatexExtractionConfig()])
    return float(bool(gold and predicted and verify(gold, predicted)))
