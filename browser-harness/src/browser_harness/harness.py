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

from .agent import run_rollout
from .site import SHOWS, TicketDesk


class BrowserHarness(Harness):
    """Grade the private booking ledger independently of the public answer."""

    def __init__(self) -> None:
        self._rollouts: dict[str, asyncio.Task[tuple[str, TicketDesk]]] = {}
        self._scores: dict[str, ScoreResponse | None] = {}

    async def submit(self, request: SubmitRequest) -> SubmitResponse:
        rollout_id = request.rollout_id or f"rollout_{uuid.uuid4().hex}"
        self._rollouts[rollout_id] = asyncio.create_task(run_rollout(request))
        return SubmitResponse(rollout_id=rollout_id)

    async def stop(self, rollout_id: str) -> None:
        self._scores.pop(rollout_id, None)
        rollout = self._rollouts.pop(rollout_id, None)
        if rollout is None:
            return
        rollout.cancel()
        await asyncio.gather(rollout, return_exceptions=True)

    async def get_status(self, rollout_id: str) -> StatusResponse:
        rollout = self._rollout(rollout_id)
        if not rollout.done():
            return StatusResponse(status=RolloutStatus.running)
        if rollout.cancelled():
            return StatusResponse(status=RolloutStatus.cancelled)
        if rollout.exception() is not None:
            return StatusResponse(
                status=RolloutStatus.failed, error_message=_error_message(rollout)
            )
        return StatusResponse(status=RolloutStatus.completed)

    async def collect_outputs(self, rollout_id: str) -> dict[str, str] | None:
        rollout = self._rollout(rollout_id)
        if rollout.cancelled() or rollout.exception() is not None:
            return None
        return {"answer": rollout.result()[0]}

    async def submit_grading(self, request: SubmitGradingRequest) -> None:
        rollout = self._rollout(request.rollout_id)
        if rollout.cancelled() or rollout.exception() is not None:
            return
        criteria = request.task.grader_params or {}
        guest, show = criteria.get("guest"), criteria.get("show")
        if (
            not isinstance(guest, str)
            or not guest.strip()
            or not isinstance(show, str)
            or show not in SHOWS
        ):
            self._scores[request.rollout_id] = None
            return
        expected = (guest, show)
        _, desk = rollout.result()
        self._scores[request.rollout_id] = ScoreResponse(
            score=float(desk.bookings == [expected]),
            reasoning="Require exactly one reservation for the requested guest and show.",
        )

    async def get_grading_status(self, rollout_id: str) -> GradingStatusResponse:
        if rollout_id in self._scores:
            if self._scores[rollout_id] is None:
                return GradingStatusResponse(
                    status=GradingStatus.failed, error_message="Invalid guest or show"
                )
            return GradingStatusResponse(status=GradingStatus.completed)
        rollout = self._rollout(rollout_id)
        if rollout.cancelled():
            return GradingStatusResponse(status=GradingStatus.cancelled)
        if not rollout.done() or rollout.exception() is None:
            raise UnknownRolloutError(f"Rollout {rollout_id} is not graded")
        return GradingStatusResponse(
            status=GradingStatus.failed, error_message=_error_message(rollout)
        )

    async def collect_score(self, rollout_id: str) -> ScoreResponse:
        score = self._scores.get(rollout_id)
        if score is None:
            raise UnknownRolloutError(f"Rollout {rollout_id} has no score")
        return score

    def _rollout(self, rollout_id: str) -> asyncio.Task[tuple[str, TicketDesk]]:
        if rollout_id not in self._rollouts:
            raise UnknownRolloutError(f"Unknown rollout {rollout_id}")
        return self._rollouts[rollout_id]


def _error_message(rollout: asyncio.Task[tuple[str, TicketDesk]]) -> str:
    # Relay errors can contain request details. Keep them out of public status messages.
    return f"Rollout failed ({type(rollout.exception()).__name__})"
