from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass
from typing import Any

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
from ac2.runtime import Environment, FunctionCall
from openai import AsyncOpenAI

from tau2bench.dataloader import load_tau2_policy
from tau2bench.environments import AirlineEnvironment, RetailEnvironment
from tau2bench.graders import grade
from tau2bench.user import Tau2BenchUser

MAX_STEPS = 200

AGENT_INSTRUCTION = """
You are a customer service agent that helps the user according to the <policy> provided below.
In each turn you can either:
- Send a message to the user.
- Make a tool call.
You cannot do both at the same time.

Try to be helpful and always follow the policy. Always make sure you generate valid JSON only.
""".strip()

SYSTEM_PROMPT = """
<instructions>
{agent_instruction}
</instructions>
<policy>
{domain_policy}
</policy>
""".strip()

DOMAIN_ENVIRONMENT: dict[str, type[Environment]] = {
    "airline": AirlineEnvironment,
    "retail": RetailEnvironment,
}


@dataclass
class Rollout:
    env: Environment | None
    messages: list[dict[str, Any]]
    conversation: asyncio.Task[None]
    grading: asyncio.Task[ScoreResponse] | None = None


# AC2 can repeat status and score requests, so a finished rollout stays this long.
FINISHED_ROLLOUT_RETENTION_SECONDS = 60 * 60


class Tau2Harness(Harness):
    """Runs a tau2-bench conversation for each task and scores it with the tau2 reward."""

    def __init__(self) -> None:
        self._rollouts: dict[str, Rollout] = {}

    async def submit(self, request: SubmitRequest) -> SubmitResponse:
        env_params = request.task.env_params or {}
        env_class = DOMAIN_ENVIRONMENT.get(str(env_params.get("domain")))
        if env_class is None or "user_instructions" not in env_params:
            raise InvalidHarnessRequestError(
                "env_params needs a tau2-bench domain and user_instructions"
            )
        env = env_class()
        messages: list[dict[str, Any]] = []
        rollout_id = f"tau2_{uuid.uuid4().hex}"
        self._rollouts[rollout_id] = Rollout(
            env=env,
            messages=messages,
            conversation=asyncio.create_task(run_conversation(request, env, messages)),
        )
        return SubmitResponse(rollout_id=rollout_id)

    async def get_status(self, rollout_id: str) -> StatusResponse:
        conversation = self._rollout(rollout_id).conversation
        if not conversation.done():
            return StatusResponse(status=RolloutStatus.running)
        if conversation.exception() is not None:
            self._forget_later(rollout_id)
            return StatusResponse(
                status=RolloutStatus.failed, error_message=_error(conversation)
            )
        return StatusResponse(status=RolloutStatus.completed)

    async def collect_outputs(self, rollout_id: str) -> dict[str, Any] | None:
        rollout = self._rollout(rollout_id)
        if _error(rollout.conversation) is not None:
            rollout.env = None
            return None
        return {
            "num_messages": len(rollout.messages),
            "termination_reason": getattr(rollout.env, "termination_reason", None),
        }

    async def submit_grading(self, request: SubmitGradingRequest) -> None:
        rollout = self._rollout(request.rollout_id)
        if rollout.grading is None:
            rollout.grading = asyncio.create_task(run_grading(request, rollout))

    async def get_grading_status(self, rollout_id: str) -> GradingStatusResponse:
        grading = self._grading(rollout_id)
        if not grading.done():
            return GradingStatusResponse(status=GradingStatus.running)
        if grading.exception() is not None:
            self._forget_later(rollout_id)
            return GradingStatusResponse(
                status=GradingStatus.failed, error_message=_error(grading)
            )
        return GradingStatusResponse(status=GradingStatus.completed)

    async def collect_score(self, rollout_id: str) -> ScoreResponse:
        score = await self._grading(rollout_id)
        rollout = self._rollout(rollout_id)
        rollout.env = None
        rollout.messages = []
        self._forget_later(rollout_id)
        return score

    def _forget_later(self, rollout_id: str) -> None:
        asyncio.get_running_loop().call_later(
            FINISHED_ROLLOUT_RETENTION_SECONDS, self._forget, rollout_id
        )

    def _forget(self, rollout_id: str) -> None:
        self._rollouts.pop(rollout_id, None)

    def _rollout(self, rollout_id: str) -> Rollout:
        if rollout_id not in self._rollouts:
            raise UnknownRolloutError(f"Unknown rollout {rollout_id}")
        return self._rollouts[rollout_id]

    def _grading(self, rollout_id: str) -> asyncio.Task[ScoreResponse]:
        grading = self._rollout(rollout_id).grading
        if grading is None:
            raise UnknownRolloutError(f"Rollout {rollout_id} has no grading")
        return grading


async def run_conversation(
    request: SubmitRequest, env: Environment, messages: list[dict[str, Any]]
) -> None:
    env_params = request.task.env_params or {}
    await env.setup(env_params)
    tools = [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            },
        }
        for tool in env.tools
    ]
    system_prompt = SYSTEM_PROMPT.format(
        agent_instruction=AGENT_INSTRUCTION,
        domain_policy=load_tau2_policy(env.domain),
    )
    messages.append({"role": "system", "content": system_prompt})

    async with (
        AsyncOpenAI(timeout=180) as customer_model,
        AsyncOpenAI(
            api_key=request.ac_api_key, base_url=request.ac_api_url, timeout=180
        ) as model,
    ):
        user = Tau2BenchUser(env_params["user_instructions"], customer_model)
        while not env.terminated:
            if len(messages) > MAX_STEPS:
                env.terminated = True
                env.termination_reason = "max_steps"
                break

            last = messages[-1]
            if last["role"] != "tool":
                if last["role"] == "assistant" and not last["content"]:
                    env.terminated = True
                    env.termination_reason = "agent_error"
                    break
                customer_text = await user.respond(
                    last["content"] if last["role"] == "assistant" else None
                )
                if customer_text is None:
                    break
                messages.append({"role": "user", "content": customer_text})

            completion = await model.chat.completions.create(
                model="policy", messages=messages, tools=tools
            )
            reply = completion.choices[0].message
            calls = reply.tool_calls or []
            assistant: dict[str, Any] = {"role": "assistant", "content": reply.content}
            if calls:
                assistant["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.function.name,
                            "arguments": call.function.arguments,
                        },
                    }
                    for call in calls
                ]
            messages.append(assistant)
            for call in calls:
                result = await env.call_tool(
                    FunctionCall(
                        call_id=call.id,
                        name=call.function.name,
                        arguments=call.function.arguments,
                    )
                )
                messages.append(
                    {"role": "tool", "tool_call_id": call.id, "content": result.output}
                )


async def run_grading(request: SubmitGradingRequest, rollout: Rollout) -> ScoreResponse:
    if request.rollout_status is RolloutStatus.failed:
        raise RuntimeError("The rollout failed before it finished.")
    async with AsyncOpenAI(timeout=180) as judge_model:
        return await grade(
            request.task.grader_params or {}, rollout.messages, rollout.env, judge_model
        )


def _error(task: asyncio.Task[Any]) -> str | None:
    if not task.done() or task.exception() is None:
        return None
    exc = task.exception()
    return f"{type(exc).__name__}: {exc}"[:2000]
