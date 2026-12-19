"""Use real browser actions and scripted model replies. No external services."""

import asyncio
import json
import unittest
from unittest.mock import patch

from ac2.harness import (
    GradingStatus,
    RolloutStatus,
    SubmitGradingRequest,
    SubmitRequest,
    UnknownRolloutError,
)
from openai.types.chat import ChatCompletion

from browser_harness.example import ticket_task
from browser_harness.harness import BrowserHarness


def reply(action=None, **kwargs):
    message = {"role": "assistant", "content": "Booked!"}
    if action:
        message["content"] = None
        message["tool_calls"] = [
            {
                "id": action,
                "type": "function",
                "function": {
                    "name": "browser",
                    "arguments": json.dumps({"action": action, **kwargs}),
                },
            }
        ]
    return ChatCompletion.model_validate(
        {
            "id": "demo",
            "object": "chat.completion",
            "created": 0,
            "model": "policy",
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": "tool_calls" if action else "stop",
                }
            ],
        }
    )


class BrowserTest(unittest.IsolatedAsyncioTestCase):
    async def test_failure_does_not_expose_request_details(self):
        harness = BrowserHarness()
        request = SubmitRequest(
            task={"input": []}, ac_api_url="https://relay.invalid", ac_api_key="unused"
        )
        with patch(
            "browser_harness.harness.run_rollout",
            side_effect=RuntimeError("private detail"),
        ):
            rid = (await harness.submit(request)).rollout_id
            await asyncio.sleep(0)
            status = await harness.get_status(rid)
            self.assertEqual(status.status, RolloutStatus.failed)
            self.assertEqual(status.error_message, "Rollout failed (RuntimeError)")
            self.assertIsNone(await harness.collect_outputs(rid))
            await harness.stop(rid)

    async def test_booking(self):
        harness = BrowserHarness()
        example = ticket_task()
        task = example.model_dump(mode="json", include={"input"})
        request = SubmitRequest(
            task=task, ac_api_url="https://relay.invalid", ac_api_key="unused"
        )
        actions = [
            reply("read"),
            reply("fill", label="Guest name", value="Lee"),
            reply("click", label="Evening · 8 pm"),
            reply(),
        ]

        with patch("browser_harness.agent.AsyncOpenAI") as client:
            create = client.return_value.__aenter__.return_value.chat.completions.create
            for replies, expected in [(actions, 1), ([reply()], 0)]:
                create.side_effect = replies
                rid = (await harness.submit(request)).rollout_id
                async with asyncio.timeout(45):
                    while not (status := await harness.get_status(rid)).status.terminal:
                        await asyncio.sleep(0.05)
                self.assertEqual(
                    status.status, RolloutStatus.completed, status.error_message
                )
                self.assertEqual(
                    await harness.collect_outputs(rid), {"answer": "Booked!"}
                )
                if expected:
                    messages = create.call_args.kwargs["messages"]
                    self.assertIn("Confirmed", messages[-1]["content"])
                    self.assertEqual(messages[-1]["tool_call_id"], "click")
                for params, score in [
                    (example.grader_params, expected),
                    ({"guest": "Lee", "show": "Matinee"}, 0),
                    ({}, None),
                ]:
                    await harness.submit_grading(
                        SubmitGradingRequest(
                            rollout_id=rid,
                            rollout_status=status.status,
                            task={**task, "grader_params": params},
                        )
                    )
                    grade = await harness.get_grading_status(rid)
                    if score is None:
                        self.assertEqual(grade.status, GradingStatus.failed)
                        with self.assertRaises(UnknownRolloutError):
                            await harness.collect_score(rid)
                    else:
                        self.assertEqual(grade.status, GradingStatus.completed)
                        self.assertEqual(
                            (await harness.collect_score(rid)).score, score
                        )
                await harness.stop(rid)
                with self.assertRaises(UnknownRolloutError):
                    await harness.get_status(rid)
