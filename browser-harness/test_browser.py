"""Use real browser actions and scripted model replies. No external services."""

import asyncio
import json
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from unittest.mock import patch

from ac2.harness import (
    GradingStatus,
    RolloutStatus,
    SubmitGradingRequest,
    SubmitRequest,
    UnknownRolloutError,
)

from browser_harness.example import ticket_task
from browser_harness.harness import BrowserHarness


def reply(action=None, **kwargs):
    message = {"role": "assistant", "content": "Booked!"}
    if action:
        message["content"] = None
        message["tool_calls"] = [
            {
                "index": 0,
                "id": action,
                "type": "function",
                "function": {
                    "name": "browser",
                    "arguments": json.dumps({"action": action, **kwargs}),
                },
            }
        ]
    return {
        "id": "demo",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "policy",
        "choices": [
            {
                "index": 0,
                "delta": message,
                "finish_reason": "tool_calls" if action else "stop",
            }
        ],
    }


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
        actions = [
            reply("read"),
            reply("fill", label="Guest name", value="Lee"),
            reply("click", label="Evening · 8 pm"),
            reply(),
        ]

        class Relay(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path, self.headers["Authorization"], body))
                data = f"data: {json.dumps(next(script))}\n\ndata: [DONE]\n\n".encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        server = self.enterContext(HTTPServer(("127.0.0.1", 0), Relay))
        thread = Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        request = SubmitRequest(
            task=task,
            ac_api_url=f"http://127.0.0.1:{server.server_port}/v1",
            ac_api_key="unused",
        )
        for replies, expected in [(actions, 1), ([reply()], 0)]:
            requests = []
            script = iter(replies)
            rid = (await harness.submit(request)).rollout_id
            async with asyncio.timeout(45):
                while not (status := await harness.get_status(rid)).status.terminal:
                    await asyncio.sleep(0.05)
            self.assertEqual(
                status.status, RolloutStatus.completed, status.error_message
            )
            self.assertEqual(await harness.collect_outputs(rid), {"answer": "Booked!"})
            if expected:
                path, auth, body = requests[-1]
                self.assertEqual(path, "/v1/chat/completions")
                self.assertEqual(auth, "Bearer unused")
                self.assertEqual(body["model"], "policy")
                self.assertTrue(body["stream"])
                self.assertEqual(body["tools"][0]["function"]["name"], "browser")
                messages = body["messages"]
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
                    self.assertEqual((await harness.collect_score(rid)).score, score)
            await harness.stop(rid)
            with self.assertRaises(UnknownRolloutError):
                await harness.get_status(rid)
