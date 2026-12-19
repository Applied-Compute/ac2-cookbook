"""One isolated browser per rollout. Only the model client calls the AC2 relay."""

import json
import os

from ac2.harness import SubmitRequest
from ac2.runtime import Message
from openai import AsyncOpenAI
from playwright.async_api import Page, async_playwright
from playwright.async_api import TimeoutError as BrowserTimeout

from .site import ORIGIN, TicketDesk

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "browser",
            "description": "Read the page, fill a labeled textbox or click a button by its full visible name.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["read", "fill", "click"]},
                    "label": {
                        "type": "string",
                        "description": "Accessible name of the control",
                    },
                    "value": {"type": "string", "description": "Text to fill"},
                },
                "required": ["action"],
                "additionalProperties": False,
            },
        },
    }
]


async def act(page: Page, arguments: str) -> str:
    try:
        args = json.loads(arguments)
    except json.JSONDecodeError:
        return "Invalid JSON. Retry with a browser action."
    if not isinstance(args, dict):
        return "Expected an object."
    action, label, value = (args.get(key, "") for key in ("action", "label", "value"))
    if not all(isinstance(x, str) for x in (action, label, value)):
        return "Use string arguments."
    try:
        if action == "fill":
            await page.get_by_role("textbox", name=label, exact=True).fill(value)
        elif action == "click":
            await page.get_by_role("button", name=label, exact=True).click()
        elif action != "read":
            return "Choose read, fill or click."
    except BrowserTimeout:
        return "Control unavailable. Read the page and check its label."
    return await page.locator("body").aria_snapshot()


async def run_rollout(request: SubmitRequest) -> tuple[str, TicketDesk]:
    desk = TicketDesk()
    messages = [
        {
            "role": "system",
            "content": "Use the browser to perform the request. Read first. Report the result.",
        }
    ]
    for item in request.task.input:
        message = Message.model_validate(item)
        messages.append({"role": message.role, "content": message.content})

    async with (
        async_playwright() as pw,
        AsyncOpenAI(
            base_url=request.ac_api_url,
            api_key=request.ac_api_key,
            timeout=45,
            max_retries=0,
        ) as client,
    ):
        browser = await pw.chromium.launch(channel=os.getenv("BROWSER_CHANNEL"))
        try:
            context = await browser.new_context(
                service_workers="block", java_script_enabled=False
            )
            await context.route("**/*", desk.serve)
            page = await context.new_page()
            page.set_default_timeout(3000)
            await page.goto(ORIGIN + "/")
            for _ in range(8):
                response = await client.chat.completions.create(
                    model="policy", tools=TOOLS, messages=messages
                )
                reply = response.choices[0].message
                if not reply.tool_calls:
                    return reply.content or "", desk
                messages.append(
                    reply.model_dump(
                        include={"role", "content", "tool_calls"}, exclude_none=True
                    )
                )
                for call in reply.tool_calls:
                    result = await act(page, call.function.arguments)
                    messages.append(
                        {"role": "tool", "tool_call_id": call.id, "content": result}
                    )
            return "Turn limit reached.", desk
        finally:
            await browser.close()
