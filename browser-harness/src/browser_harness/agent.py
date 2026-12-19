"""One isolated browser per rollout. Only the model client calls the AC2 relay."""

import asyncio
import json
import os

from ac2.harness import SubmitRequest
from ac2.runtime import (
    CompletionClient,
    FunctionCall,
    FunctionCallOutput,
    Item,
    Message,
    ModelConfiguration,
    Tool,
)
from playwright.async_api import Page, async_playwright
from playwright.async_api import TimeoutError as BrowserTimeout
from pydantic import SecretStr

from .site import ORIGIN, TicketDesk

TOOLS = [
    Tool(
        name="browser",
        description="Read the page, fill a labeled textbox or click a button by its full visible name.",
        parameters={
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
    )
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
    items: list[Item] = [
        Message(
            role="system",
            content="Use the browser to perform the request. Read first. Report the result.",
        ),
        *(Message.model_validate(item) for item in request.task.input),
    ]
    client = CompletionClient(
        ModelConfiguration(
            model="policy",
            api_type="completions",
            base_url=request.ac_api_url,
            api_key=SecretStr(request.ac_api_key),
        )
    )
    async with async_playwright() as pw:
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
                async with asyncio.timeout(45):
                    response = await client.complete(items, tools=TOOLS)
                items.extend(response.items)
                calls = [
                    item for item in response.items if isinstance(item, FunctionCall)
                ]
                if not calls:
                    answer = "".join(
                        item.content
                        for item in response.items
                        if isinstance(item, Message)
                        and item.role == "assistant"
                        and isinstance(item.content, str)
                    )
                    return answer, desk
                for call in calls:
                    result = (
                        await act(page, call.arguments)
                        if call.name == "browser"
                        else "Unknown tool"
                    )
                    items.append(
                        FunctionCallOutput(call_id=call.call_id, output=result)
                    )
            return "Turn limit reached.", desk
        finally:
            await browser.close()
