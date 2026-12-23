"""A tiny in-memory site. Playwright intercepts requests before they reach the network."""

import html
from dataclasses import dataclass, field
from urllib.parse import parse_qs

from playwright.async_api import Route

ORIGIN = "https://tickets.test"
SHOWS = {"Matinee": "2 pm", "Evening": "8 pm"}


@dataclass
class TicketDesk:
    bookings: list[tuple[str, str]] = field(default_factory=list)

    async def serve(self, route: Route) -> None:
        request = route.request
        if request.url == ORIGIN + "/" and request.method == "GET":
            choices = "".join(
                f'<button name="show" value="{show}">{show} · {time}</button>'
                for show, time in SHOWS.items()
            )
            body = f"""
                <h1>Riverside Theater</h1>
                <form action="/book" method="post">
                  <label>Guest name <input name="guest" required maxlength="80"></label>
                  {choices}
                </form>
            """
        elif request.url == ORIGIN + "/book" and request.method == "POST":
            form = parse_qs(request.post_data or "")
            guest = form.get("guest", [""])[0].strip()
            show = form.get("show", [""])[0]
            if not guest or show not in SHOWS:
                await route.fulfill(status=400, body="Invalid reservation")
                return
            self.bookings.append((guest, show))
            body = f"<h1>Confirmed</h1>{html.escape(guest)} · {show} · {SHOWS[show]}"
        else:
            await route.abort()
            return
        await route.fulfill(content_type="text/html; charset=utf-8", body=body)
