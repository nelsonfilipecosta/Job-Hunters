"""The Jinja environment every template in this project is rendered through.

One environment rather than one per caller, because the settings below are safety
settings and a second copy is a second chance to get them wrong. `templates/`
holds both halves of the digest email and the pages the web application serves.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape
from markupsafe import Markup, escape

from .normalize import web_link

TEMPLATE_DIR = Path(__file__).parent / "templates"


@lru_cache(maxsize=1)
def environment() -> Environment:
    """The Jinja environment built once and reused."""
    env = Environment(
        loader=FileSystemLoader(TEMPLATE_DIR),
        # Only `.html` is escaped. The plain-text half of the digest must not
        # be escaped or an ampersand in a job title would reach the reader as `&amp;`.
        autoescape=select_autoescape(enabled_extensions=("html",), default_for_string=False),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    # Every stored time is UTC. A template that prints a time passes it through this
    # filter first, so the reader sees the configured timezone and nothing else does.
    env.filters["local"] = to_local
    # Every link whose address came from a job board, a discover source or the
    # model goes through this filter, so none of them can become a `javascript:` link.
    env.filters["link_to"] = link_to
    return env


def link_to(url: str | None, text: object, **attributes: str) -> Markup:
    """An escaped link to a web address or the escaped text alone when the address is not one."""
    href = web_link(url)
    if href is None:
        return escape(text)
    extra = "".join(f' {name}="{escape(value)}"' for name, value in attributes.items())
    return Markup(f'<a href="{escape(href)}"{extra}>{escape(text)}</a>')


def to_local(moment: datetime, timezone: str) -> datetime:
    """The same instant expressed in the configured timezone (for display only)."""
    return moment.astimezone(ZoneInfo(timezone))


def from_local_date(day: str, timezone: str) -> datetime:
    """A date a reader typed is read as noon where they are and stored in UTC."""
    chosen = date.fromisoformat(day)
    local = datetime(chosen.year, chosen.month, chosen.day, 12, tzinfo=ZoneInfo(timezone))
    return local.astimezone(UTC)


def render(template: str, **context) -> str:
    """Renders one template by name with whatever it was given to show."""
    return environment().get_template(template).render(**context)
