"""The review queue and the three decisions that move a company through it.

`job-hunters promote --review` lists the companies `discover` has queued.
`--approve` appends one to `config/companies_watchlist.yaml`, `--reject`
silences one and `--unreject` puts a rejection back if it was a misclick.
The dashboard offers the same three behind signed links. Nothing is ever
appended without a person asking for it.

The `companies_watchlist.yaml` file is the source of truth and this module
adds companies to it. The next `ingest` syncs the `companies` table from the
file, which is what makes an approved company's jobs appear.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import yaml
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from . import paths
from .config import CompanyEntry, ConfigError, load_watchlist
from .discover import Watched, reconcile
from .sources import board_page
from .tables import CandidateCompany, CandidateStatus, utcnow
from .normalize import normalize_company, web_link


class PromoteError(Exception):
    """A decision that could not be carried out, with the reason in plain words."""


@dataclass(frozen=True)
class Approval:
    """What approving one candidate did."""

    candidate: CandidateCompany
    slug: str
    line: str
    path: Path


# ---------------------------------------------------------------------------
# The queue
# ---------------------------------------------------------------------------


def review_queue(
    session: Session, watchlist: list[CompanyEntry] | None = None, now: datetime | None = None
) -> list[CandidateCompany]:
    """Every pending candidate. The ones with a board first and the most seen before the rest.

    Reconciles against the watchlist file first, so a company added by hand or on another
    machine drops out of the queue instead of being approved twice.
    """
    entries = watchlist if watchlist is not None else load_watchlist()
    reconcile(session, Watched.build(entries), now or utcnow())
    pending = session.scalars(
        select(CandidateCompany).where(CandidateCompany.status == CandidateStatus.PENDING)
    ).all()
    return sorted(
        pending,
        key=lambda c: (c.ats_type is None, -c.sightings, -(c.board_jobs or 0), c.name.lower()),
    )


@dataclass(frozen=True)
class Queued:
    """One company in the review queue as a page shows it."""

    id: int
    name: str
    slug: str
    ats: str | None
    token: str | None
    board_url: str | None
    board_jobs: int | None
    careers_url: str | None
    # The careers page the sighting gave or the company's board on its ATS.
    page_url: str | None
    roles: tuple[str, ...]
    sightings: int
    sources: tuple[str, ...]
    seen: tuple[tuple[str, str], ...]
    decided_at: datetime | None = None

    @property
    def has_board(self) -> bool:
        """Whether there is anything to watch: no board, no approval."""
        return bool(self.ats and self.token)


def queued(candidate: CandidateCompany) -> Queued:
    """One queue row flattened for display."""
    evidence = candidate.evidence or []
    return Queued(
        id=candidate.id,
        name=candidate.name,
        slug=slug_for(candidate.name),
        ats=candidate.ats_type,
        token=candidate.ats_token,
        board_url=candidate.board_url,
        board_jobs=candidate.board_jobs,
        careers_url=candidate.careers_url,
        page_url=web_link(candidate.careers_url) or board_page(candidate.ats_type, candidate.ats_token),
        roles=tuple(candidate.roles or []),
        sightings=candidate.sightings or 0,
        sources=tuple(sorted({str(item.get("source", "")) for item in evidence} - {""})),
        seen=tuple(
            (str(item.get("title", "")), str(item.get("url", "")))
            for item in evidence[-2:]
            if item.get("title")
        ),
        decided_at=candidate.decided_at,
    )


def rejected(session: Session, limit: int = 25) -> tuple[list[CandidateCompany], int]:
    """The most recently rejected companies and how many there are in total."""
    where = CandidateCompany.status == CandidateStatus.REJECTED
    total = session.scalar(select(func.count()).select_from(CandidateCompany).where(where)) or 0
    rows = session.scalars(
        select(CandidateCompany)
        .where(where)
        .order_by(CandidateCompany.decided_at.desc(), CandidateCompany.id.desc())
        .limit(limit)
    ).all()
    return list(rows), total


def find_candidate(session: Session, ref: str) -> CandidateCompany:
    """A candidate by id or by name, or a PromoteError naming what was not found."""
    candidate = None
    if ref.strip().isdigit():
        candidate = session.get(CandidateCompany, int(ref))
    if candidate is None:
        candidate = session.scalar(
            select(CandidateCompany).where(CandidateCompany.name_key == normalize_company(ref))
        )
    if candidate is None:
        raise PromoteError(f"No candidate {ref!r}. `job-hunters promote --review` lists them by id.")
    return candidate


# ---------------------------------------------------------------------------
# Approve
# ---------------------------------------------------------------------------


def slug_for(name: str) -> str:
    """A watchlist slug derived from a company name: lowercase, hyphens and nothing else."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    if not slug:
        raise PromoteError(f"Cannot derive a slug from {name!r}. Pass one with --slug.")
    return slug


def watchlist_line(
    slug: str, name: str, ats: str, token: str, columns: tuple[int, int, int] | None = None
) -> str:
    """One watchlist entry in the flow style the file uses, padded to `columns` when given."""
    line = f"- {{ slug: {slug},"
    rest = (f"name: {_scalar(name)},", f"ats: {ats},", f"token: {token} }}")
    # A field starts at its column when the line so far leaves room for it and one
    # space later when it does not, so a long slug sticks out and the rest still lines up.
    for field, column in zip(rest, columns or (0, 0, 0), strict=True):
        line = f"{line.ljust(column)} {field}"
    return line


# One entry in the flow style above. A name with a comma or a quote is always quoted.
_ENTRY_LINE = re.compile(
    r'^- \{ slug: [^\s,]+,\s+name: (?P<name>"(?:[^"\\]|\\.)*"|[^,"]+?),'
    r"\s+ats: (?P<ats>[^\s,]+),\s+token: (?P<token>[^\s,}]+) \}$"
)


def watchlist_columns(path: Path) -> tuple[int, int, int] | None:
    """Where most entries of the file start their name, ats and token or None when they share no columns."""
    try:
        entries = [line for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("- ")]
    except OSError:
        return None
    # A column is the position of the space before its key, as `watchlist_line` counts it.
    shared = Counter(
        tuple(match.start(key) - len(f" {key}: ") for key in ("name", "ats", "token"))
        for match in map(_ENTRY_LINE.match, entries)
        if match
    )
    if not shared:
        return None
    columns, count = shared.most_common(1)[0]
    # Columns that half the entries or fewer use are their own spacing and not a layout.
    return columns if 2 * count > len(entries) else None


# Bare words YAML would read as something other than a string.
_YAML_KEYWORDS = frozenset({"true", "false", "null", "yes", "no", "on", "off", "y", "n"})


def _scalar(value: str) -> str:
    """A YAML flow scalar. Bare when it can be and double-quoted when YAML would read it as anything else."""
    if (
        re.fullmatch(r"[A-Za-z][A-Za-z0-9 .&'()/+-]*", value)
        and not value.endswith(" ")
        and value.lower() not in _YAML_KEYWORDS
    ):
        return value
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def approve(
    session: Session,
    ref: str,
    *,
    slug: str | None = None,
    name: str | None = None,
    watchlist_path: Path | None = None,
    now: datetime | None = None,
) -> Approval:
    """Appends one candidate to the watchlist and marks it approved.

    Everything is checked before anything is written: the candidate has a board,
    the slug is free and the line the file would gain parses as a valid entry.
    The file is written first and the row updated after, so a file that cannot
    be written leaves the candidate pending and the queue still showing it.
    """
    now = now or utcnow()
    path = watchlist_path or paths.WATCHLIST_PATH
    candidate = find_candidate(session, ref)
    if candidate.status == CandidateStatus.APPROVED:
        raise PromoteError(
            f"{candidate.name} is already in the watchlist as {candidate.slug or 'an entry'}."
        )
    if not candidate.ats_type or not candidate.ats_token:
        raise PromoteError(
            f"No Greenhouse, Lever or Ashby board was found for {candidate.name}, so there is "
            f"nothing to watch. If you know its board, add the line by hand "
            f"(`job-hunters probe {candidate.name!r}` probes the slug patterns)."
        )
    display = (name or candidate.name).strip()
    chosen = slug or slug_for(display)
    # Padded to the columns the file already uses, so the new line lines up with the rest.
    line = watchlist_line(
        chosen, display, candidate.ats_type, candidate.ats_token, watchlist_columns(path)
    )

    # Validate the entry alone first and then against the file it is about to join.
    try:
        CompanyEntry.model_validate(yaml.safe_load(line)[0])
    except (ValueError, TypeError, yaml.YAMLError) as exc:
        raise PromoteError(f"The entry {line!r} is not a valid watchlist line: {exc}") from exc
    entries = load_watchlist(path)
    if any(entry.slug == chosen for entry in entries):
        raise PromoteError(
            f"The slug {chosen!r} is already in {path.name}. Pass another with --slug."
        )
    if any(
        entry.ats.value == candidate.ats_type
        and str(entry.ats_config.get("token", "")).lower() == candidate.ats_token
        for entry in entries
    ):
        raise PromoteError(
            f"{path.name} already watches the {candidate.ats_type} board "
            f"{candidate.ats_token!r}. Nothing was added."
        )

    append_line(path, line)
    try:
        load_watchlist(path)
    except ConfigError as exc:  # pragma: no cover - the line was validated above
        raise PromoteError(f"{path.name} no longer loads after the append: {exc}") from exc

    candidate.status = CandidateStatus.APPROVED
    candidate.decided_at = now
    candidate.slug = chosen
    session.flush()
    return Approval(candidate=candidate, slug=chosen, line=line, path=path)


def append_line(path: Path, line: str) -> None:
    """Adds one line to the end of the file touching nothing above it."""
    try:
        existing = path.read_text(encoding="utf-8")
        with path.open("a", encoding="utf-8") as handle:
            if existing and not existing.endswith("\n"):
                handle.write("\n")
            handle.write(line + "\n")
    except OSError as exc:
        raise PromoteError(
            f"Cannot write to {path}: {exc.strerror or exc}. Inside the container "
            f"`config/` is mounted read-only, so approve on the host or add this "
            f"line to {path.name} by hand:\n  {line}"
        ) from exc


# ---------------------------------------------------------------------------
# Reject
# ---------------------------------------------------------------------------


def reject(session: Session, ref: str, now: datetime | None = None) -> CandidateCompany:
    """Marks one candidate rejected so the queue stops showing it. Its sightings keep counting."""
    candidate = find_candidate(session, ref)
    if candidate.status == CandidateStatus.APPROVED:
        raise PromoteError(
            f"{candidate.name} is in the watchlist. Remove its line from "
            f"`companies_watchlist.yaml` to stop watching it."
        )
    candidate.status = CandidateStatus.REJECTED
    candidate.decided_at = now or utcnow()
    session.flush()
    return candidate


def unreject(session: Session, ref: str) -> CandidateCompany:
    """Puts a rejected candidate back in the queue for a rejection that was a misclick."""
    candidate = find_candidate(session, ref)
    if candidate.status == CandidateStatus.APPROVED:
        raise PromoteError(
            f"{candidate.name} is in the watchlist. Remove its line from "
            f"`companies_watchlist.yaml` to stop watching it."
        )
    if candidate.status != CandidateStatus.REJECTED:
        raise PromoteError(f"{candidate.name} is already in the queue.")
    candidate.status = CandidateStatus.PENDING
    candidate.decided_at = None
    session.flush()
    return candidate
