"""The job boards that share their listings as Airtable tables.

    GET https://api.airtable.com/v0/{base}/{table}?pageSize=100&offset=...

80,000 Hours and Probably Good have no API, but each offers a public Airtable
view of its active listings. A view cannot be read through the API, so each is
synced into a base in your own account and read from there with a personal
access token (`AIRTABLE_TOKEN`) that only has the `data.records:read` scope.
The base and table ids of each copy sit under `discover.tables`.

Airtable returns `{"records": [...], "offset": "..."}`, at most 100 records a
page, and an `offset` while more pages remain. Each record is
`{"id", "createdTime", "fields"}` and a field left empty is missing from
`fields` altogether. A row missing its title or its organization is skipped,
since there is nothing to filter or nobody to queue. A table where every row
misses them has had its columns renamed and is reported as a failure.

The record id identifies a listing. It belongs to your synced copy, so a
table synced again from scratch shows every listing as new once.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

import httpx2

from ..tables import SourceKind
from .base import FetchResult, RawPosting, SourceError, default_client, get_json, parse_iso_datetime

if TYPE_CHECKING:
    from ..config import AirtableTable, AppConfig

API_URL = "https://api.airtable.com/v0/{base}/{table}"

PAGE_SIZE = 100
# Airtable allows five requests a second on one base. A pause between pages
# keeps a read of 20 pages well under that.
PAGE_PAUSE_SECONDS = 0.25
# Far more pages than either table has. An offset that never runs out stops here.
MAX_PAGES = 200


class AirtableSource:
    """Reads every row of one synced table. Each board subclasses it with its own columns."""

    source: str
    label: str
    title_field: str
    company_field: str

    def __init__(
        self,
        table: AirtableTable | None,
        token: str,
        client: httpx2.Client | None = None,
        pause: Callable[[float], None] = time.sleep,
    ) -> None:
        """Takes the table to read and the token, plus an HTTP client and a pause that tests replace."""
        self._table = table
        self._token = token
        self._client = client or default_client()
        self._pause = pause

    @classmethod
    def from_config(cls, config: AppConfig) -> AirtableSource:
        """The source for this board with its table from the config and the token from `.env`."""
        table = getattr(config.system.discover.tables, cls.source)
        return cls(table, config.secrets.optional("airtable_token"))

    def fetch(self) -> FetchResult:
        """Fetches every row of the table, page by page. Never raises."""
        if not self._token:
            return FetchResult.failed(
                "AIRTABLE_TOKEN is not set. Add it to .env (copy .env.example)."
            )
        if self._table is None:
            return FetchResult.failed(f"discover.tables.{self.source} is not set.")
        try:
            records = self._read_all()
            usable = [record for record in records if self._usable(record)]
            if records and not usable:
                return FetchResult.failed(
                    f"No {self.label} row has both {self.title_field!r} and "
                    f"{self.company_field!r}. The columns may have been renamed."
                )
            items = [self._to_posting(record) for record in usable]
        except SourceError as exc:
            return FetchResult.failed(str(exc))
        except (KeyError, TypeError, AttributeError) as exc:
            return FetchResult.failed(f"Unexpected {self.label} payload: {exc!r}")
        return FetchResult.ok(items)

    def _read_all(self) -> list[dict[str, Any]]:
        """Every record of the table, following `offset` until Airtable stops sending one."""
        url = API_URL.format(base=self._table.base, table=self._table.table)
        headers = {"Authorization": f"Bearer {self._token}"}
        records: list[dict[str, Any]] = []
        offset: str | None = None
        for page in range(MAX_PAGES):
            if page:
                self._pause(PAGE_PAUSE_SECONDS)
            params: dict[str, Any] = {"pageSize": PAGE_SIZE}
            if offset:
                params["offset"] = offset
            payload = get_json(self._client, url, params=params, headers=headers)
            records.extend(payload["records"])
            offset = payload.get("offset")
            if not offset:
                return records
        raise SourceError(f"{self.label} still had more pages after {MAX_PAGES}.")

    def _usable(self, record: dict[str, Any]) -> bool:
        """True when a row names both a title and an organization."""
        fields = record["fields"]
        return bool(_text(fields.get(self.title_field)) and _text(fields.get(self.company_field)))

    @staticmethod
    def _to_posting(record: dict[str, Any]) -> RawPosting:
        """Converts one row into the shape every adapter returns. Each board defines its own."""
        raise NotImplementedError


class EightyThousandHoursSource(AirtableSource):
    """The 80,000 Hours job board. Its column names start with `!` on the board's side."""

    source = SourceKind.EIGHTY_K
    label = "80,000 Hours"
    title_field = "!Title"
    company_field = "!Org"

    @staticmethod
    def _to_posting(record: dict[str, Any]) -> RawPosting:
        """Converts one row. The apply link often points straight at the company's board."""
        fields = record["fields"]
        vacancy = _link(fields.get("Vacancy Button"))
        vacancies_page = _link(fields.get("Org's vacancies page"))
        return RawPosting(
            source=SourceKind.EIGHTY_K,
            source_job_id=record["id"],
            title=_text(fields["!Title"]),
            url=vacancy,
            location_raw=_unquote(fields.get("!Location")),
            description=_text(fields.get("!Description")),
            raw=record,
            posted_at=parse_iso_datetime(fields.get("Date published")),
            company_name=_text(fields["!Org"]),
            careers_url=_board_link(vacancy) or _board_link(vacancies_page) or vacancies_page,
        )


class ProbablyGoodSource(AirtableSource):
    """The Probably Good job board. Its apply links are short links through its own domain."""

    source = SourceKind.PROBABLY_GOOD
    label = "Probably Good"
    title_field = "Job Title"
    company_field = "Organization"

    @staticmethod
    def _to_posting(record: dict[str, Any]) -> RawPosting:
        """Converts one row. A short link that ends in `undefined` leads nowhere and is dropped."""
        fields = record["fields"]
        url = _link(fields.get("Job URL"))
        if url and url.rstrip("/").endswith("/undefined"):
            url = None
        return RawPosting(
            source=SourceKind.PROBABLY_GOOD,
            source_job_id=record["id"],
            title=_text(fields["Job Title"]),
            url=url,
            location_raw=_unquote(fields.get("Location(s)")),
            description=_text(fields.get("Job Description")),
            raw=record,
            posted_at=parse_iso_datetime(fields.get("Date Added")),
            company_name=_text(fields["Organization"]),
        )


def _text(value: Any) -> str:
    """A field as stripped text or an empty string when it is missing or not text."""
    return value.strip() if isinstance(value, str) else ""


def _link(value: Any) -> str | None:
    """A field as a web link or None when it is not one."""
    text = _text(value)
    return text if text.startswith(("http://", "https://")) else None


def _unquote(value: Any) -> str | None:
    """A location without the double quotes both boards wrap it in or None when empty."""
    return _text(value).strip('"').strip() or None


def _board_link(url: str | None) -> str | None:
    """The link when it names a Greenhouse, Lever or Ashby board unambiguously, else None.

    `token_from_url` stops at the first character a token cannot hold, so a board
    named `Gray%20Swan%20AI` or `far.ai` would come out as `gray` or `far` and the
    probe would try somebody else's board. Only a link whose whole path segment is
    the token is passed on.
    """
    # Imported here because `probe` imports this package for its HTTP helpers.
    from ..probe import token_from_url

    hint = token_from_url(url)
    if hint is None or url is None:
        return None
    segments = [segment.lower() for segment in urlparse(url).path.split("/") if segment]
    return url if hint[1] in segments else None
