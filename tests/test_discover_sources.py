"""Tests for the six `discover` sources against recorded responses.

No test here touches the network. Each source is given an `httpx2.Client`
whose transport answers from `tests/fixtures/discover/*.json` (real payloads
recorded from the live sites) or with the failure being tested.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import httpx2
import pytest

from job_hunters.tables import FetchStatus
from job_hunters.sources import (
    ADAPTERS,
    DISCOVER_SOURCES,
    ArbeitnowSource,
    EightyThousandHoursSource,
    HackerNewsSource,
    ProbablyGoodSource,
    RemoteOkSource,
    RemotiveSource,
    get_discover_source,
    replay_posting,
)
from job_hunters.config import AirtableTable
from job_hunters.probe import token_from_url
from job_hunters.sources.hn import ITEM_URL, SEARCH_URL

FIXTURES = Path(__file__).parent / "fixtures" / "discover"


def _load(name: str) -> dict | list:
    """One recorded payload by file name."""
    return json.loads((FIXTURES / name).read_text())


def _client_returning(payload, status: int = 200) -> httpx2.Client:
    """A client that answers every request with one canned JSON body."""
    return httpx2.Client(
        transport=httpx2.MockTransport(lambda request: httpx2.Response(status, json=payload))
    )


def _hn_client(search=None, thread=None) -> httpx2.Client:
    """A client answering the search and the thread URLs from the fixtures unless told otherwise."""
    search = search if search is not None else _load("hn_search.json")
    thread = thread if thread is not None else _load("hn_thread.json")

    def handler(request: httpx2.Request) -> httpx2.Response:
        """Routes the two Algolia URLs to their payloads and 404s anything else."""
        url = str(request.url)
        if url == SEARCH_URL:
            return httpx2.Response(200, json=search)
        if url == ITEM_URL.format(id=49522897):
            return httpx2.Response(200, json=thread)
        return httpx2.Response(404, json={"error": "not found"})

    return httpx2.Client(transport=httpx2.MockTransport(handler))


def test_the_discover_registry_names_the_six_sources_and_not_the_boards() -> None:
    """The `discover` sources and the ATS adapters are two registries with nothing in common."""
    assert set(DISCOVER_SOURCES) == {
        "hn", "remoteok", "arbeitnow", "remotive", "eighty_k", "probably_good",
    }
    assert not set(DISCOVER_SOURCES) & set(ADAPTERS)
    assert isinstance(get_discover_source("remotive"), RemotiveSource)


def test_an_unknown_discover_source_is_a_readable_error() -> None:
    """Asking for an unregistered source raises a KeyError naming it."""
    with pytest.raises(KeyError, match="(?i)no discover source named 'linkedin'"):
        get_discover_source("linkedin")


def test_hn_reads_this_months_hiring_thread_and_skips_its_siblings() -> None:
    """The "Who wants to be hired?" thread is listed first and must not be the one read."""
    result = HackerNewsSource(_hn_client()).fetch()
    assert result.status == FetchStatus.OK
    ids = {item.source_job_id for item in result.items}
    assert ids == {"49522903", "49524060", "49537584", "49559854"}


def test_hn_takes_the_first_line_as_the_title_and_the_whole_text_as_the_description() -> None:
    """The `Company | Role | Location` convention is the only title a comment has."""
    result = HackerNewsSource(_hn_client()).fetch()
    prior = next(item for item in result.items if item.source_job_id == "49537584")
    assert prior.title.startswith("Prior Labs | Berlin, Freiburg, NYC")
    assert "\n" not in prior.title
    assert "Research Scientist" in prior.description
    assert prior.url == "https://news.ycombinator.com/item?id=49537584"
    assert prior.company_name is None
    assert isinstance(prior.posted_at, datetime)
    # HTML entities are text again and paragraphs became line breaks.
    assert "&#x2F;" not in prior.description
    assert "<p>" not in prior.description


def test_hn_drops_replies_and_deleted_comments() -> None:
    """A reply is somebody's question and a deleted comment has nothing to read."""
    result = HackerNewsSource(_hn_client()).fetch()
    prior = next(item for item in result.items if item.source_job_id == "49537584")
    assert "children" not in prior.raw
    assert "49599999" not in {item.source_job_id for item in result.items}


def test_hn_replays_from_the_stored_payload() -> None:
    """What was stored rebuilds the same posting without the network."""
    result = HackerNewsSource(_hn_client()).fetch()
    first = result.items[0]
    assert replay_posting("hn", first.raw) == first


def test_hn_with_no_hiring_thread_listed_is_a_failure_not_a_crash() -> None:
    """A month with no thread yet must not be mistaken for a month with no postings."""
    search = {"hits": [{"objectID": "1", "title": "Ask HN: Who wants to be hired? (September 2026)"}]}
    result = HackerNewsSource(_hn_client(search=search)).fetch()
    assert result.status == FetchStatus.FAILED
    assert "Who is hiring" in result.error


def test_hn_search_failure_is_reported() -> None:
    """A 503 from Algolia is a failed fetch with the status in its message."""
    result = HackerNewsSource(_client_returning({"error": "down"}, status=503)).fetch()
    assert result.status == FetchStatus.FAILED
    assert "503" in result.error


def test_remoteok_skips_the_legal_notice_and_names_the_company() -> None:
    """The first list element is a notice (not a job) and every job carries its company."""
    payload = _load("remoteok.json")
    result = RemoteOkSource(_client_returning(payload)).fetch()
    assert result.status == FetchStatus.OK
    assert len(result.items) == len(payload) - 1
    mts = next(item for item in result.items if "Technical Staff" in item.title)
    assert mts.company_name == "Physical Superintelligence"
    assert mts.source == "remoteok"
    assert mts.is_remote is True
    assert mts.url.startswith("https://")
    assert "&lt;" not in mts.description and "<" not in mts.description
    assert isinstance(mts.posted_at, datetime)
    assert replay_posting("remoteok", mts.raw) == mts


def test_remoteok_that_is_not_a_list_is_a_failure() -> None:
    """A dict where a list was expected means the API changed shape."""
    result = RemoteOkSource(_client_returning({"jobs": []})).fetch()
    assert result.status == FetchStatus.FAILED


def test_arbeitnow_reads_the_data_page_and_its_escaped_html() -> None:
    """Jobs sit under `data`. The slug is the id and the description is escaped HTML."""
    payload = _load("arbeitnow.json")
    result = ArbeitnowSource(_client_returning(payload)).fetch()
    assert result.status == FetchStatus.OK
    assert len(result.items) == 3
    scientist = next(item for item in result.items if "Research Scientist" in item.title)
    assert scientist.source_job_id == payload["data"][0]["slug"]
    assert scientist.company_name == "Precisionmedicinegroup"
    assert "&lt;" not in scientist.description and "<div" not in scientist.description
    assert scientist.posted_at.year == 2026
    assert replay_posting("arbeitnow", scientist.raw) == scientist


def test_arbeitnow_follows_the_redirect_from_the_apex_domain() -> None:
    """The plan recorded a 301 from `arbeitnow.com` and the default client must follow it."""
    assert ArbeitnowSource()._client.follow_redirects is True


def test_remotive_reads_jobs_and_a_date_without_an_offset() -> None:
    """`publication_date` carries no offset and must still come out aware."""
    payload = _load("remotive.json")
    result = RemotiveSource(_client_returning(payload)).fetch()
    assert result.status == FetchStatus.OK
    assert len(result.items) == 2
    first = result.items[0]
    assert first.company_name == "iMerit Technology"
    assert first.location_raw == payload["jobs"][0]["candidate_required_location"]
    assert first.posted_at.tzinfo is not None
    assert "<p>" not in first.description
    assert replay_posting("remotive", first.raw) == first


@pytest.mark.parametrize(
    "source", [RemoteOkSource, ArbeitnowSource, RemotiveSource, HackerNewsSource]
)
def test_a_network_error_is_a_failed_result_not_an_exception(source) -> None:
    """Every source turns a connection error into `FetchResult.failed`."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        """Raises the way httpx does when the host is unreachable."""
        raise httpx2.ConnectError("no route", request=request)

    result = source(httpx2.Client(transport=httpx2.MockTransport(handler))).fetch()
    assert result.status == FetchStatus.FAILED
    assert "ConnectError" in result.error


@pytest.mark.parametrize(
    ("source", "broken"),
    [
        (RemoteOkSource, {"jobs": [{"id": "1", "position": "Dev"}]}),
        (ArbeitnowSource, {"data": [{"title": "Dev"}]}),
        (RemotiveSource, {"jobs": [{"title": "Dev"}]}),
    ],
)
def test_a_payload_of_the_wrong_shape_is_a_failure(source, broken) -> None:
    """A list where a dict was expected, or a job without its id, is an API change and is reported."""
    result = source(_client_returning(broken)).fetch()
    assert result.status == FetchStatus.FAILED
    assert "payload" in result.error.lower()


TABLE = AirtableTable(base="app0000000000000a", table="tbl0000000000000a")


def _airtable(source, pages: list[dict], seen: list[httpx2.Request] | None = None, token: str = "pat-test"):
    """An Airtable source whose client answers page `n` for the request carrying offset `n`."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        """Serves the page the offset names and records the request."""
        if seen is not None:
            seen.append(request)
        return httpx2.Response(200, json=pages[int(request.url.params.get("offset", "0"))])

    return source(TABLE, token, httpx2.Client(transport=httpx2.MockTransport(handler)), pause=lambda s: None)


def test_80000_hours_names_the_org_and_passes_a_clean_board_link_to_the_probe() -> None:
    """A Greenhouse apply link names the board outright, so the probe can try it first."""
    payload = _load("eighty_k.json")
    result = _airtable(EightyThousandHoursSource, [payload]).fetch()
    assert result.status == FetchStatus.OK
    anthropic = next(item for item in result.items if item.company_name == "Anthropic")
    assert anthropic.source == "eighty_k"
    assert anthropic.source_job_id == payload["records"][0]["id"]
    assert "Interpretability" in anthropic.title
    assert anthropic.careers_url == anthropic.url
    assert "greenhouse.io/anthropic" in anthropic.careers_url
    assert anthropic.description
    assert anthropic.posted_at.tzinfo is not None
    assert replay_posting("eighty_k", anthropic.raw) == anthropic


def test_80000_hours_passes_a_board_whose_name_holds_a_dot() -> None:
    """`jobs.ashbyhq.com/far.ai` names the board `far.ai` whole, so the apply link goes to the probe."""
    result = _airtable(EightyThousandHoursSource, [_load("eighty_k.json")]).fetch()
    far = next(item for item in result.items if item.company_name == "FAR AI")
    assert far.careers_url == far.url
    assert token_from_url(far.careers_url) == ("ashby", "far.ai")


def _row_with(**fields) -> dict:
    """One recorded 80,000 Hours row with some of its columns replaced."""
    record = _load("eighty_k.json")["records"][0]
    return {**record, "fields": {**record["fields"], **fields}}


def test_80000_hours_reads_a_greenhouse_embed_link_by_the_board_it_names() -> None:
    """An `embed/job_app?for=` apply link names its board in the query, never the word `embed`."""
    link = "https://job-boards.greenhouse.io/embed/job_app?for=twosixtechnologies&token=6228304004"
    posting = EightyThousandHoursSource._to_posting(_row_with(**{"Vacancy Button": link}))
    assert posting.careers_url == link
    assert token_from_url(posting.careers_url) == ("greenhouse", "twosixtechnologies")


def test_80000_hours_falls_back_to_a_careers_page_that_names_a_board_whole() -> None:
    """When the apply link names no board, the vacancies page is passed on and read whole."""
    posting = EightyThousandHoursSource._to_posting(_row_with(**{
        "Vacancy Button": "https://www.example.org/jobs/1",
        "Org's vacancies page": "https://jobs.ashbyhq.com/far.ai",
    }))
    assert token_from_url(posting.careers_url) == ("ashby", "far.ai")


def test_80000_hours_falls_back_to_the_careers_page_when_no_link_names_a_board() -> None:
    """An organization hiring on its own site still gets its careers page recorded."""
    result = _airtable(EightyThousandHoursSource, [_load("eighty_k.json")]).fetch()
    aixi = next(item for item in result.items if item.company_name == "AIXI Labs")
    assert aixi.careers_url == aixi.raw["fields"]["Org's vacancies page"]
    assert '"' not in (aixi.location_raw or "")


def test_probably_good_names_the_organization_and_drops_a_link_to_nowhere() -> None:
    """A short link ending in `undefined` is a broken row on their side and is not kept as the url."""
    payload = _load("probably_good.json")
    result = _airtable(ProbablyGoodSource, [payload]).fetch()
    assert result.status == FetchStatus.OK
    assert {item.company_name for item in result.items} == {
        "Google DeepMind", "Center for a New American Security (CNAS)",
    }
    deepmind = next(item for item in result.items if item.company_name == "Google DeepMind")
    assert deepmind.source == "probably_good"
    assert deepmind.url.startswith("https://go.probablygood.org/")
    assert deepmind.careers_url is None
    cnas = next(item for item in result.items if "CNAS" in item.company_name)
    assert cnas.url is None
    assert replay_posting("probably_good", cnas.raw) == cnas


def test_an_airtable_table_is_read_page_by_page_with_the_token() -> None:
    """Every page is fetched until Airtable stops sending an offset, each one authorized."""
    record = _load("probably_good.json")["records"][0]
    pages = [
        {"records": [dict(record, id="rec1")], "offset": "1"},
        {"records": [dict(record, id="rec2")], "offset": "2"},
        {"records": [dict(record, id="rec3")]},
    ]
    seen: list[httpx2.Request] = []
    pauses: list[float] = []
    source = _airtable(ProbablyGoodSource, pages, seen)
    source._pause = pauses.append
    result = source.fetch()
    assert [item.source_job_id for item in result.items] == ["rec1", "rec2", "rec3"]
    assert len(seen) == 3 and len(pauses) == 2
    assert all(request.headers["Authorization"] == "Bearer pat-test" for request in seen)
    assert str(seen[0].url).startswith("https://api.airtable.com/v0/app0000000000000a/tbl0000000000000a")


def test_a_row_without_a_title_or_an_organization_is_skipped() -> None:
    """There is nothing to filter without a title and nobody to queue without an organization."""
    record = _load("probably_good.json")["records"][0]
    fields = dict(record["fields"])
    fields.pop("Organization")
    page = {"records": [record, dict(record, id="recNoOrg", fields=fields)]}
    result = _airtable(ProbablyGoodSource, [page]).fetch()
    assert result.status == FetchStatus.OK
    assert [item.source_job_id for item in result.items] == [record["id"]]


def test_a_table_whose_columns_were_renamed_is_a_failure_not_an_empty_week() -> None:
    """If no row has the columns the source reads, the board changed and that is reported."""
    page = {"records": [{"id": "rec1", "createdTime": "2026-11-26T00:00:00.000Z", "fields": {"Name": "x"}}]}
    result = _airtable(EightyThousandHoursSource, [page]).fetch()
    assert result.status == FetchStatus.FAILED
    assert "renamed" in result.error


def test_an_airtable_source_without_a_token_fails_before_any_request() -> None:
    """A missing `AIRTABLE_TOKEN` is named in the failure and nothing is sent."""
    seen: list[httpx2.Request] = []
    result = _airtable(ProbablyGoodSource, [{"records": []}], seen, token="").fetch()
    assert result.status == FetchStatus.FAILED
    assert "AIRTABLE_TOKEN" in result.error
    assert seen == []


def test_an_airtable_error_is_reported_without_the_token() -> None:
    """A 401 is a failed fetch naming the status, and the token never reaches the message."""
    client = httpx2.Client(transport=httpx2.MockTransport(lambda request: httpx2.Response(401, json={})))
    result = EightyThousandHoursSource(TABLE, "pat-secret", client, pause=lambda s: None).fetch()
    assert result.status == FetchStatus.FAILED
    assert "401" in result.error
    assert "pat-secret" not in result.error


@pytest.mark.parametrize("source", [EightyThousandHoursSource, ProbablyGoodSource])
def test_an_airtable_network_error_is_a_failed_result_not_an_exception(source) -> None:
    """An unreachable Airtable is `FetchResult.failed`, the same as every other source."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        """Raises the way httpx does when the host is unreachable."""
        raise httpx2.ConnectError("no route", request=request)

    result = source(TABLE, "pat-test", httpx2.Client(transport=httpx2.MockTransport(handler))).fetch()
    assert result.status == FetchStatus.FAILED
    assert "ConnectError" in result.error


def test_an_airtable_source_is_built_from_the_config_and_the_token() -> None:
    """The registry hands the table under `discover.tables` and `AIRTABLE_TOKEN` to the source."""
    from job_hunters.config import AppConfig, Secrets, SearchProfile, SystemConfig
    from pydantic import SecretStr

    tables = {"eighty_k": {"base": TABLE.base, "table": TABLE.table}}
    config = AppConfig(
        search_profile=SearchProfile.model_validate(
            {"titles": {"include": ["x"]}, "keywords": {"strong": ["y"]},
             "location": {"base": "portugal", "priority": [{"work_modes": ["remote"], "regions": ["portugal"]}],
                          "work_authorization": {"have": ["eu"]}},
             "scoring": {"threshold": 70, "max_llm_scores_per_run": 1, "rubric": "r",
                         "bands": [{"low": 0, "high": 100, "meaning": "m"}]}}
        ),
        system=SystemConfig.model_validate({"discover": {"tables": tables}}),
        watchlist=[],
        secrets=Secrets(_env_file=None, airtable_token=SecretStr("pat-test")),
    )
    source = get_discover_source("eighty_k", config)
    assert isinstance(source, EightyThousandHoursSource)
    assert source._table == TABLE and source._token == "pat-test"
