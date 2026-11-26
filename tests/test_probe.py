"""Tests for finding a company's job board without guessing its slug."""

from __future__ import annotations

import httpx2
import pytest

from job_hunters.probe import probe, slug_variants, token_from_url


def test_slug_variants_cover_the_spellings_the_watchlist_needed() -> None:
    """These six non-obvious slugs must all be reachable."""
    assert "scaleai" in slug_variants("Scale")
    assert "togetherai" in slug_variants("Together")
    assert "liquid-ai" in slug_variants("Liquid")
    assert "lumaai" in slug_variants("Luma")
    assert "perplexity" in slug_variants("Perplexity AI")
    assert "arizeai" in slug_variants("Arize")


def test_slug_variants_are_unique_and_start_with_the_obvious_one() -> None:
    """The most likely slug comes first and no variant is listed twice."""
    variants = slug_variants("Scale AI")
    assert variants[0] == "scaleai"
    assert len(variants) == len(set(variants))


def test_probe_reports_only_boards_that_answer_with_the_right_shape() -> None:
    """Only boards answering with the shape their ATS actually returns count as hits."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        """Answers each ATS's probe URL with a plausible payload, else 404."""
        url = str(request.url)
        if "greenhouse" in url and "/boards/acme/" in url:
            return httpx2.Response(200, json={"jobs": [{"id": 1}, {"id": 2}]})
        if "lever" in url and "/postings/acme?" in url:
            return httpx2.Response(200, json=[{"id": "x"}])
        if "ashby" in url:
            return httpx2.Response(200, json={"jobs": []})  # ashby's "unknown board"
        return httpx2.Response(404, json={"error": "not found"})

    hits = probe("Acme", client=httpx2.Client(transport=httpx2.MockTransport(handler)))
    by_ats = {h.ats: h for h in hits if h.token == "acme"}
    assert by_ats["greenhouse"].job_count == 2
    assert by_ats["lever"].job_count == 1
    assert by_ats["ashby"].job_count == 0


def test_probe_with_nothing_found_returns_empty() -> None:
    """When every board answers 404, probing returns no hits at all."""
    client = httpx2.Client(transport=httpx2.MockTransport(lambda r: httpx2.Response(404)))
    assert probe("Nobody", client=client) == []


@pytest.mark.parametrize(
    ("url", "board"),
    [
        ("https://jobs.ashbyhq.com/far.ai/50a65dc0?embed=js", ("ashby", "far.ai")),
        ("https://jobs.ashbyhq.com/Gray%20Swan%20AI/2ade8bba", ("ashby", "gray swan ai")),
        ("https://job-boards.greenhouse.io/anthropic/jobs/4980430008", ("greenhouse", "anthropic")),
        ("https://boards.greenhouse.io/embed/job_app?for=twosixtechnologies&token=6228304004",
         ("greenhouse", "twosixtechnologies")),
        ("https://boards.greenhouse.io/embed/job_board?for=anthropic", ("greenhouse", "anthropic")),
        ("https://jobs.lever.co/convergentresearch/3f1c", ("lever", "convergentresearch")),
        ("jobs.ashbyhq.com/prior-labs", ("ashby", "prior-labs")),
    ],
)
def test_a_board_link_names_its_whole_board(url: str, board: tuple[str, str]) -> None:
    """The whole first path segment is the board, so dots and spaces are kept, and an embed link names it in `for=`."""
    assert token_from_url(url) == board


@pytest.mark.parametrize(
    "url",
    [
        None,
        "",
        "https://www.far.ai/careers",
        "https://boards.greenhouse.io/embed/job_app?token=6228304004",
        "https://jobs.ashbyhq.com/",
        "https://example.com/apply?next=https://jobs.lever.co/acme",
        "careers@steg.ai",
        "https://jobs.ashbyhq.com/acme%2Fjobs",
        "http://[::1",
    ],
)
def test_a_link_that_names_no_board_gives_no_hint(url: str | None) -> None:
    """A careers page, an embed link without `for=` or a board host mentioned only in a query names no board."""
    assert token_from_url(url) is None
