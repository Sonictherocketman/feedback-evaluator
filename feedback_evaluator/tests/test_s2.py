"""s2: the batched Semantic Scholar lookup, tested offline with a fake
httpx client (no network). Covers the two-pass structure (DOI, then
arXiv id), the bisection on a 400, and ``first_doi`` junk handling.
"""

import httpx
import pytest

from feedback_evaluator import s2

# ------------------------------------------------------------------- first_doi


def test_first_doi():
    assert s2.first_doi({"doi": None}) is None
    assert s2.first_doi({"doi": ""}) is None
    assert s2.first_doi({}) is None
    # a clean single DOI
    assert s2.first_doi({"doi": "10.1007/JHEP02(2023)028"}) == (
        "10.1007/JHEP02(2023)028"
    )
    # several space-separated; the first that *looks* like a DOI wins
    assert (
        s2.first_doi({"doi": "junk 10.1103/PhysRevA.104.012218 more 10.2/x"})
        == "10.1103/PhysRevA.104.012218"
    )
    # a junk value that's not a DOI (too-short registrant) is skipped
    assert s2.first_doi({"doi": "10.123/x 10.1234/good"}) == "10.1234/good"


# ------------------------------------------------------------------- fakes


def _req():
    return httpx.Request("POST", "https://example.com")


class FakeResp:
    def __init__(self, status_code, body=None, retry_after=None, text=""):
        self.status_code = status_code
        self._body = body if body is not None else []
        self.text = text
        self.headers = {"Retry-After": str(retry_after)} if retry_after else {}

    def json(self):
        return self._body

    def raise_for_status(self):
        if 400 <= self.status_code < 600:
            raise httpx.HTTPStatusError(
                f"{self.status_code}", request=_req(), response=self
            )


class FakeClient:
    """A scripted stand-in for httpx.Client.

    ``responses[id]`` maps an S2 id to either a result ``dict`` (a 200
    entry) or the string ``"400"`` (that id makes the call fail with a
    400 — how bisection is driven). Ids absent from the map return a None
    entry in a 200 body (S2 had no record).
    """

    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    def post(self, url, params=None, json=None):
        ids = json["ids"]
        self.calls.append(list(ids))
        if any(self.responses.get(id_) == "400" for id_ in ids):
            return FakeResp(400)
        return FakeResp(200, [self.responses.get(id_) for id_ in ids])


# ------------------------------------------------------------------- enrich


def test_enrich_two_pass_and_bisect(monkeypatch):
    A, B, C, D = "aa", "bb", "cc", "dd"
    doi_A = "10.1000/aa"
    doi_C_junk = "10.99990/bad"  # its DOI 400s; the ARXIV id still matches
    rows = [
        {"chain_id": A, "id": A, "doi": doi_A, "version": "v1"},
        {"chain_id": A, "id": A, "doi": doi_A, "version": "v2"},  # dup chain
        {"chain_id": B, "id": B, "doi": None, "version": "v1"},
        {"chain_id": C, "id": C, "doi": doi_C_junk, "version": "v1"},
        {"chain_id": D, "id": D, "doi": "10.1001/dd", "version": "v1"},
    ]
    # no real rate-limit pacing: zero the interval and sleep so the test
    # is fast and deterministic (the production value is 1.1s)
    monkeypatch.setattr(s2, "MIN_INTERVAL", 0.0)
    monkeypatch.setattr("time.sleep", lambda s: None)
    client = FakeClient(
        {
            f"DOI:{doi_A}": {"citationCount": 10, "venue": "JA"},
            f"ARXIV:{B}": {"citationCount": 2, "venue": "JB"},
            f"ARXIV:{C}": {"citationCount": 3, "venue": "JC"},
            f"DOI:{doi_C_junk}": "400",  # junk DOI: the call 400s
            # D's DOI resolves to nothing (absent key -> None)
        }
    )
    result = s2.enrich(rows, client=client, log=lambda *a: None)

    # A matched by doi (both its version rows share the chain result)
    assert result[A] == ("doi", {"citationCount": 10, "venue": "JA"})
    # B had no DOI -> matched by arxiv in pass 2
    assert result[B] == ("arxiv", {"citationCount": 2, "venue": "JB"})
    # C: junk DOI 400'd in pass 1, but pass 2's ARXIV id still matched
    assert result[C] == ("arxiv", {"citationCount": 3, "venue": "JC"})
    # D: nothing matched
    assert result[D] == (None, None)


def test_enrich_no_matches(monkeypatch):
    monkeypatch.setattr(s2, "MIN_INTERVAL", 0.0)
    monkeypatch.setattr("time.sleep", lambda s: None)
    rows = [{"chain_id": "x", "id": "x", "doi": None, "version": "v1"}]
    result = s2.enrich(rows, client=FakeClient({}), log=lambda *a: None)
    assert result == {"x": (None, None)}


def test_enrich_empty():
    assert s2.enrich([], client=FakeClient({}), log=lambda *a: None) == {}


def test_enrich_rejects_too_many_single_failures(monkeypatch):
    # 10 distinct junk DOIs each 400 on their own -> past the threshold
    # ("systematic problem"), so raise rather than silently skip
    rows = [
        {
            "chain_id": f"c{i}",
            "id": f"c{i}",
            "doi": f"10.9{i:03d}/x",
            "version": "v1",
        }
        for i in range(10)
    ]
    client = FakeClient({f"DOI:10.9{i:03d}/x": "400" for i in range(10)})
    monkeypatch.setattr(s2, "BATCH_SIZE", 3)  # force many small batches
    monkeypatch.setattr(s2, "MIN_INTERVAL", 0.0)
    monkeypatch.setattr("time.sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="bad field name or request shape"):
        s2.enrich(rows, client=client, log=lambda *a: None)


def test_enrich_tolerates_until_threshold(monkeypatch):
    # up to the threshold of single failures is tolerated (skip, no raise)
    monkeypatch.setattr(s2, "BATCH_SIZE", 5)
    monkeypatch.setattr(s2, "MIN_INTERVAL", 0.0)
    monkeypatch.setattr("time.sleep", lambda s: None)
    rows = [
        {
            "chain_id": f"c{i}",
            "id": f"c{i}",
            "doi": f"10.9{i:03d}/x",
            "version": "v1",
        }
        for i in range(5)
    ]
    client = FakeClient({f"DOI:10.9{i:03d}/x": "400" for i in range(5)})
    result = s2.enrich(rows, client=client, log=lambda *a: None)
    assert all(how is None for how, _ in result.values())


# ------------------------------------------------------------------- retry


def test_post_batch_retries_429_then_succeeds(monkeypatch):
    # a 429 then a 200: retried, and the second body is what's returned.
    monkeypatch.setattr("time.sleep", lambda s: None)
    calls = {"n": 0}

    class Flaky:
        def post(self, url, params=None, json=None):
            calls["n"] += 1
            if calls["n"] == 1:
                return FakeResp(429, retry_after=0)
            return FakeResp(200, [{"citationCount": 1}])

    result = s2._post_batch(Flaky(), ["DOI:10.1/x"], [0.0])
    assert result == [{"citationCount": 1}]
    assert calls["n"] == 2


def test_post_batch_fails_fast_on_other_4xx(monkeypatch):
    # a 404 is not retryable: raise immediately, no wasted retries
    monkeypatch.setattr("time.sleep", lambda s: None)
    calls = {"n": 0}

    class Always404:
        def post(self, url, params=None, json=None):
            calls["n"] += 1
            return FakeResp(404)

    with pytest.raises(httpx.HTTPStatusError):
        s2._post_batch(Always404(), ["DOI:10.1/x"], [0.0])
    assert calls["n"] == 1


def test_post_batch_exhausts_retries_on_5xx(monkeypatch):
    # a persistent 500 is retried MAX_RETRIES times, then raises
    monkeypatch.setattr("time.sleep", lambda s: None)
    calls = {"n": 0}

    class Always500:
        def post(self, url, params=None, json=None):
            calls["n"] += 1
            return FakeResp(500)

    with pytest.raises(httpx.HTTPStatusError):
        s2._post_batch(Always500(), ["DOI:10.1/x"], [0.0])
    assert calls["n"] == s2.MAX_RETRIES
