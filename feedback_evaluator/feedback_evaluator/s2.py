"""Semantic Scholar Graph API: batch paper lookup.

One ``POST .../paper/batch`` carries up to 500 ids (``DOI:<doi>`` or
``ARXIV:<id>``). The unauthenticated rate limit is ~1 req/s, so calls are
spaced; 429/5xx/transport errors retry with backoff. An HTTP 400 means one
id in the batch is malformed (a junk arXiv DOI value does this), so a 400 is
*bisected* to isolate and skip the offender instead of dropping the batch.

Lookup is two-pass: DOIs first (the most precise identifier), then
``ARXIV:<id>`` for whatever the DOI pass missed. All version rows of one
arXiv chain share its base id, so the lookup is keyed by *chain id* and every
version row of a chain gets the same result.
"""

from __future__ import annotations

import os
import re
import time
from datetime import datetime, timezone

import httpx

BASE = "https://api.semanticscholar.org/graph/v1/paper/batch"
BATCH_SIZE = 500  # documented max ids per batch call
MIN_INTERVAL = 1.1  # seconds between calls (intro key limit is 1 req/s)
MAX_RETRIES = 6

#: What we ask S2 for, per matched paper.
FIELDS = ",".join(
    [
        "paperId",
        "externalIds",
        "title",
        "venue",
        "year",
        "publicationVenue",
        "publicationDate",
        "journal",
        "citationCount",
        "influentialCitationCount",
        "referenceCount",
        "isOpenAccess",
        "s2FieldsOfStudy",
    ]
)

DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")
#: more single-id 400s than this is a systematic problem (bad field name /
#: request shape), not a handful of junk ids — fail loudly rather than skip.
MAX_SINGLE_FAILURES = 5


class _BadRequest(Exception):
    """HTTP 400 from S2; the message is the response body."""


def first_doi(rec: dict) -> str | None:
    """The record's DOI. arXiv's ``doi`` field can hold several
    space-separated DOIs; take the first that looks like a DOI (junk values
    can make S2 reject the whole batch)."""
    for d in (rec.get("doi") or "").split():
        if DOI_RE.match(d):
            return d
    return None


def _post_batch(
    client: httpx.Client,
    ids: list[str],
    clock,  # mutable [float] — the monotonic time of the last call
) -> list:
    """POST one batch; returns a list of results aligned with *ids*
    (None where S2 had no record). Retries 429/5xx/transport; raises
    _BadRequest on a 400 for the caller to bisect."""
    for attempt in range(MAX_RETRIES):
        wait = MIN_INTERVAL - (time.monotonic() - clock[0])
        if wait > 0:
            time.sleep(wait)
        clock[0] = time.monotonic()
        try:
            r = client.post(BASE, params={"fields": FIELDS}, json={"ids": ids})
        except httpx.TransportError:
            if attempt >= MAX_RETRIES - 1:
                raise
            time.sleep(2**attempt)
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503, 504):
            if attempt >= MAX_RETRIES - 1:
                r.raise_for_status()
            time.sleep(float(r.headers.get("Retry-After", 2**attempt)))
            continue
        if r.status_code == 400:
            raise _BadRequest(r.text[:500]) from None
        r.raise_for_status()
    raise RuntimeError("S2 batch failed after retries")


def _lookup(
    client: httpx.Client,
    indices: list[int],
    keys: list[str],
    results: dict[int, dict],
    clock,
    log,
) -> dict:
    """Resolve *indices* (position in *keys*); record matches as
    ``results[index] = s2 object``. On a 400, bisect the failing batch to
    isolate the single bad id and skip it."""
    single_failures = 0

    def resolve(chunk: list[int]) -> None:
        nonlocal single_failures
        try:
            resp = _post_batch(client, [keys[j] for j in chunk], clock)
        except _BadRequest:
            if len(chunk) == 1:
                single_failures += 1
                return  # skip the lone offending id
            mid = len(chunk) // 2
            resolve(chunk[:mid])
            resolve(chunk[mid:])
            return
        for j, obj in zip(chunk, resp):  # response order matches request
            if obj is not None:
                results[j] = obj

    for start in range(0, len(indices), BATCH_SIZE):
        chunk = indices[start : start + BATCH_SIZE]
        log(f"  S2 batch {start // BATCH_SIZE + 1}: {len(chunk)} id(s)")
        resolve(chunk)
    if single_failures > MAX_SINGLE_FAILURES:
        raise RuntimeError(
            f"S2: {single_failures} single-id 400s; likely a bad field "
            "name or request shape, not bad ids"
        )
    return results


def enrich(
    rows: list[dict],
    *,
    client: httpx.Client | None = None,
    log=print,
) -> dict[str, tuple[str | None, dict | None]]:
    """Two-pass S2 lookup for *rows* (expanded version rows).

    Returns ``{chain_id: (how, s2_object)}`` where ``how`` is ``"doi"``,
    ``"arxiv"``, or ``None`` (no match — an arXiv-only preprint or a lookup
    miss, so the row keeps null citations/journal). One S2 call per unique
    chain, since every version row shares the chain's doi/id.
    """
    # one representative row per chain id (rows of a chain share doi/id)
    chains: dict[str, dict] = {}
    order: list[str] = []
    for row in rows:
        cid = row.get("chain_id") or row.get("id")
        if cid and cid not in chains:
            chains[cid] = {**row, "id": cid}
            order.append(cid)
    if not order:
        return {}

    headers = {}
    api_key = os.environ.get("S2_API_KEY")
    if api_key:
        headers["x-api-key"] = api_key
    own_client = client is None
    if own_client:
        client = httpx.Client(headers=headers, timeout=120)

    clock = [0.0]
    try:
        result: dict[str, tuple[str | None, dict | None]] = {}
        # pass 1: DOI, indexed by chain position
        doi_hits: dict[int, dict] = {}
        doi_indices = [
            i for i, cid in enumerate(order) if first_doi(chains[cid])
        ]
        doi_keys = [f"DOI:{first_doi(chains[cid])}" for cid in order]
        _lookup(client, doi_indices, doi_keys, doi_hits, clock, log)

        # pass 2: ARXIV id for the chains the DOI pass missed
        arxiv_hits: dict[int, dict] = {}
        miss = [i for i, cid in enumerate(order) if i not in doi_hits]
        arxiv_keys = [f"ARXIV:{cid}" for cid in order]
        if miss:
            log(f"  S2 pass 2 (arXiv id): {len(miss)} miss(es)")
            _lookup(client, miss, arxiv_keys, arxiv_hits, clock, log)

        for i, cid in enumerate(order):
            if i in doi_hits:
                result[cid] = ("doi", doi_hits[i])
            elif i in arxiv_hits:
                result[cid] = ("arxiv", arxiv_hits[i])
            else:
                result[cid] = (None, None)
        return result
    finally:
        if own_client:
            client.close()


def retrieved_at() -> str:
    """A run timestamp (ISO-8601 UTC) recorded on matched rows."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
