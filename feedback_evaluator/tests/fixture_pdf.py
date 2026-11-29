"""Build a small, real, multi-page PDF for the extract tests.

Uncompressed, text-only, Helvetica: fast for pypdf to parse, and with
enough pages/lines that an extracted text file is unambiguously
non-trivial (>1000 chars) and the flaky-page salvage test has several
pages to lose. Stdlib only; the PDF is written as raw objects.
"""

from __future__ import annotations

PAGES = 12
LINES_PER_PAGE = 8


def build_title_page_pdf(dest, doi_text: str | None = None) -> None:
    """A one-page PDF whose title page optionally carries a DOI line (in
    the doi.org form the extractor prefers), so ``extract_doi`` can be
    tested end-to-end without a real corpus. ``None`` gives an
    arXiv-only-style page with no DOI."""
    objects: dict[int, bytes] = {}
    objects[1] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[3] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
    ops = [b"BT", b"/F1 12 Tf", b"14 TL", b"10 740 Td", b"(A title) Tj", b"T*"]
    if doi_text is None:
        ops.append(b"(arXiv:9999.99999v1 [stat.ME]) Tj")
    else:
        ops.append(b"(Published. " + doi_text.encode("latin-1") + b") Tj")
        # PDF text content: parens are balanced, pypdf returns the inner
        # text verbatim
    ops.append(b"ET")
    stream = b"\n".join(ops)
    objects[4] = b"<< /Length %d >>\nstream\n%s\nendstream" % (
        len(stream),
        stream,
    )
    objects[5] = (
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 3 0 R >> >> /Contents 4 0 R >>"
    )
    objects[2] = b"<< /Type /Pages /Kids [5 0 R] /Count 1 >>"

    n = len(objects)
    body = b"%PDF-1.4\n"
    offsets: dict[int, int] = {}
    for num in range(1, n + 1):
        offsets[num] = len(body)
        body += b"%d 0 obj\n%s\nendobj\n" % (num, objects[num])
    xref_pos = len(body)
    body += b"xref\n0 %d\n0000000000 65535 f \n" % (n + 1)
    for num in range(1, n + 1):
        body += b"%010d 00000 n \n" % offsets[num]
    body += (
        b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n"
        % (n + 1, xref_pos)
    )
    with open(dest, "wb") as fh:
        fh.write(body)


def _page_stream(page: int) -> bytes:
    """One page's content stream: a few *distinct* lines per page (each
    line carries its page+line number so merge_pages' header/footer
    dedup doesn't drop them as repeated running heads)."""
    ops = [b"BT", b"/F1 12 Tf", b"14 TL", b"10 740 Td"]
    for i in range(LINES_PER_PAGE):
        line = f"Page {page} line {i} The quick brown fox jumps over the lazy dog while the paper continues."
        ops.append(b"(" + line.encode("latin-1") + b") Tj")
        if i < LINES_PER_PAGE - 1:
            ops.append(b"T*")
    ops += [b"ET"]
    return b"\n".join(ops)


def build_fixture_pdf(dest) -> None:
    """Write the fixture to *dest* (a path). Overwrites."""
    objects: dict[int, bytes] = {}
    # 1 = catalog, 2 = pages, 3 = font; pages start at 4, each page is
    # followed by its content stream
    objects[1] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[3] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"

    kids: list[bytes] = []
    next_num = 4
    for page_idx in range(PAGES):
        page_num, content_num = next_num, next_num + 1
        next_num += 2
        stream = _page_stream(page_idx)
        objects[content_num] = b"<< /Length %d >>\nstream\n%s\nendstream" % (
            len(stream),
            stream,
        )
        objects[page_num] = (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 3 0 R >> >> "
            b"/Contents %d 0 R >>" % content_num
        )
        kids.append(b"%d 0 R" % page_num)
    objects[2] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (
        b" ".join(kids),
        PAGES,
    )

    n = len(objects)
    body = b"%PDF-1.4\n"
    offsets: dict[int, int] = {}
    for num in range(1, next_num):
        offsets[num] = len(body)
        body += b"%d 0 obj\n%s\nendobj\n" % (num, objects[num])
    xref_pos = len(body)
    body += b"xref\n0 %d\n0000000000 65535 f \n" % (n + 1)
    for num in range(1, n + 1):
        body += b"%010d 00000 n \n" % offsets[num]
    body += (
        b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n"
        % (n + 1, xref_pos)
    )
    with open(dest, "wb") as fh:
        fh.write(body)
