"""The retrieval diagnostics: how much of each chunk the embedding model can read, and where a phrase sits."""

import logging
from types import SimpleNamespace

from app import cli
from app.providers.embeddings import EmbeddingProvider, HashEmbedder
from app.rag.diagnostics import analyze_chunks, format_report, retrieval_budget_warnings
from app.rag.types import RetrievalConfig
from app.services import settings_service
from app.tests.helpers import add_document


class SmallWindow(EmbeddingProvider):
    """An embedding model that reads 8 'tokens' (whitespace-separated words) and ignores the rest."""
    name, dim = "small-window", 4

    @property
    def max_window(self):
        return 8

    def window_tokens(self, text):
        return len(text.split())

    def embed_documents(self, texts):
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]


def chunk(i, text, page=1, section="Benefits"):
    return SimpleNamespace(chunk_index=i, text=text, page_number=page, section=section, token_count=len(text.split()))


SHORT = "Room rent is limited to 1% of the sum insured"  # 9 words
LONG = " ".join(f"w{i}" for i in range(15)) + " Ayurvedic treatment is limited to INR 20, 000 per policy period"  # evidence starts at word 15


def test_unseen_text_is_measured_per_chunk_and_overall():
    r = analyze_chunks([chunk(0, "Short chunk of five words"), chunk(1, LONG)], SmallWindow())
    assert r.window == 8
    assert [row.unseen_tokens for row in r.rows] == [0, r.rows[1].model_tokens - 8]
    assert r.chunks_over_window == 1
    total = sum(row.model_tokens for row in r.rows)
    assert abs(r.unseen_share - (r.rows[1].model_tokens - 8) / total) < 1e-9


def test_a_phrase_is_located_inside_or_beyond_the_window_even_with_pdf_spacing():
    r = analyze_chunks([chunk(0, SHORT), chunk(1, LONG)], SmallWindow(), finds=["room rent", "20,000", "nowhere to be found"])
    inside = r.finds["room rent"][0]
    assert (inside.chunk_index, inside.offset_tokens, inside.inside_window) == (0, 0, True)
    beyond = r.finds["20,000"][0]  # the PDF wrote "20, 000": still found
    assert (beyond.chunk_index, beyond.inside_window) == (1, False) and beyond.offset_tokens == 21
    assert r.finds["nowhere to be found"] == []


def test_the_report_says_so_in_plain_words():
    text = format_report(analyze_chunks([chunk(1, LONG)], SmallWindow(), finds=["20,000", "zzz"]), name="doc.pdf")
    assert "at most: 8 tokens" in text and "BEYOND the window" in text and "not found in any chunk" in text
    assert "1 of 1 chunks are longer than the window" in text


def test_a_model_with_an_unknown_window_is_reported_as_unknown_not_as_fine():
    r = analyze_chunks([chunk(0, LONG)], HashEmbedder(8), finds=["20,000"])
    assert r.window is None and r.unseen_share is None and r.chunks_over_window == 0
    assert r.finds["20,000"][0].inside_window is None
    assert "unknown" in format_report(r, name="x")


def test_budget_warning_fires_when_the_budget_cannot_hold_the_requested_passages():
    assert retrieval_budget_warnings(RetrievalConfig(final_context_size=3, max_context_tokens=3000), 700) == []
    two = retrieval_budget_warnings(RetrievalConfig(final_context_size=3, max_context_tokens=1500), 700)
    assert len(two) == 1 and "about 2 passage" in two[0] and "2100" in two[0]
    one = retrieval_budget_warnings(RetrievalConfig(final_context_size=5, max_context_tokens=200), 700)
    assert "about 1 passage" in one[0]  # the first passage is always admitted, however large


def test_the_warning_is_logged_once_not_on_every_question(db, caplog):
    settings_service._WARNED.clear()
    row = settings_service.get_assistant_settings(db)
    row.retrieval = {"max_context_tokens": 200, "final_context_size": 5}
    with caplog.at_level(logging.WARNING, logger=settings_service.logger.name):
        settings_service.get_retrieval_config(row)
        settings_service.get_retrieval_config(row)
    assert len([r for r in caplog.records if "Retrieval settings" in r.message]) == 1


def test_the_cli_report_runs_against_an_indexed_document(db, capsys):
    add_document(db, "policy.md")
    assert cli.chunk_report("policy.md", ["2-year"]) == 0
    out = capsys.readouterr().out
    assert "Chunk report for policy.md" in out and 'Phrase "2-year"' in out and "Retrieval settings in effect" in out
    assert cli.chunk_report("missing.pdf", []) == 1


def test_first_requests_on_a_fresh_database_do_not_race_to_create_the_settings_row(db):
    """Two requests arriving together both found no settings row and both tried to create it: one crashed."""
    import threading

    from sqlalchemy import delete, func, select

    from app.db.database import get_sessionmaker
    from app.db.models import AssistantSettings

    db.execute(delete(AssistantSettings))
    db.commit()
    barrier, errors = threading.Barrier(4), []

    def worker():
        try:
            with get_sessionmaker()() as s:
                barrier.wait()
                assert settings_service.get_assistant_settings(s).id == 1
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors
    assert db.scalar(select(func.count()).select_from(AssistantSettings)) == 1
