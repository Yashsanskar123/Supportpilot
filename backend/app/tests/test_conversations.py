"""Conversation persistence, history windowing and lifecycle."""

import json

import pytest

from app.db.database import get_sessionmaker
from app.providers.llm import MockLLM, set_llm
from app.services import conversation_service as cs
from app.tests.helpers import add_document, answer, classification, scripted_llm


def test_messages_persist_across_sessions_with_citations_and_meta(db):
    add_document(db)
    set_llm(scripted_llm(classification("question", "standard shipping time"), answer("Standard shipping takes 3-5 business days [1].")))
    conv = cs.create_conversation(db, "cust-1")
    cs.send_customer_message(db, conv.id, "How long does shipping take?")

    with get_sessionmaker()() as fresh:  # brand-new session: nothing is held in memory
        loaded = cs.get_conversation(fresh, conv.id)
        assert loaded.customer_id == "cust-1" and loaded.title.startswith("How long")
        assert [m.role for m in loaded.messages] == ["customer", "assistant"]
        a = loaded.messages[1]
        assert a.citations[0]["document_name"] == "policy.md"
        assert a.meta["response_type"] == "answer" and a.meta["retrieval"]["chunks"] and a.meta["latency_ms"] >= 0
        assert a.meta["confidence_indicators"]["note"].startswith("Heuristic")
        assert a.meta["token_usage"]["prompt_tokens"] > 0 and a.meta["llm"]["provider"] == "mock"


def test_conversation_can_be_continued_and_follow_up_uses_history(db):
    add_document(db)
    seen_history = []

    def handler(messages, json_mode):
        if "routing component" in messages[0].content:
            seen_history.append(messages[1].content)
            return json.dumps(classification("question", "express shipping cost"))
        return json.dumps(answer("Express shipping costs $14.99 [1].", sources=[1]))

    set_llm(MockLLM(handler=handler))
    conv = cs.create_conversation(db)
    cs.send_customer_message(db, conv.id, "Tell me about express shipping")
    cs.send_customer_message(db, conv.id, "and how much is it?")
    assert "Tell me about express shipping" in seen_history[1]  # earlier turn reaches the classifier
    assert len(cs.get_conversation(db, conv.id).messages) == 4


def test_only_a_bounded_window_of_history_is_sent(db):
    add_document(db)
    sizes = []

    def handler(messages, json_mode):
        if "routing component" in messages[0].content:
            sizes.append(messages[1].content.count("Customer:") + messages[1].content.count("Assistant:"))
            return json.dumps(classification("smalltalk"))
        raise AssertionError

    set_llm(MockLLM(handler=handler))
    conv = cs.create_conversation(db)
    for i in range(15):
        cs.send_customer_message(db, conv.id, f"hello number {i}")
    assert max(sizes) <= 9  # 8 recent messages + the "[Earlier topic]" anchor
    assert len(cs.get_conversation(db, conv.id).messages) == 30  # but everything is stored


def test_resolved_conversation_reopens_when_customer_returns(db):
    set_llm(scripted_llm(classification("smalltalk")))
    conv = cs.create_conversation(db)
    cs.send_customer_message(db, conv.id, "hi")
    cs.resolve_conversation(db, conv.id)
    assert cs.get_conversation(db, conv.id).status == "resolved"
    res = cs.send_customer_message(db, conv.id, "hello again")
    assert res.conversation.status == "open"


def test_search_and_filter(db):
    set_llm(scripted_llm(classification("smalltalk")))
    a, b = cs.create_conversation(db, "alice"), cs.create_conversation(db, "bob")
    cs.send_customer_message(db, a.id, "my tent zipper broke")
    cs.send_customer_message(db, b.id, "hello")
    assert [c.id for c in cs.list_conversations(db, q="zipper")[0]] == [a.id]
    assert [c.id for c in cs.list_conversations(db, customer_id="bob")[0]] == [b.id]
    assert cs.list_conversations(db, status="resolved")[1] == 0


# ------------------------------------------------------------ reliability (failed requests, scope, once)
import threading  # noqa: E402

from app.core.exceptions import ProviderError  # noqa: E402
from app.db.models import Escalation, Message  # noqa: E402
from sqlalchemy import func, select  # noqa: E402


def _flaky_llm(fail_times: int):
    from app.providers.llm import MockLLM
    state = {"n": 0}

    def handler(messages, json_mode):
        if "routing component" in messages[0].content:
            if state["n"] < fail_times:
                state["n"] += 1
                raise ProviderError("Groq is unavailable.")
            return '{"intent": "question", "standalone_query": "standard shipping", "clarifying_question": null, "reason": "t"}'
        return ('{"can_answer": true, "claims": [{"text": "Standard shipping takes 3-5 business days.", "sources": [1], "basis": "stated"}]}')

    return MockLLM(handler=handler)


def test_failed_request_then_retry_does_not_duplicate_the_customer_message(db):
    from app.providers.llm import set_llm
    add_document(db)
    conv = cs.create_conversation(db)
    set_llm(_flaky_llm(fail_times=1))
    with pytest.raises(ProviderError):
        cs.send_customer_message(db, conv.id, "How long is standard shipping?")
    db.expire_all()
    msgs = list(db.scalars(select(Message).where(Message.conversation_id == conv.id).order_by(Message.created_at)))
    assert [m.role for m in msgs] == ["customer"]  # kept, but no assistant reply and no failure counted
    assert db.get(type(conv), conv.id).failed_attempts == 0

    result = cs.send_customer_message(db, conv.id, "How long is standard shipping?")  # the customer retries
    assert result.response_type == "answer"
    db.expire_all()
    roles = [m.role for m in db.scalars(select(Message).where(Message.conversation_id == conv.id).order_by(Message.created_at))]
    assert roles == ["customer", "assistant"]  # one customer message, not two


def test_failure_counter_is_per_conversation(db):
    from app.providers.llm import set_llm
    add_document(db)
    set_llm(scripted_llm(classification("question", "do you sell kayaks"), ans=None))
    a, b = cs.create_conversation(db), cs.create_conversation(db)
    cs.send_customer_message(db, a.id, "Do you sell kayaks?")
    db.expire_all()
    assert db.get(type(a), a.id).failed_attempts == 1
    assert db.get(type(b), b.id).failed_attempts == 0  # an unrelated conversation starts clean
    r = cs.send_customer_message(db, b.id, "Do you sell kayaks?")
    assert r.response_type == "no_answer" and not r.escalated  # B's first failure is only a fallback


def test_successful_answer_resets_the_counter_and_is_not_counted_as_a_failure(db):
    from app.providers.llm import set_llm
    add_document(db)
    conv = cs.create_conversation(db)
    set_llm(scripted_llm(classification("question", "do you sell kayaks"), ans=None))
    cs.send_customer_message(db, conv.id, "Do you sell kayaks?")
    set_llm(_flaky_llm(fail_times=0))
    r = cs.send_customer_message(db, conv.id, "How long is standard shipping?")
    assert r.response_type == "answer"
    db.expire_all()
    assert db.get(type(conv), conv.id).failed_attempts == 0
    # ...so one more unsupported question afterwards is a first failure again, not an escalation
    set_llm(scripted_llm(classification("question", "do you sell kayaks"), ans=None))
    assert cs.send_customer_message(db, conv.id, "Do you sell kayaks?").response_type == "no_answer"


def test_repeated_unsupported_questions_escalate_exactly_once(db):
    from app.providers.llm import set_llm
    add_document(db)
    set_llm(scripted_llm(classification("question", "do you sell kayaks"), ans=None))
    conv = cs.create_conversation(db)
    cs.send_customer_message(db, conv.id, "Do you sell kayaks?")
    r = cs.send_customer_message(db, conv.id, "Do you sell canoes kayaks?")
    assert r.escalated and r.response_type == "escalation"
    after = cs.send_customer_message(db, conv.id, "hello?")  # bot stays silent; no second escalation
    assert after.assistant_message is None
    assert db.scalar(select(func.count()).select_from(Escalation).where(Escalation.conversation_id == conv.id)) == 1


def test_two_simultaneous_messages_create_one_escalation(db):
    """Without the per-conversation row lock both requests would see an un-escalated conversation."""
    import time

    from app.providers.llm import set_llm

    def handler(messages, json_mode):
        time.sleep(0.4)  # keeps the first request inside the agent while the second arrives
        return '{"intent": "human_request", "standalone_query": "", "clarifying_question": null, "reason": "t"}'

    set_llm(MockLLM(handler=handler))
    conv = cs.create_conversation(db)
    conv_id = conv.id  # read once here: ORM objects are not shared across threads
    results, errors = [], []

    def worker(text):
        try:
            with get_sessionmaker()() as s:
                # a message the rule-based router does not catch, so the (slow) LLM classifier is used
                results.append(cs.send_customer_message(s, conv_id, text).response_type)
        except Exception as exc:  # pragma: no cover - would fail the assertions below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(t,)) for t in ("could someone call me back please", "any update on this matter")]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors
    assert sorted(results) == ["awaiting_human", "escalation"]
    db.expire_all()
    assert db.scalar(select(func.count()).select_from(Escalation).where(Escalation.conversation_id == conv.id)) == 1
