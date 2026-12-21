"""Answer feedback (thumbs) and the dashboard insights: content gaps, down-voted answers."""

from datetime import datetime, timedelta, timezone

from app.db.models import Conversation, Message
from app.services.insights_service import content_gaps, downvoted_answers, feedback_counts, normalize_question

NOW = datetime.now(timezone.utc)


def exchange(db, question, answer, meta, *, minutes_ago=5, conv=None, feedback=None):
    """One customer question + the assistant's reply, stored the way the chat service stores them."""
    conv = conv or Conversation()
    db.add(conv)
    db.flush()
    t = NOW - timedelta(minutes=minutes_ago)
    db.add(Message(conversation_id=conv.id, role="customer", content=question, created_at=t))
    reply = Message(conversation_id=conv.id, role="assistant", content=answer, meta=meta, created_at=t + timedelta(seconds=2),
                    feedback=feedback, feedback_at=t + timedelta(seconds=30) if feedback else None)
    db.add(reply)
    db.commit()
    return conv, reply


NO_ANSWER = {"response_type": "no_answer", "decline_reason": "no_answer:no_relevant_chunks"}
PARTIAL = {"response_type": "answer", "gap_offered": True}
FINE = {"response_type": "answer", "gap_offered": False}


def test_normalization_groups_only_identical_questions():
    assert normalize_question("Do you ship abroad?") == normalize_question("  do YOU ship abroad ")
    assert normalize_question("Do you ship abroad?") != normalize_question("Do you ship to Goa?")
    assert normalize_question("Is ₹999 enough?") == "is ₹999 enough"


def test_content_gaps_count_repeats_and_ignore_answered_questions(db):
    exchange(db, "Do you ship internationally?", "I couldn't find...", NO_ANSWER, minutes_ago=30)
    exchange(db, "do you ship internationally", "I couldn't find...", NO_ANSWER, minutes_ago=20)
    exchange(db, "Do you ship internationally??", "I couldn't find...", NO_ANSWER, minutes_ago=10)
    exchange(db, "Is express shipping free?", "Standard is free. Docs don't say about express.", PARTIAL, minutes_ago=15)
    exchange(db, "How many days to return?", "30 days [1].", FINE, minutes_ago=12)  # answered: not a gap

    gaps = content_gaps(db)
    assert [g["question"] for g in gaps] == ["Do you ship internationally??", "Is express shipping free?"]
    first, second = gaps
    assert first["count"] == 3 and first["kind"] == "no_answer" and first["conversations"] == 3
    assert first["reason"] == "nothing relevant found in the documents"
    assert second["count"] == 1 and second["kind"] == "partial"
    assert first["conversation_id"]  # a way to open an example conversation


def test_old_messages_without_a_decline_reason_still_get_a_reason(db):
    exchange(db, "What is your CEO's name?", "I couldn't find...", {"response_type": "no_answer", "relevance": {"sufficient": False}})
    assert content_gaps(db)[0]["reason"] == "nothing relevant found in the documents"


def test_gaps_respect_the_time_window(db):
    exchange(db, "Ancient question?", "x", NO_ANSWER, minutes_ago=60 * 24 * 40)  # 40 days ago
    assert content_gaps(db, days=30) == []
    assert len(content_gaps(db, days=60)) == 1


def test_customer_can_rate_an_answer_and_change_or_clear_it(client, db):
    conv, reply = exchange(db, "How many days?", "30 days [1].", FINE)
    url = f"/api/chat/conversations/{conv.id}/messages/{reply.id}/feedback"
    assert client.put(url, json={"value": "up"}).json()["feedback"] == "up"
    assert client.put(url, json={"value": "down"}).json()["feedback"] == "down"
    assert client.get(f"/api/chat/conversations/{conv.id}").json()["messages"][1]["feedback"] == "down"  # survives a refresh
    assert client.put(url, json={"value": None}).json()["feedback"] is None
    assert client.put(url, json={"value": "meh"}).status_code == 422


def test_feedback_is_scoped_to_the_conversation_and_to_assistant_answers(client, db):
    conv_a, reply_a = exchange(db, "Q1?", "A1", FINE)
    conv_b, _ = exchange(db, "Q2?", "A2", FINE)
    # another conversation's id cannot rate this answer
    assert client.put(f"/api/chat/conversations/{conv_b.id}/messages/{reply_a.id}/feedback", json={"value": "down"}).status_code == 404
    # customer messages cannot be rated
    customer_msg = next(m for m in conv_a.messages if m.role == "customer")
    assert client.put(f"/api/chat/conversations/{conv_a.id}/messages/{customer_msg.id}/feedback", json={"value": "up"}).status_code == 404


def test_downvoted_answers_and_counts(db):
    exchange(db, "Can I return sale items?", "Yes, anytime.", FINE, feedback="down", minutes_ago=10)
    exchange(db, "Shipping time?", "3-5 days [1].", FINE, feedback="up", minutes_ago=9)
    exchange(db, "Another?", "ok", FINE, minutes_ago=8)
    assert feedback_counts(db) == {"up": 1, "down": 1}
    bad = downvoted_answers(db)
    assert len(bad) == 1 and bad[0]["question"] == "Can I return sale items?" and bad[0]["answer"] == "Yes, anytime."


def test_insights_endpoint_needs_an_admin(client, admin_headers, db):
    exchange(db, "Do you ship internationally?", "I couldn't find...", NO_ANSWER)
    assert client.get("/api/overview/insights").status_code in (401, 403)
    body = client.get("/api/overview/insights", headers=admin_headers).json()
    assert body["content_gaps"][0]["question"] == "Do you ship internationally?"
    assert body["feedback"] == {"up": 0, "down": 0} and body["downvoted_answers"] == []
