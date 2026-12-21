"""Rate-limit pacing. No network, no database: a fake clock and a scripted provider."""

import pytest

from app.core.exceptions import RateLimitError
from app.providers.llm import LLMMessage, LLMResponse, ThrottledLLM, TokenUsage
from app.providers.llm.base import LLMProvider
from app.providers.llm.groq import parse_rate_limit


class FakeClock:
    def __init__(self):
        self.now = 1000.0
        self.slept: list[float] = []

    def time(self):
        return self.now

    def sleep(self, s):
        self.slept.append(s)
        self.now += s


class Scripted(LLMProvider):
    name, model = "groq", "fake"

    def __init__(self, tokens=100, fail_times=0, error=None):
        self.calls, self.tokens, self.fail_times, self.error = 0, tokens, fail_times, error

    def _complete(self, messages, *, json_mode, max_tokens, temperature):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise self.error
        return LLMResponse(text="{}", model="fake", usage=TokenUsage(self.tokens, 0))


def make(inner, clock, **kw):
    return ThrottledLLM(inner, clock=clock.time, sleep=clock.sleep, **kw)


MSG = [LLMMessage("user", "hi")]


def test_rpm_is_never_exceeded_in_any_60s_window():
    clock, inner = FakeClock(), Scripted()
    llm = make(inner, clock, rpm=5)
    stamps = []
    for _ in range(20):
        llm.complete(MSG)
        stamps.append(clock.now)
    for i, t in enumerate(stamps):
        assert sum(1 for u in stamps if t - 60 < u <= t) <= 5, (i, stamps)
    assert llm.waited_s > 0


def test_tpm_uses_real_usage_not_the_estimate():
    clock, inner = FakeClock(), Scripted(tokens=400)
    llm = make(inner, clock, tpm=1000)
    for _ in range(6):
        llm.complete(MSG, max_tokens=800)
    # ~400 real tokens per call (estimate ~413), 1000/min budget: at most 2 calls fit per window
    assert clock.now - 1000.0 >= 120


def test_429_waits_for_retry_after_then_succeeds():
    clock = FakeClock()
    inner = Scripted(fail_times=2, error=RateLimitError("429", retry_after=10))
    llm = make(inner, clock)
    resp = llm.complete(MSG)
    assert resp.text == "{}" and inner.calls == 3 and llm.rate_limit_retries == 2
    assert all(10 <= s <= 11.1 for s in clock.slept)


def test_daily_quota_is_raised_immediately_not_retried():
    clock = FakeClock()
    inner = Scripted(fail_times=99, error=RateLimitError("daily", retry_after=600, daily_limit=True))
    llm = make(inner, clock)
    with pytest.raises(RateLimitError):
        llm.complete(MSG)
    assert inner.calls == 1 and clock.slept == [] and llm.unrecovered is not None


def test_gives_up_after_max_retries_and_records_it():
    clock = FakeClock()
    inner = Scripted(fail_times=99, error=RateLimitError("429", retry_after=1))
    llm = make(inner, clock, max_retries=3)
    with pytest.raises(RateLimitError):
        llm.complete(MSG)
    assert inner.calls == 4 and llm.unrecovered is not None


def test_parse_groq_429():
    assert parse_rate_limit({"retry-after": "7"}, "") == (7.0, False)
    msg = "Rate limit reached ... on tokens per minute (TPM): Limit 12000. Please try again in 8.5s."
    assert parse_rate_limit({}, msg) == (8.5, False)
    msg = "Rate limit reached ... on tokens per day (TPD): Limit 100000. Please try again in 7m12.5s."
    assert parse_rate_limit({}, msg) == (432.5, True)
    assert parse_rate_limit({}, "try again in 250ms")[0] == 0.25


# ----------------------------------------------------------------------------- runner recovery
def _case():
    from app.evaluation.dataset import EvalCase

    return EvalCase(id="c1", question="q", expected_behavior="answer", expected_documents=["a.md"])


def test_runner_retries_a_question_whose_call_died_on_429(monkeypatch):
    """A node may swallow the 429 and degrade the answer; the runner must not score that, it must rerun the question."""
    from app.evaluation import runner

    clock = FakeClock()
    llm = make(Scripted(), clock)
    outcomes = iter([RateLimitError("429", retry_after=1), "ok"])

    def fake_agent(deps, state):
        o = next(outcomes)
        if isinstance(o, Exception):
            llm.unrecovered = o  # what ThrottledLLM records when a swallowed 429 was not recovered
            return {"response_type": "no_answer"}  # the degraded result that must NOT be scored
        return {"response_type": "answer"}

    monkeypatch.setattr(runner, "run_agent", fake_agent)
    state, err = runner._run_agent_recovering(None, llm, _case(), case_retries=2)
    assert err is None and state == {"response_type": "answer"}
    assert 65.0 in clock.slept  # cooled down before the retry


def test_runner_stops_on_daily_quota(monkeypatch):
    from app.evaluation import runner

    clock = FakeClock()
    llm = make(Scripted(), clock)

    def fake_agent(deps, state):
        raise RateLimitError("daily", daily_limit=True)

    monkeypatch.setattr(runner, "run_agent", fake_agent)
    state, err = runner._run_agent_recovering(None, llm, _case(), case_retries=2)
    assert state is None and err.daily_limit and clock.slept == []
