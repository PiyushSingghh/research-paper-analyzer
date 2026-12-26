from types import SimpleNamespace

import groq
import httpx
import pytest

from src import answer
from src.answer import AnswerError, cited_pages, stream_answer

CHUNKS = [{"page": 3, "text": "Ten layers."}, {"page": 5, "text": "Two heads {x}."}]


def fake_client(monkeypatch, reply):
    def create(**request):
        if isinstance(reply, Exception):
            raise reply
        return [SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=part))]) for part in reply]

    completions = SimpleNamespace(create=create)
    monkeypatch.setattr(answer, "get_client", lambda: SimpleNamespace(chat=SimpleNamespace(completions=completions)))


def test_answer_is_streamed(monkeypatch):
    fake_client(monkeypatch, ["Ten", None, " layers."])
    assert list(stream_answer("How many {layers}?", CHUNKS)) == ["Ten", " layers."]


def error_response(status):
    return httpx.Response(status, request=httpx.Request("POST", "https://example.test"))


@pytest.mark.parametrize("reply, message", [
    ([], "empty answer"),
    (groq.RateLimitError("x", response=error_response(429), body=None), "limit"),
    (groq.AuthenticationError("x", response=error_response(401), body=None), "API key"),
    (groq.APITimeoutError(httpx.Request("POST", "https://example.test")), "too long"),
    (httpx.ReadTimeout("stalled in the middle of the answer"), "too long"),
    (groq.InternalServerError("x", response=error_response(500), body=None), "right now"),
])
def test_failures_become_clear_messages(monkeypatch, reply, message):
    fake_client(monkeypatch, reply)
    with pytest.raises(AnswerError, match=message):
        list(stream_answer("Q?", CHUNKS))


def test_missing_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    answer.get_client.cache_clear()
    with pytest.raises(AnswerError, match="No Groq API key"):
        list(stream_answer("Q?", CHUNKS))


def test_cited_pages_ignores_pages_the_model_was_not_shown():
    assert cited_pages("Ten (Page 3). See pages 5 and 9.", CHUNKS) == [3, 5]
    assert cited_pages("Ten layers.", CHUNKS) == []
