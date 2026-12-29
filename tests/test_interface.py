import pytest
from streamlit.testing.v1 import AppTest

import src.answer
import src.library
from src.answer import AnswerError


@pytest.fixture
def app(monkeypatch):
    calls = []

    def stream(question, chunks):
        calls.append(question)
        yield from ["Ten layers ", f"(Page {chunks[0]['page']})."]

    monkeypatch.setattr(src.library, "find_context", lambda paper, question: paper["chunks"][-1:])
    monkeypatch.setattr(src.library, "find_overview", lambda paper, question: paper["chunks"][:1])
    monkeypatch.setattr(src.answer, "stream_answer", stream)
    app = AppTest.from_file("../src/app/interface.py", default_timeout=30).run()
    app.calls = calls
    return app


def button(app, label):
    return next(b for b in app.button if b.label == label)


def test_quick_question_is_answered_with_a_page_link(app):
    button(app, "Results").click().run()
    button(app, "Get answer").click().run()
    assert not app.exception
    shown = " ".join(m.value for m in app.markdown)
    assert "Ten layers (Page 1)." in shown
    assert "https://arxiv.org/pdf/2505.24717v1#page=1" in shown
    assert app.calls == ["What are the main results of the paper?"]


def test_typed_question_uses_the_measured_search(app):
    app.text_area[0].set_value("How many layers?").run()
    button(app, "Get answer").click().run()
    assert not app.exception
    assert "(Page 1)" not in " ".join(m.value for m in app.markdown)


def test_repeated_question_is_not_sent_again(app):
    button(app, "Get answer").click().run()
    button(app, "Get answer").click().run()
    assert not app.exception and len(app.calls) == 1


def test_empty_question_is_refused(app):
    app.text_area[0].set_value("  ").run()
    button(app, "Get answer").click().run()
    assert app.warning and app.calls == []


def test_model_failure_is_shown_as_a_message(app, monkeypatch):
    def fail(question, chunks):
        raise AnswerError("Groq's free limit was reached.")
        yield

    monkeypatch.setattr(src.answer, "stream_answer", fail)
    button(app, "Get answer").click().run()
    assert not app.exception and "limit" in app.error[0].value
