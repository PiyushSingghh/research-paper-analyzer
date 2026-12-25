import importlib

import pytest

import src.config as config


@pytest.fixture(autouse=True)
def restore_config():
    yield
    importlib.reload(config)


@pytest.mark.parametrize("value, expected", [
    ("", "openai/gpt-oss-20b"),
    ("some/other-model", "some/other-model"),
])
def test_groq_model(monkeypatch, value, expected):
    monkeypatch.setenv("GROQ_MODEL", value)
    assert importlib.reload(config).GROQ_MODEL == expected
