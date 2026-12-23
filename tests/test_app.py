from streamlit.testing.v1 import AppTest


def test_app_starts_without_an_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    app = AppTest.from_file("../app.py", default_timeout=120).run()
    assert not app.exception
    assert app.title[0].value == "Document Q&A with Citations"
    assert not app.toggle  # the paid mode is only offered when a key is configured
    assert app.chat_input[0].disabled
