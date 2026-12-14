# tests/conftest.py
import pytest

from config import Settings, get_settings
from llm_client import llm_client


@pytest.fixture(autouse=True)
def isolate_tests_from_local_dotenv(monkeypatch):
    """Ensure unit tests never read local .env secrets or dev overrides."""
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    get_settings.cache_clear()
    llm_client._client = None
    if hasattr(llm_client, "_client_loop"):
        llm_client._client_loop = None
    yield
    get_settings.cache_clear()
    llm_client._client = None
    if hasattr(llm_client, "_client_loop"):
        llm_client._client_loop = None