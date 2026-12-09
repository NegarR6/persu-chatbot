# tests/test_session_store.py
import pytest

from config import Settings
from session_store import MAX_STORED_MESSAGES, SessionData, SessionStore, build_session_key


def test_build_session_key_namespaces():
    assert build_session_key("abc-123", user_id="user-42") == "chat:session:user:user-42:abc-123"
    assert build_session_key("abc-123", user_id=None) == "chat:session:guest:abc-123"
    assert build_session_key("abc-123", user_id="") == "chat:session:guest:abc-123"


@pytest.mark.asyncio
async def test_session_isolation_and_context_persistence():
    store = SessionStore(Settings(app_env="development", redis_url=""))

    shared_sid = "11111111-1111-1111-1111-111111111111"
    s1 = await store.get(shared_sid, user_id="user_1")
    s1.add_turn("استخر در تهران", "این استخرها یافت شدند.")
    s1.last_city = "تهران"
    s1.last_sport = "استخر"
    s1.set_facilities([{"id": "uuid-1", "name": "استخر المپیک تهران", "price": 350000.0}])
    await store.save(shared_sid, s1, user_id="user_1")

    # Verify user_1 state persisted under user_1 namespace
    loaded_1 = await store.get(shared_sid, user_id="user_1")
    assert loaded_1.last_city == "تهران"
    assert len(loaded_1.last_facilities) == 1
    assert loaded_1.last_facilities[0]["id"] == "uuid-1"

    # Verify user_2 and guest with the EXACT same session_id cannot see user_1's session
    loaded_2 = await store.get(shared_sid, user_id="user_2")
    assert loaded_2.messages == []
    assert loaded_2.last_facilities == []

    loaded_guest = await store.get(shared_sid, user_id=None)
    assert loaded_guest.messages == []
    assert loaded_guest.last_facilities == []

    # Clearing user_2 does not affect user_1
    await store.clear(shared_sid, user_id="user_2")
    assert len((await store.get(shared_sid, user_id="user_1")).messages) == 2


def test_production_mode_rejects_missing_redis():
    with pytest.raises(RuntimeError, match="REDIS_URL"):
        SessionStore(Settings(app_env="production", redis_url=""))


def test_session_sliding_window_bounds():
    session = SessionData()
    for i in range(20):
        session.add_turn(f"msg {i}", f"reply {i}")

    assert len(session.messages) == MAX_STORED_MESSAGES
    assert session.messages[-1]["content"] == "reply 19"
