# tests/test_session_store.py
import pytest
from session_store import MAX_STORED_MESSAGES, SessionData, SessionStore


@pytest.mark.asyncio
async def test_session_isolation_and_context_persistence():
    store = SessionStore()
    store._redis = None  # Force deterministic in-memory mode for unit test

    s1 = await store.get("user_1")
    s1.add_turn("استخر در تهران", "این استخرها یافت شدند.")
    s1.last_city = "تهران"
    s1.last_sport = "استخر"
    s1.set_facilities([{"id": "uuid-1", "name": "استخر المپیک تهران", "price": 350000.0}])
    await store.save("user_1", s1)

    # Verify user_1 state persisted
    loaded_1 = await store.get("user_1")
    assert loaded_1.last_city == "تهران"
    assert len(loaded_1.last_facilities) == 1
    assert loaded_1.last_facilities[0]["id"] == "uuid-1"

    # Verify user_2 is completely isolated from user_1
    loaded_2 = await store.get("user_2")
    assert loaded_2.messages == []
    assert loaded_2.last_facilities == []


def test_session_sliding_window_bounds():
    session = SessionData()
    for i in range(20):
        session.add_turn(f"msg {i}", f"reply {i}")

    assert len(session.messages) == MAX_STORED_MESSAGES
    assert session.messages[-1]["content"] == "reply 19"