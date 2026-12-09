# tests/test_policies_and_booking.py
import pytest

from booking_port import RedirectBookingPort
from persu_client import PersuAPIClient
from policies import (
    SYSTEM_TRUTHFULNESS_POLICY,
    extract_weekdays,
    format_facility_context_for_llm,
    normalize_text,
    search_policies,
)


def test_persian_normalization_and_weekdays():
    assert normalize_text("مي خواهم 12 نفره") == "میخواهم ۱۲ نفره"
    assert extract_weekdays("دوشنبه و پنج‌شنبه میخوام") == ["دوشنبه", "پنجشنبه"]
    assert "شنبه" not in extract_weekdays("دوشنبه")
    assert extract_weekdays("شنبه ساعت ۲۱") == ["شنبه"]


def test_policy_rag_has_no_mock_venue_names_and_has_truthfulness_policy():
    res = search_policies("قوانین کنسلی و بارندگی چطوره؟")
    assert "کنسلی" in res
    assert "بارندگی" in res
    for legacy_name in ["چمران", "درفشی", "ولنجک", "بعثت"]:
        assert legacy_name not in res
    assert "نامشخص" in SYSTEM_TRUTHFULNESS_POLICY
    ctx = format_facility_context_for_llm({"id": "1", "name": "تست", "price": None, "rating": None})
    assert "price" not in ctx
    assert "rating" not in ctx


def test_normalize_facility_preserves_none_for_missing_fields():
    normalized = PersuAPIClient.normalize_facility(
        {
            "id": "fac-1",
            "name": "مجموعه تستی",
            "type": "استخر",
            "location": "تهران، ونک",
        }
    )
    assert normalized["availability"] is None
    assert normalized["price"] is None
    assert normalized["rating"] is None
    assert normalized["gender"] is None
    assert normalized["hours"] is None
    assert normalized["phone"] is None
    assert normalized["amenities"] is None


@pytest.mark.asyncio
async def test_redirect_booking_port_checks_availability_and_none():
    port = RedirectBookingPort()

    active_fac = {"id": "uuid-123", "name": "استخر المپیک تهران", "availability": True, "phone": "021-88888888"}
    res_ok = await port.request_booking(active_fac, requested_slot="دوشنبه ۱۸")
    assert res_ok["status"] == "redirect_required"
    assert res_ok["action"]["type"] == "open_facility"
    assert res_ok["action"]["facility_id"] == "uuid-123"
    assert "فعال است" in res_ok["message"]

    unknown_fac = {"id": "uuid-789", "name": "مجموعه بدون وضعیت", "availability": None}
    res_unknown = await port.request_booking(unknown_fac, requested_slot="سه‌شنبه ۲۰")
    assert res_unknown["status"] == "redirect_required"
    assert res_unknown["action"]["facility_id"] == "uuid-789"
    assert "فعال است" not in res_unknown["message"]
    assert "لحظه‌ای" in res_unknown["message"]

    inactive_fac = {"id": "uuid-456", "name": "سالن فوتسال یاس", "availability": False}
    res_unavail = await port.request_booking(inactive_fac)
    assert res_unavail["status"] == "unavailable"
    assert res_unavail["action"] is None
