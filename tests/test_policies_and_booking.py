# tests/test_policies_and_booking.py
import pytest
from booking_port import RedirectBookingPort
from policies import extract_weekdays, normalize_text, search_policies


def test_persian_normalization_and_weekdays():
    assert normalize_text("مي خواهم 12 نفره") == "میخواهم ۱۲ نفره"
    assert extract_weekdays("دوشنبه و پنج‌شنبه میخوام") == ["دوشنبه", "پنجشنبه"]
    assert "شنبه" not in extract_weekdays("دوشنبه")
    assert extract_weekdays("شنبه ساعت ۲۱") == ["شنبه"]


def test_policy_rag_has_no_mock_venue_names():
    res = search_policies("قوانین کنسلی و بارندگی چطوره؟")
    assert "کنسلی" in res
    assert "بارندگی" in res
    for legacy_name in ["چمران", "درفشی", "ولنجک", "بعثت"]:
        assert legacy_name not in res


@pytest.mark.asyncio
async def test_redirect_booking_port_checks_availability():
    port = RedirectBookingPort()

    active_fac = {"id": "uuid-123", "name": "استخر المپیک تهران", "availability": True, "phone": "021-88888888"}
    res_ok = await port.request_booking(active_fac, requested_slot="دوشنبه ۱۸")
    assert res_ok["status"] == "redirect_required"
    assert res_ok["action"]["type"] == "open_facility"
    assert res_ok["action"]["facility_id"] == "uuid-123"

    inactive_fac = {"id": "uuid-456", "name": "سالن فوتسال یاس", "availability": False}
    res_unavail = await port.request_booking(inactive_fac)
    assert res_unavail["status"] == "unavailable"
    assert res_unavail["action"] is None