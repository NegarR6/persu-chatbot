# booking_port.py
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional


class BookingPort(ABC):
    """
    Abstract interface for booking actions.
    Decouples chatbot conversation logic from whether persu-backend
    currently exposes live transactional booking APIs or venue redirect pages.
    """

    @abstractmethod
    async def request_booking(
        self,
        facility: dict[str, Any],
        requested_slot: Optional[str] = None,
        authorization_header: Optional[str] = None,
    ) -> dict[str, Any]:
        """Execute or prepare a booking for a verified Persu facility."""


class RedirectBookingPort(BookingPort):
    """
    Active adapter for the current persu-backend release (Facility Search & Details).
    Verifies real availability and returns a structured frontend navigation action
    instead of fabricating fake invoices.
    """

    async def request_booking(
        self,
        facility: dict[str, Any],
        requested_slot: Optional[str] = None,
        authorization_header: Optional[str] = None,
    ) -> dict[str, Any]:
        fid = str(facility.get("id", ""))
        name = facility.get("name", "مجموعه ورزشی")
        availability = facility.get("availability")

        if availability is False:
            return {
                "status": "unavailable",
                "facility": facility,
                "invoice": None,
                "action": None,
                "message": (
                    f"در حال حاضر وضعیت مجموعه **{name}** در سامانه پرسو **غیرفعال / تکمیل ظرفیت** ثبت شده است. "
                    "می‌توانم گزینه‌های فعال مشابه در همین محدوده را برایتان پیدا کنم."
                ),
            }

        slot_note = f" برای زمان درخواستی (**{requested_slot}**)" if requested_slot else ""
        phone = (facility.get("phone") or "").strip()
        phone_note = f"\n📞 شماره تماس مجموعه: **{phone}**" if phone else ""
        auth_note = (
            ""
            if authorization_header
            else "\n💡 جهت نهایی‌سازی رزرو در سایت، ورود به حساب کاربری با شماره موبایل مورد نیاز است."
        )

        if availability is True:
            lead = (
                f"مجموعه **{name}** در سامانه پرسو فعال است.{slot_note} "
                "برای مشاهده سانس‌های دقیق و تکمیل فرآیند رزرو، می‌توانید مستقیم وارد صفحه این مجموعه شوید."
            )
        else:
            lead = (
                f"وضعیت لحظه‌ای ظرفیت و سانس‌های **{name}**{slot_note} در صفحه رزرو این مجموعه نمایش داده می‌شود. "
                "برای بررسی موجودی و تکمیل فرآیند رزرو، می‌توانید وارد صفحه این مجموعه شوید."
            )

        return {
            "status": "redirect_required",
            "facility": facility,
            "invoice": None,
            "action": {
                "type": "open_facility",
                "facility_id": fid,
                "facility_name": name,
                "path": f"/facilities/{fid}",
                "requested_slot": requested_slot,
            },
            "message": f"{lead}{phone_note}{auth_note}",
        }


booking_port: BookingPort = RedirectBookingPort()