# booking_port.py
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

from persu_client import PersuBackendError, PersuDomainError, persu_client


class BookingPort(ABC):
    """Abstract booking interface separating chat orchestration from booking backend."""

    @abstractmethod
    async def request_booking(
        self,
        facility: dict[str, Any],
        requested_slot: Optional[str] = None,
        authorization_header: Optional[str] = None,
        *,
        jalali_date: Optional[str] = None,
        start_time: Optional[str] = None,
        sessions: int = 1,
        players: int = 1,
        timeout: Optional[float] = None,
        client: Optional[Any] = None,
    ) -> dict[str, Any]:
        """Process a booking request and return {status, facility, action, invoice, message}."""


class RedirectBookingPort(BookingPort):
    """Fallback booking adapter that redirects the user to the facility detail page."""

    async def request_booking(
        self,
        facility: dict[str, Any],
        requested_slot: Optional[str] = None,
        authorization_header: Optional[str] = None,
        *,
        jalali_date: Optional[str] = None,
        start_time: Optional[str] = None,
        sessions: int = 1,
        players: int = 1,
        timeout: Optional[float] = None,
        client: Optional[Any] = None,
    ) -> dict[str, Any]:
        fid = str(facility.get("id", ""))
        name = facility.get("name", "مجموعه ورزشی")
        availability = facility.get("availability")

        if availability is False:
            return {
                "status": "unavailable",
                "facility": facility,
                "action": None,
                "invoice": None,
                "message": (
                    f"متأسفانه مجموعه **{name}** در حال حاضر در سامانه پرسو **غیرفعال / تکمیل ظرفیت** است "
                    "و امکان رزرو آن وجود ندارد. می‌توانید گزینه‌های مشابه دیگر را بررسی کنید."
                ),
            }

        slot_note = f" برای بازه **{requested_slot}**" if requested_slot else ""
        phone = facility.get("phone")
        phone_note = f"\n📞 شماره تماس مجموعه: `{phone}`" if phone else ""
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


class PersuReservationBookingPort(RedirectBookingPort):
    """Live booking adapter connected to Persu Reservations & Availability API."""

    @staticmethod
    def format_open_slots_hint(avail_payload: dict[str, Any], limit: int = 6) -> str:
        slots = avail_payload.get("slots") or []
        open_slots = [s for s in slots if s.get("available")]
        date_str = avail_payload.get("date") or "تاریخ انتخابی"
        sessions = avail_payload.get("sessions", 1)
        if not open_slots:
            return (
                f"در تاریخ **{date_str}** سانس خالی برای "
                f"**{sessions} ساعت** در این مجموعه باقی نمانده است."
            )
        times = "، ".join(f"`{s['start']} تا {s['end']}`" for s in open_slots[:limit])
        total = avail_payload.get("totalPrice")
        price_note = f" (تعرفه کل: **{int(float(total)):,} تومان**)" if total is not None else ""
        more_note = f" و {len(open_slots) - limit} سانس دیگر" if len(open_slots) > limit else ""
        return (
            f"📅 سانس‌های آزاد تاریخ **{date_str}** ({sessions} سانس){price_note}:\n"
            f"• {times}{more_note}"
        )

    async def request_booking(
        self,
        facility: dict[str, Any],
        requested_slot: Optional[str] = None,
        authorization_header: Optional[str] = None,
        *,
        jalali_date: Optional[str] = None,
        start_time: Optional[str] = None,
        sessions: int = 1,
        players: int = 1,
        timeout: Optional[float] = None,
        client: Optional[Any] = None,
    ) -> dict[str, Any]:
        api_client = client or persu_client
        fid = str(facility.get("id", ""))
        name = facility.get("name", "مجموعه ورزشی")

        if facility.get("availability") is False:
            return await super().request_booking(
                facility, requested_slot=requested_slot, authorization_header=authorization_header
            )

        # Case 1: Authenticated user + full Jalali date & start time -> create real pending_payment reservation
        if authorization_header and fid and jalali_date and start_time:
            try:
                created = await api_client.create_reservation(
                    authorization_header,
                    facility_id=fid,
                    jalali_date=jalali_date,
                    start_time=start_time,
                    sessions=max(1, sessions),
                    players=max(1, players),
                    timeout=timeout,
                )
            except PersuDomainError as exc:
                if exc.code == "facility_unavailable":
                    return {
                        "status": "unavailable",
                        "facility": facility,
                        "action": None,
                        "invoice": None,
                        "message": f"متأسفانه مجموعه **{name}** در حال حاضر قابل رزرو نیست.",
                    }

                slots_hint = ""
                if exc.code in {"slot_unavailable", "invalid_booking"}:
                    try:
                        avail = await api_client.get_facility_availability(
                            fid, jalali_date, sessions=sessions, timeout=timeout
                        )
                        slots_hint = "\n\n" + self.format_open_slots_hint(avail)
                    except (PersuDomainError, PersuBackendError):
                        pass

                if exc.code == "slot_unavailable":
                    msg = f"متأسفانه سانس ساعت **{start_time}** در تاریخ **{jalali_date}** برای **{name}** قبلاً رزرو شده است.{slots_hint}"
                else:
                    msg = (
                        f"امکان ثبت رزرو برای **{name}** در تاریخ **{jalali_date}** ساعت **{start_time}** وجود نداشت "
                        f"(سانس باید در آینده و منطبق بر ساعت کاری مجموعه باشد).{slots_hint}"
                    )
                return {
                    "status": "slot_unavailable" if exc.code == "slot_unavailable" else "invalid_booking",
                    "facility": facility,
                    "invoice": None,
                    "action": {
                        "type": "open_facility",
                        "facility_id": fid,
                        "facility_name": name,
                        "path": f"/facilities/{fid}",
                    },
                    "message": msg,
                }

            res = created.get("reservation") or {}
            pay = created.get("payment") or {}
            payment_url = created.get("paymentUrl") or ""
            total_price = res.get("totalPrice", pay.get("amount", 0))

            invoice = {
                "reservation_id": res.get("id"),
                "status": res.get("status", "pending_payment"),
                "facility_id": fid,
                "facility_name": name,
                "date": res.get("date", jalali_date),
                "start_time": res.get("startTime", start_time),
                "end_time": res.get("endTime"),
                "sessions": res.get("sessions", sessions),
                "players": res.get("players", players),
                "price_per_session": res.get("pricePerSession"),
                "total_price": total_price,
                "payment_id": pay.get("id"),
                "authority": pay.get("authority"),
                "payment_status": pay.get("status", "initiated"),
                "payment_url": payment_url,
                "hold_ttl_minutes": 15,
            }
            action = (
                {
                    "type": "open_payment",
                    "url": payment_url,
                    "reservation_id": res.get("id"),
                    "payment_id": pay.get("id"),
                    "facility_id": fid,
                    "facility_name": name,
                }
                if payment_url
                else {
                    "type": "open_facility",
                    "facility_id": fid,
                    "facility_name": name,
                    "path": f"/facilities/{fid}",
                }
            )
            return {
                "status": "pending_payment",
                "facility": facility,
                "invoice": invoice,
                "action": action,
                "message": (
                    f"🧾 **پیش‌رزرو مجموعه {name} ثبت شد (در انتظار پرداخت):**\n"
                    f"• تاریخ: **{invoice['date']}** | ساعت: **{invoice['start_time']} تا {invoice['end_time'] or '--'}** ({invoice['sessions']} سانس)\n"
                    f"• تعداد نفرات: **{invoice['players']} نفر** | مبلغ قابل پرداخت: **{int(float(total_price)):,} تومان**\n"
                    f"• ⏳ این سانس به مدت **۱۵ دقیقه** برای شما نگه داشته می‌شود و تنها پس از تایید نهایی درگاه پرداخت، قطعی خواهد شد."
                ),
            }

        # Case 2: Missing date/time or guest user -> show live available slots if date is known
        base = await super().request_booking(
            facility,
            requested_slot=requested_slot,
            authorization_header=authorization_header,
        )
        if fid and jalali_date:
            try:
                avail = await api_client.get_facility_availability(
                    fid, jalali_date, sessions=sessions, timeout=timeout
                )
                if avail and isinstance(avail.get("slots"), list):
                    hint = self.format_open_slots_hint(avail)
                    if authorization_header:
                        base["message"] = (
                            f"{hint}\n\n"
                            f"برای ثبت مستقیم رزرو در چت، ساعت شروع (و در صورت تمایل تعداد نفرات) را بفرمایید؛ "
                            f"مثلاً: «رزرو {name} تاریخ {jalali_date} ساعت ۲۰ برای ۶ نفر»."
                        )
                    else:
                        base["message"] = (
                            f"{hint}\n\n"
                            "💡 برای ثبت رزرو و پرداخت، ابتدا وارد حساب کاربری خود شوید یا از صفحه مجموعه اقدام کنید."
                        )
            except (PersuDomainError, PersuBackendError):
                pass
        elif authorization_header and not jalali_date:
            base["message"] += (
                f"\n\n✨ همچنین می‌توانید مستقیم همین‌جا رزرو کنید؛ کافی است تاریخ و ساعت را بنویسید "
                f"(مثلاً: «رزرو {name} فردا ساعت ۲۰ برای ۶ نفر»)."
            )
        return base


booking_port: BookingPort = PersuReservationBookingPort()