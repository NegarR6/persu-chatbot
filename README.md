# Persu AI Assistant Service (ARENA)

میکروسرویس مستقل چت‌بات هوشمند برای پلتفرم **Persu**، ساخته‌شده با **FastAPI**، معماری هیبریدی **Neuro-Symbolic** (Fast-Path + Gemini Structured Output با چرخش مدل + Local Fallback)، اتصال غیرهمگام به `persu-backend` و مدیریت نشست با **Redis**.

## ویژگی‌های کلیدی
- **اتصال زنده به داده‌های واقعی Persu:** جستجوی دو مرحله‌ای روی `GET /api/facilities` (فیلتر SQL روی `city` + جستجوی فازی) و غنی‌سازی موازی `top-k` از `GET /api/facilities/{id}` برای جلوگیری از N+1 Query.
- **معماری Zero-Hallucination:** تمام محاسبات بودجه ضمنی، دونگ نفری، مرتب‌سازی (با حذف رکوردهای بی‌قیمت `price == 0`) و بررسی شرطی `availability` به‌صورت قطعی در پایتون انجام می‌شود.
- **حافظه مکالمه چندورکره با Redis:** ذخیره ساختاریافته تاریخچه و حداکثر ۵ مجموعه اخیر برای حل ارجاع $O(1)$، با انقضای خودکار (TTL) و Fallback محلی در محیط توسعه.
- **گاردریل‌های امنیتی:** مسدودسازی حملات Prompt Injection، تلاش برای تغییر قیمت/نقش و الفاظ نامناسب پیش از رسیدن به LLM.
- **شخصی‌سازی امن با JWT:** خواندن `nickName` کاربر لاگین‌شده از `GET /api/me` بدون ذخیره کردن توکن خام در Redis.
- **آماده اتصال به API رزرو آینده:** جداسازی منطق رزرو پشت واسط `BookingPort` (در نسخه فعلی پس از بررسی واقعی `availability`، اکشن استاندارد `open_facility` برای هدایت کاربر به صفحه مجموعه برمی‌گرداند).

## معماری فایل‌ها
- `api.py`: اپلیکیشن FastAPI، CORS، قرارداد خطای یکسان با Persu و اندپوینت‌های `/healthz`، `/readyz`، `/api/chat` و `DELETE /api/chat/sessions/{session_id}`.
- `bot.py`: هسته غیرهمگام چت‌بات، استخراج نیت، جستجو، مقایسه، محاسبه دونگ و تولید `quick_replies` پویا.
- `advanced_intents.py`: منطق شرطی، مقایسه دو مجموعه با نام، تشخیص ورزش‌های ناموجود، کنترل انتقاد و کش امن پروفایل.
- `persu_client.py`: کلاینت `httpx.AsyncClient` با کش TTL ۵ دقیقه‌ای برای جزئیات مجموعه‌ها.
- `session_store.py`: مدیریت نشست‌ها روی Redis (`persu:chatbot:session:{id}`) با Fallback محلی.
- `policies.py`: نرمال‌سازی فارسی/عربی، نقشه ۲۰+ رشته ورزشی Persu و اسناد RAG قوانین پلتفرم.
- `booking_port.py`: لایه انتزاعی رزرو (`BookingPort` / `RedirectBookingPort`).
- `config.py`: مدیریت متغیرهای محیطی با `pydantic-settings`.

## اجرای محلی و تست
```bash
python -m venv venv
# Windows PowerShell: .\venv\Scripts\Activate.ps1
# Linux/macOS: source venv/bin/activate

pip install -r requirements.txt
cp .env.example .env   # GOOGLE_API_KEY را وارد کنید
pytest -v
uvicorn api:app --host 0.0.0.0 --port 8001 --reload