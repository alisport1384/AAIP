# سند ۱۰ — مشخصات فنی فاز ۶: اپلیکیشن کامل ۱۰۰٪ آنلاین فارسی RTL (FastAPI SSE + رابط چت ادامه‌دار)

این سند معماری، پروتکل استریم SSE، امنیت آپلود اسناد RAG، رابط کاربری فارسی راست‌به‌چپ (RTL)، استقرار تمام‌آنلاین (بدون نیاز به کامپیوتر محلی) و نتایج دابل‌چک با مثال نقض در **دوره ۹ (فاز ۶)** را ثبت می‌کند.

---

## ۱. پژوهش فنی و الگوهای ۲۰۲۵–۲۰۲۶ اعمال‌شده

پیش از پیاده‌سازی، بهترین شیوه‌های ۲۰۲۵–۲۰۲۶ در سه محور بررسی و مستقیماً در کد اعمال شدند:

1. **استریم واقعی `FastAPI` + `Server-Sent Events (SSE)` برای عامل‌های چندابزاری:**
   - استفاده از `StreamingResponse` با `AsyncGenerator` غیرمسدودکننده، نوع `text/event-stream; charset=utf-8` و هدر حیاتی `X-Accel-Buffering: no` + `Cache-Control: no-cache` برای جلوگیری از بافرشدن استریم پشت Reverse Proxy (Nginx / Cloudflare / Hugging Face Proxy).
   - نگه‌داشتن `asyncio.Semaphore` **درون خود Generator** (نه بیرون آن) تا ظرفیت استریم‌های هم‌زمان تا لحظه پایان استریم به‌درستی محدود شود.
   - بررسی دوره‌ای `request.is_disconnected()` و مدیریت تمیز `asyncio.CancelledError` برای قطع فوری استریم هنگام کلیک کاربر روی دکمه **«توقف»** (`AbortController`).
   - چون `EventSource` مرورگر فقط `GET` را پشتیبانی می‌کند، کلاینت از `fetch(..., { method: "POST" })` + `ReadableStream` + `TextDecoder(..., { stream: true })` و جداکننده `\r?\n\r?\n` استفاده می‌کند.

2. **امنیت سخت‌گیرانه آپلود فایل در `FastAPI` (`RAGWorkspaceManager`):**
   - فهرست مجاز پسوندها محدود به `.md`، `.markdown`، `.txt`، `.json`، `.jsonl`، `.pdf`، `.docx` (رد فوری `.py`، `.html`، `.js`، `.sh` با HTTP `415`).
   - خواندن تکه‌تکه (`256 KiB`) با اعمال سقف حجم (`10 MiB`) **حین دریافت** (نه پس از بارگذاری کامل در RAM) و پاک‌سازی فوری فایل ناقص با HTTP `413`.
   - دفاع در برابر Path Traversal روی مسیرهای POSIX (`../../`) و Windows (`..\..\`) با `PureWindowsPath` + پیشوند UUID یکتا + بررسی `dest.resolve().is_relative_to(upload_dir.resolve())`.
   - کنترل Magic Bytes (`%PDF-` برای PDF، `PK\x03\x04` برای DOCX) و منع بایت `NUL` + بررسی UTF-8 معتبر برای اسناد متنی.
   - حذف اتمی سند با بازسازی قطعی نمایه BM25 + برداری (`_rebuild_index_locked`) به طوری که صفر قطعه قدیمی (Stale Chunk) در جستجو باقی نماند.

3. **استقرار ۱۰۰٪ آنلاین بدون نیاز به کامپیوتر محلی (`Hugging Face Spaces` & `Google Colab`):**
   - `Dockerfile` مطابق استاندارد Docker SDK هاگینگ‌فیس: کاربر غیرریشه `UID 1000` (`useradd -m -u 1000 user`)، پورت `7860`، گوش‌دادن روی `0.0.0.0`، فلگ‌های `--proxy-headers --forwarded-allow-ips='*'`، و پاسخ HTTP `200` روی مسیر ریشه `/`.
   - فایل آماده [`deploy/huggingface_space_README.md`](../deploy/huggingface_space_README.md) با هدر YAML (`sdk: docker`, `app_port: 7860`).
   - نوت‌بوک یک‌کلیکه [`notebooks/phase6_launch_web_app_colab.ipynb`](../notebooks/phase6_launch_web_app_colab.ipynb) برای اجرای آنلاین روی Colab با لینک عمومی HTTPS از طریق `cloudflared` (بدون نیاز به توکن ngrok).

---

## ۲. معماری ماژول‌های فاز ۶ (`src/aaip/app/`)

| فایل | مسئولیت |
| :--- | :--- |
| `src/aaip/app/rag_manager.py` | مدیریت امن و ماندگار اسناد RAG (`RAGWorkspaceManager`)، آپلود جریانی با سقف حجم، افزودن متن مستقیم از مرورگر، حذف تکراری SHA-256، حذف اتمی و بازسازی نمایه |
| `src/aaip/app/orchestrator.py` | ارکستراتور ناهمگام `AAIPAgentOrchestrator` متصل به هر ۵ فاز قبلی در ۳ حالت اجرایی: `orchestrated` (ابری بدون GPU)، `openai_compatible` (مدل ابری/vLLM) و `huggingface` (`AAIP-Qwen2.5-0.5B`) |
| `src/aaip/app/server.py` | سرور `FastAPI` با کارخانه ایزوله `create_app(...)`، اندپوینت‌های REST + SSE Streaming، محدودکننده هم‌زمانی داخل Generator و سرویس رابط کاربری |
| `src/aaip/app/__main__.py` | اجراکننده خط فرمان `python -m aaip.app --host 0.0.0.0 --port 7860` |
| `src/aaip/app/static/index.html` | رابط کاربری کامل فارسی راست‌به‌چپ (`lang="fa" dir="rtl"`) با ۵ کلید کنترلی ابزار، کشوی تفکر عمیق، پنل مدیریت اسناد RAG و مودال افزودن متن مستقیم |
| `src/aaip/app/static/styles.css` | سامانه طراحی فارسی RTL با پوسته تاریک/روشن، فونت `Vazirmatn` (با Fallback آفلاین)، جداسازی BiDi (`dir="ltr"` روی کد و فرمول) و واکنش‌گرایی موبایل |
| `src/aaip/app/static/app.js` | کلاینت SSE بدون وابستگی خارجی، رندرر Markdown ضد-XSS (Escaping کامل HTML، مسدودسازی لینک‌های `javascript:`/`data:`، دکمه کپی کد و نشان‌های رنگی `[RAG-N]`/`[WEB-N]`) و آدرس‌های صرفاً نسبی (`/api/...`) |

---

## ۳. قرارداد رویدادهای استریم SSE (`POST /api/chat/stream`)

هر رویداد در قالب استاندارد `event: <name>\ndata: <utf8-json>\n\n` ارسال می‌شود:

1. `session` — شناسه گفتگو، عنوان، شماره نوبت، حالت اجرا، تخمین توکن کانتکست و وضعیت خلاصه‌سازی چرخشی
2. `tool_call` — آغاز (`running`) و پایان (`completed` / `error`) هر ابزار به همراه مدت‌زمان اجرا (میلی‌ثانیه) و خلاصه
3. `calculation` — خروجی دقیق ماشین‌حساب امن AST/SymPy + تقویم جلالی
4. `rag_sources` — قطعات بازیابی‌شده `[RAG-1]..[RAG-K]` با تعداد گام‌ها (`hops_executed`)، امتیاز و نام سند
5. `web_sources` — نتایج یکتاسازی‌شده `[WEB-1]..[WEB-K]` با موتورهای جستجو و لینک‌های معتبر `https://`
6. `reconciliation` — گزارش تطبیق چندمنبعی (`status`, `verdict`, `preferred_source`, تاریخ‌های RAG/وب، اختلاف‌ها و راهنمای تصمیم‌گیری)
7. `thinking` — استریم زنده بلوک تفکر عمیق فارسی برای کشوی باز/بسته‌شدنی UI (و ذخیره‌سازی جداگانه از تاریخچه پرامپت طبق قانون رسمی Qwen)
8. `answer` — استریم زنده پاسخ نهایی فارسی با ارجاع‌های مستند
9. `done` / `error` — اتمام قطعی نوبت یا گزارش شفاف خطا

---

## ۴. خلاصه دابل‌چک با مثال نقض (۵ باگ کشف، اصلاح و با تست قفل شد)

1. **باگ ۱ (`orchestrator.py` — نام ثابت اسکیما):** ایمپورت `AAIP_TOOL_SCHEMAS` به‌جای نام واقعی `AAIP_TOOLS_OPENAI_SPEC` در `src/aaip/tools/schemas.py` ← اصلاح شد.
2. **باگ ۲ (`orchestrator.py` — نوع آرگومان‌های `reconcile_facts`):** در تست یکپارچه SSE، ارسال `rag_evidence` و `web_evidence` به‌صورت `str` به‌جای `list[str]` باعث ردشدن اعتبارسنج اسکیما و دریافت `status: error` شد ← اصلاح به آرایه واقعی `list[str]` و تأیید دریافت حکم `internal_document_outdated` در استریم زنده.
3. **باگ ۳ (`orchestrator.py` — گارد ابزارهای غیرفعال در حلقه LLM):** در حالت‌های `openai_compatible` و `huggingface` اگر مدل به‌اشتباه `<tool_call>` برای ابزاری تولید کند که کاربر کلید آن را خاموش کرده، اکنون پیش از اجرا مسدود شده (`tool_disabled_by_user`) و هرگز اجرا نمی‌شود؛ همچنین در صورت رسیدن به سقف دور ابزار (`MAX_TOOL_ROUNDS`) پاسخ فارسی مناسب تولید می‌شود.
4. **باگ ۴ (`orchestrator.py` و `app.js` — فعال‌سازی دقیق تفکر و امنیت رندرر):** فعال‌سازی خودکار کشوی تفکر عمیق در حالت `auto` هنگام اجرای ابزارها (با حفظ لغو فوری در `/مستقیم`) + استفاده از Nonce یکتا در جایگزینی بلوک‌های کد و جداکننده `\r?\n\r?\n` در پارس SSE.
5. **باگ ۵ (`orchestrator.py` و `index.html` — شمارش نوبت قبلی و پرامپت نمونه):** اصلاح متن شمارش تاریخچه گفتگو به «نوبت قبلی» و هم‌راستاکردن هر ۴ کارت پرامپت نمونه UI با تست‌های خودکار سرتاسری.

### نتایج تأیید نهایی دوره ۹
- **تست‌های خودکار `pytest`:** **۱۰۷ از ۱۰۷ تست پاس** (شامل تست‌های فاز ۱ تا ۶، امنیت آپلود، استریم SSE، حذف بدون قطعه قدیمی، و حلقه ابزار LLM).
- **ممیزی JavaScript + XSS با Node.js:** پاس (`JS_SYNTAX_AND_XSS_AUDIT_OK` — مسدودسازی `<script>`، `<img onerror>` و لینک‌های `javascript:`/`data:`).
- **تست زنده روی سرور واقعی `uvicorn 0.0.0.0:7860`:** پیش‌بارگذاری خودکار ۱۱ سند فارسی پروژه (`۲۲۱ قطعه`)، پاسخ `200` روی `/` و `/api/health`، و استریم زنده ۷۲ فریم SSE با ۵ نتیجه RAG (`LIVE_SERVER_SMOKE_OK`).
- **سلامت نوت‌بوک Colab و کامپایل کل پروژه:** معتبر و بدون خطا + اسکن امنیتی پاک (`SECURITY_SCAN_OK`).
