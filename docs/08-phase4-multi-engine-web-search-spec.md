# سند ۰۸ — مشخصات فنی فاز ۴: لایه جستجوی چندموتوره در وب (Multi-Engine Meta-Search)

این سند نتایج پژوهش وب ۲۰۲۵–۲۰۲۶، معماری ماژول‌های `src/aaip/web/`، سامانه دفاعی ضدحمله **SSRF**، استخراج تمیز متن فارسی صفحات وب، قرارداد دقیق اتصال به ابزار `web_search` فاز ۲، و نتایج دابل‌چک با مثال نقض در **دوره ۷** را ثبت می‌کند.

---

## ۱. یافته‌های پژوهش وب (پیش از کدنویسی)

پیش از طراحی و پیاده‌سازی فاز ۴، سه محور کلیدی در منابع فنی ۲۰۲۵–۲۰۲۶ بررسی شد:

1. **موتورهای جستجو و دام‌های Rate-Limit (`cloro.dev`، `dev.to/cloro`، `starlog.is`، `earezki.com`، `glama.ai`):**
   - کتابخانه غیررسمی `duckduckgo-search` در سال ۲۰۲۶ به نام **`ddgs`** تغییر یافته و از آنجا که نشست `httpx` داخلی آن Thread-Safe نیست، در اجرای ناهمگام (`asyncio.to_thread`) باید برای هر فراخوانی یک نمونه تازه (`DDGS()`) ساخت.
   - DuckDuckGo و SearXNG در برابر درخواست‌های پرتکرار کد وضعیت **HTTP `202`** یا **`429`** یا لیست خالی برمی‌گردانند؛ هر سه حالت باید به عنوان شکست قابل مدیریت موتور (`rate_limited` / `empty`) تلقی شوند و هرگز کل جستجو را متوقف نکنند.
   - ترکیب **موتورهای بدون کلید (رایگان و آماده اجرا روی محیط‌های آنلاین مانند Colab/Spaces)** — شامل **Wikipedia MediaWiki API** (تشخیص خودکار فارسی `fa.wikipedia.org` و انگلیسی `en.wikipedia.org`) و **DuckDuckGo** — در کنار موتورهای کلیددار/خصوصی (**SearXNG**، **Brave**، **Google CSE**، **Bing**) با **Fallback خودکار** پایدارترین معماری ۱۰۰٪ آنلاین است.
2. **یکسان‌سازی لینک (Canonical URL Dedup) و امنیت SSRF (`WebNexus`، `singhajit.com`، `link-canonical`، `techinterview.org`):**
   - پارامترهای ردیابی (`utm_*`، `fbclid`، `gclid`، `msclkid`، `dclid`، `mc_*`، `ref`، `source`، `_ga`، `igshid`، `si`، `phpsessid`)، Fragment (`#...`) و پورت‌های پیش‌فرض (`:80` / `:443`) باید حذف و پارامترهای معنایی (`v`، `id`، `q`) به صورت مرتب‌شده حفظ شوند.
   - هرگونه واکشی مستقیم صفحات وب توسط یک ایجنت هوش مصنوعی در معرض **حمله SSRF** (دسترسی به `127.0.0.1`، شبکه خصوصی RFC-1918، متادیتای ابری `169.254.169.254` یا ریدایرکت باز به آی‌پی خصوصی) است؛ بنابراین بررسی SSRF باید هم **پیش از درخواست اول** و هم **روی هر گام Redirect (`follow_redirects=False`)** همراه با سقف حجم دریافتی (`1 MiB`) اجرا شود.
3. **استخراج تمیز متن صفحات و دفاع در برابر Prompt Injection وب (`trafilatura`، `scrapfly.io`):**
   - متن صفحات وب باید از منو/تبلیغات/اسکریپت (`nav`, `header`, `footer`, `script`, `style`, `aside`, `form`, `svg`) پاک‌سازی شود، تاریخ انتشار (`JSON-LD datePublished`، `article:published_time`، `<time datetime>`) استخراج گردد، و تمامی عنوان‌ها و متن‌های استخراج‌شده از فیلتر **خنثی‌سازی Prompt Injection** (`sanitize_rag_chunk_text` از فاز ۳) عبور کنند.

---

## ۲. معماری ماژول‌های پیاده‌سازی‌شده (`src/aaip/web/`)

| فایل | وظیفه و قابلیت‌های کلیدی |
| :--- | :--- |
| `src/aaip/web/url_utils.py` | یکسان‌سازی RFC-3986 (`canonicalize_url`)، کلید حذف تکراری بین‌موتوری (`dedup_url_key`)، امتیازدهی شفاف اعتبار دامنه (`score_domain_credibility` با پوشش دامنه‌های رسمی و دانشگاهی `.gov.ir`، `.ac.ir`، `cbi.ir`، `amar.org.ir`، `wikipedia.org`، `arxiv.org`) و نگهبان سخت‌گیرانه **SSRF** (`validate_ssrf_url`) با مسدودسازی پروتکل‌های ناامن، اعتبارنامه درون URL، آی‌پی‌های خصوصی/Loopback/متادیتا، IPv4-mapped IPv6 (`::ffff:127.0.0.1`) و آی‌پی‌های مبهم عددی/هگز/اکتال (`2130706433`، `0x7f000001`، `0177.0.0.1`، `127.1`) |
| `src/aaip/web/extractor.py` | واکشی ایمن (`fetch_and_extract_page`) با حلقه دستی Redirect (راستی‌آزمایی SSRF در هر هاپ)، سقف استریم ۱ مگابایت، کنترل `Content-Type`، استخراج متن اصلی (`trafilatura` اختیاری + پارسر استاندارد بدون وابستگی `_CleanArticleHTMLParser`)، استخراج تاریخ ISO-8601 از متاتگ و JSON-LD، نرمال‌سازی فارسی و گارد Prompt Injection (چه خام `<\|im_start\|>` و چه HTML-escaped `&lt;\|im_start\|&gt;`) |
| `src/aaip/web/adapters.py` | پروتکل پلاگینی `SearchEngineAdapter` برای هر **۶ موتور رسمی قرارداد فاز ۲**: `WikipediaAdapter` (بدون کلید، خودکار `fa`/`en`)، `DuckDuckGoAdapter` (بدون کلید، `ddgs` / `duckduckgo_search` + پشتیبان HTML-lite با بازکردن ریدایرکت `/l/?uddg=`)، `SearXNGAdapter` (`SEARXNG_URL`)، `BraveSearchAdapter` (`BRAVE_API_KEY`)، `GoogleCSEAdapter` (`GOOGLE_API_KEY` + `GOOGLE_CSE_ID`) و `BingSearchAdapter` (`BING_API_KEY`) |
| `src/aaip/web/meta_search.py` | هسته **`MultiEngineMetaSearch`**: اجرای موازی `asyncio.gather(..., return_exceptions=True)` با `Timeout` مستقل برای هر موتور، گزارش دقیق وضعیت هر موتور (`ok` / `timeout` / `rate_limited` / `unconfigured` / `empty` / `error`)، Fallback خودکار به موتورهای آزاد هنگام نبود کلید API، حذف تکراری بین‌موتوری با ارتقای خودکار `http → https`، رتبه‌بندی با **RRF (`k=60`) + پاداش اجماع چندموتوره + اعتبار دامنه**، و خروجی دقیق قرارداد `web_search` فاز ۲ (`[WEB-1]`, `[WEB-2]`, ...) |
| `src/aaip/web/web_cli.py` | ابزار خط فرمان (`search`) برای اجرای فوری جستجوی چندموتوره با خروجی JSON استاندارد ابزار `web_search` |

---

## ۳. راهنمای اجرا (۱۰۰٪ آنلاین و قابل اجرا در Colab / Kaggle / سرور ابری)

```bash
# جستجوی فارسی بدون نیاز به هیچ کلید API (ویکی‌پدیای فارسی + داک‌داک‌گو)
PYTHONPATH=src python3 -m aaip.web.web_cli search \
  --query "زبان برنامه‌نویسی پایتون" \
  --engines wikipedia duckduckgo \
  --max-results 4

# فعال‌سازی موتورهای بیشتر در صورت تنظیم متغیرهای محیطی (مثلاً در Colab/HF Spaces Secrets)
# SEARXNG_URL, BRAVE_API_KEY, GOOGLE_API_KEY, GOOGLE_CSE_ID, BING_API_KEY
PYTHONPATH=src python3 -m aaip.web.web_cli search \
  --query "Python 3.14 release notes" \
  --recency-days 30 \
  --max-results 5
```

---

## ۴. دابل‌چک با مثال نقض (دوره ۷ — ۴ باگ واقعی کشف و اصلاح شد)

پس از اجرای مجموعه تست‌های خصمانه (Adversarial Counterexamples) در `tests/test_phase4_meta_search.py`، **۴ باگ واقعی و حساس** کشف، اصلاح و با تست رگرسیون دائمی قفل شدند:

| # | مثال نقض / باگ کشف‌شده | علت ریشه‌ای | راه‌حل اعمال‌شده و تست رگرسیون |
| :--- | :--- | :--- | :--- |
| ۱ | **باگ امنیتی حیاتی (`url_utils.py`):** آی‌پی‌های مستقیم مانند `http://127.0.0.1/admin` و `http://169.254.169.254/latest/meta-data/` از نگهبان SSRF عبور می‌کردند! | کلاس `SSRFBlockedError` از `ValueError` ارث‌بری داشت و بلوک `except ValueError:` خطای `SSRFBlockedError` ناشی از `_check_ip_address_safe()` را بی‌صدا می‌بلعید! | جداسازی کامل پارس IP از بررسی امنیتی: ابتدا صرفاً `ipaddress.ip_address(host)` بررسی و سپس `_check_ip_address_safe()` **خارج از `try/except ValueError`** فراخوانی شد (تست ۲۲ سناریوی SSRF + تست ریدایرکت باز `302 → 169.254.169.254`). |
| ۲ | **باگ امنیتی تکمیلی (`url_utils.py`):** آی‌پی‌های مبهم POSIX اکتال (`http://0177.0.0.1/`) و کوتاه‌شده (`http://127.1/`) در بررسی ساده رشته شناسایی نمی‌شدند. | تنها `isdigit()` و `0x` بررسی می‌شد. | افزودن پارس POSIX از طریق `socket.inet_aton(host)` و عبور آدرس ۴بایتی حاصل از `_check_ip_address_safe()` که تمام فرم‌های ده‌دهی، هگز، اکتال و کوتاه را مسدود می‌کند. |
| ۳ | **باگ پارسر تاریخ (`extractor.py` و `adapters.py`):** تاریخ‌های استاندارد ISO-8601 مانند `"2026-10-15T08:30:00Z"` در JSON-LD و پاسخ API استخراج نمی‌شدند (`None`). | در Regex `\b(\d{4}-\d{2}-\d{2})\b` بین رقم `5` و حرف `T` مرز کلمه `\b` وجود ندارد! | اصلاح Regex به `(?<!\d)(\d{4}-\d{2}-\d{2})(?!\d)` در هر دو ماژول و تأیید با تست JSON-LD و تست زنده ویکی‌پدیا (`published_at: "2026-11-28"`). |
| ۴ | **باگ گارد تزریق درون HTML (`extractor.py`):** کاراکترهای `<\|im_start\|>` و تگ خام `<tool_call>` درون HTML یا شکسته می‌شدند (`< \|im_start\|>`) یا پرچم `injection_sanitized` را `False` می‌گذاشتند. | `handle_data` به هر قطعه یک فاصله اضافه می‌کرد و تگ خام `<tool_call>` بدون ثبت پرچم حذف می‌شد. | حفظ پیوستگی قطعات متنی در `handle_data`، ردیابی صریح `saw_control_tag` برای `<tool_call>`/`<tool_response>` و تست هر دو حالت خام و HTML-escaped (`&lt;\|im_start\|&gt;`). |

- **نتیجه ممیزی دوره ۷:** ✅ **۷۳ از ۷۳ تست خودکار `pytest`** (شامل ۲۲ تست حمله SSRF، تست ریدایرکت به متادیتای ابری، تست Timeout موازی، تست اجماع چندموتوره و Fallback خودکار) + تست زنده ویکی‌پدیای فارسی (`web_cli`) + `compileall` + اسکن امنیتی با موفقیت کامل پاس شدند.
