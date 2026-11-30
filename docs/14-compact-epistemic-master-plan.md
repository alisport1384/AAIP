# ممیزی فنی و نقشه راه ساخت سرتاسری معماری کم‌حجم معرفتی-دیالکتیکی (AAIP v2 — Epistemic Core + Adversarial-DoRA + Binary Discovery)

**تاریخ تدوین و ممیزی:** ۲۰۲۶-۱۱-۲۹  
**مبنا:** بررسی مهندسی سند `QWEN_ULTIMATE_END_TO_END_MASTER_GUIDE.md` در تطبیق کامل با مدل تاییدشده فعلی پروژه (`AAIP-Qwen2.5-0.5B-v1` — قبولی ۶/۶)، اولویت مطلق **حجم کم**، **خصوصی‌سازی ۱۰۰٪ (Private HF)**، و اجرای عملی روی **Colab T4 رایگان (15GB VRAM)** و **Hugging Face Free Tier**.

---

## ۱. نتیجه ممیزی فنی و ۵ مثال نقض حیاتی (بر پایه سرچ وب ۲۰۲۶ و تجربه واقعی T4)

معماری ۷ ماژوله ارائه‌شده در سند مرجع (قانون `Harness-First`، یکپارچه‌سازی آموزش هسته برای جلوگیری از فراموشی فاجعه‌بار، تقطیر پرامپت، آداپتور فوق‌سبک `Adversarial-DoRA`، تطبیق قطعی `<v_quote>`، داور جابه‌جاشده `Swap-Averaged Arbiter` و جداسازی فیزیکی ابزار نوشتن `kb_commit_discovery`) **از نظر مهندسی کاملاً اصولی و ضد-انحراف است**.

با این حال، پیش از شروع کدنویسی، **۵ دام اجرایی واقعی** با سرچ ۲۰۲۶ و مقایسه با محدودیت‌های سخت‌افزاری واقعی شما (T4 رایگان ۱۵ گیگابایت، HF Free Private Space و تمرکز بر حجم کم) شناسایی و راه‌حل دقیق آن‌ها در نقشه ساخت گنجانده شد:

| # | دام کشف‌شده در سند مرجع | علت فنی (با شواهد واقعی ۲۰۲۶) | راه‌حل مهندسی‌شده در نقشه ساخت AAIP |
| :-: | :--- | :--- | :--- |
| **۱** | اجرای مستقیم `Bubblewrap (bwrap)` داخل Docker / HF Spaces | کانتینرهای عادی Docker و HF Spaces به‌طور پیش‌فرض `CLONE_NEWUSER` را با پروفایل `seccomp/AppArmor` مسدود می‌کنند و `bwrap` با خطای `No permissions to create new namespace` کرش می‌کند. | ساخت **سندباکس دولایه (`sandbox_bash.py`)**: لایه ۱ = `bwrap` بومی (۸۸ KB) روی لینوکس/VPS؛ لایه ۲ = فالبک خودکار ایزوله در Docker/HF با `env` پاک‌شده، `rlimit` (512MB RAM / 64 PID / 20MB FSIZE)، قطع شبکه در سطح Python/command و حفظ ابزار `SymPy calculate`. |
| **۲** | آموزش `Qwen3-8B` با `max_length=8192` و `bf16` + استقرار `vLLM` | روی Colab T4 رایگان (۱۵ GB، بدون `bf16` بومی)، حتی لود وزن‌های `8B` (~۱۶ GB) فوراً OOM می‌شود و در طول `8192` تانسور logits به ۵ GB می‌رسد. همچنین فضای رایگان HF Space فقط CPU دارد (بدون GPU و بدون Docker-in-Docker برای `SearXNG`). | تداوم مستقیم روی پایه کم‌حجم تاییدشده **`AAIP-Qwen2.5-0.5B-v1`** (یا در صورت تمایل `1.5B/1.7B`) با سقف امن `max_length=2560`، `fp32+fp16 AMP`، `batch=1`، `expandable_segments:True`. روی `0.5B`: هسته ادغام‌شده = **۰ مگابایت افزایش حجم** (~۳۸۰–۵۳۰ MB در GGUF) و آداپتور `Adversarial-DoRA r=8` = **فقط ۲.۵ تا ۶.۵ مگابایت**! |
| **۳** | نیاز به کانتینر مجزای `SearXNG` + کرومیوم `Crawl4AI` (~۴۰۰ MB) | در محیط‌های تک‌کانتینره (Colab و HF Space)، امکان اجرای Docker-in-Docker برای `SearXNG` وجود ندارد و نصب مرورگر Chromium حجم و رم را به‌شدت بالا می‌برد. | معماری **دومسیره (`search_gateway.py` + `reader_gateway.py`)**: مسیر اصلی = اتصال به `SEARXNG_URL` در صورت وجود؛ مسیر پیش‌فرض صفر-داکر = اتصال مستقیم به APIهای رایگان هر ۶ گروه (`arXiv`، `PubMed`، `OpenAlex/Crossref`، `GitHub/StackExchange`، `DuckDuckGo/Wikipedia`) + استخراج Fit-Markdown با فیلتر `BM25` + `pypdf` بدون نیاز به Chromium + سد SSRF موجود در AAIP. |
| **۴** | اندازه ۱۰,۵۰۰ سطر × ۲ ایپاک + DPO روی سهمیه رایگان روزانه T4 | با تجربه واقعی فاز ۱ روی T4 (۸۴۷ گام ≈ ۹۰ دقیقه)، دیتاست ۱۰,۵۰۰ سطری با طول زیاد نیاز به چندین روز سهمیه Colab دارد و حافظه دو مدل در DPO معمولی موجب OOM می‌شود. | فشرده‌سازی باکیفیت دیتاست هسته به **۳,۵۰۰ تا ۴,۵۰۰ نمونه پرتراکم و پالایش‌شده** (پوشش دقیق هر ۸ سبد مهارتی + ۲۵–۳۰٪ Replay فارسی از `AAIP_Phase1/data/train.jsonl`) با طول ≤ ۲۵۶۰ توکن ← آموزش ۲ ایپاک در **۱ نشست T4 (~۶۰–۷۵ دقیقه)** با ذخیره هر ۴۰ گام در Drive + اجرای `On-Policy DPO` با `ref_model=None` (بدون مصرف VRAM اضافی!). |
| **۵** | حجم مدل `BAAI/bge-m3` در حالت FP32/FP16 (~۲.۲ تا ۱.۱۴ GB) | در HF Space رایگان یا استقرار کم‌حجم، بارگذاری نسخه FP32 رم زیادی می‌گیرد. | استفاده از نسخه **ONNX INT8 `bge-m3` (~۵۶۸ MB با دقت کسینوسی ۰.۹۹۱)** به‌عنوان حالت استاندارد + حالت **فوق‌سبک ۰ مگابایتی (BM25 + TF-IDF ترکیبی موجود در AAIP)** برای تست سریع و محیط‌های با رم محدود + ذخیره بردارها به شکل `float16` در `LanceDB`. |

---

## ۲. بودجه دقیق «حداقل حجم» در معماری نهایی AAIP (روی پایه `0.5B`)

| لایه | حجم روی دیسک / رم | توضیح |
| :--- | :---: | :--- |
| **هسته `AAIP-Epistemic-Core`** (ذوب‌شده روی `AAIP-v1` تاییدشده) | **۰ مگابایت اضافه** (`~380 MB` در `Q4_K_M` / `~530 MB` در `Q8_0`) | آموزش `DoRA/LoRA r=16` + صیقل `On-Policy DPO` + ادغام `fp32` + کوانتایز مجدد GGUF |
| **آداپتور چالشگر و دو آینه (`Adversarial-DoRA r=8`)** | **~۲.۵ MB** (`q/k/v/o`) یا **~۶.۵ MB** (`all-linear`) | بدون Merge؛ بارگذاری آنی روی هسته منجمد برای مود مخالف و نبرد آینه‌ای |
| **سندباکس آفلاین `bash`** | **۸۸ KB** (`bwrap`) / **۰ MB ایمیج** | بدون Docker؛ رم اجرایی ~۷.۷ MB + فالبک امن داخل کانتینر |
| **موتور جستجوی ۶گروهه + خواننده `BM25`** | **< ۵ MB کد** (بدون Chromium و بدون Docker اجباری) | `SearXNG` اختیاری + ۶ موتور رایگان مستقیم + کش `SQLite` + سد SSRF |
| **مخزن خصوصی دیالکتیکی HF (`LanceDB float16`)** | **< ۴.۵ MB به ازای هر ۱,۰۰۰ کشف اثبات‌شده** | `catalog.json` در RAM + `cards.lance` فشرده + `CommitScheduler` (کاملاً `Private`) |
| **امبدینگ `bge-m3` (اختیاری سه-در-یک)** | **~۵۶۸ MB (ONNX INT8)** یا **۰ MB (حالت BM25 سبک)** | حذف کامل مدل دوم Reranker (صرفه‌جویی ۲.۲ GB) |

---

## ۳. نقشه راه ترتیبی ۱۰ فازه (Zero-Drift — دقیقاً مطابق الگوی سند مرجع)

> **مزیت کلیدی زمان‌بندی:** **فازهای ۰ تا ۵ هیچ نیازی به GPU ندارند** و تماماً در محیط همین ورک‌اسپیس ساخته، با تست واحد ممیزی و روی GitHub پوش می‌شوند؛ بنابراین بلافاصله پس از باز شدن سهمیه Colab T4، مستقیماً وارد فاز ۶ می‌شویم!

### بخش اول: زیرساخت و قراردادهای قفل‌شده (`Harness-First` — بدون نیاز به GPU)

- **فاز ۰ — فریز کردن قرارداد ۶+۱ ابزار JSON و ساخت بنچمارک طلایی ۲۵۰ تستی:**
  - ایجاد `configs/tool_contracts.json` با اسکیمای قفل‌شده ۶ ابزار عمومی (`kb_list_categories`, `kb_query`, `web_search`, `read_webpage`, `bash`, `ask_user`) + ۱ ابزار قفل‌شده انحصاری (`kb_commit_discovery`).
  - ساخت `eval/golden_eval_250.jsonl` (۵ دسته × ۵۰ تست: پیش‌فرض غلط، پیش‌فرض درست قابل بهینه‌سازی، مسیریابی ۶ موتور + `bash`، دستورات ساده اجرایی ضدپرحرفی، و موضوعات علمی/مهندسی چالش‌برانگیز) + قفل SHA-256 در `eval/golden_eval_250.sha256`.
  - **گیت خروج:** تمام تست‌های اعتبارسنجی اسکیما و عدم همپوشانی train/eval پاس شوند.

- **فاز ۱ — سندباکس آفلاین فوق‌سبک `bash` (`src/aaip/tools/sandbox_bash.py`):**
  - پیاده‌سازی اجرای `bwrap` (`--unshare-all --clearenv --ro-bind /usr --tmpfs /workspace --die-with-parent`) + محدودیت‌های `RLIMIT_AS=512MB`, `RLIMIT_NPROC=64`, `RLIMIT_FSIZE=20MB`, `stdin=DEVNULL`, تایم‌اوت ۱۵ ثانیه + برش امن خروجی (۴۰۰۰ کاراکتر stdout / ۲۰۰۰ stderr).
  - تشخیص خودکار محدودیت `CLONE_NEWUSER` در Docker/HF Spaces و سوئیچ امن به لایه ایزوله‌سازی فرآیندی (`clearenv` + `rlimit` + قطع شبکه).
  - **گیت خروج:** تست نفوذ کامل (`python3 -c`, `env` خالی، مسدودی `curl`/شبکه، `EOF` روی `python3` تعاملی، و ضد Fork-Bomb).

- **فاز ۲ — متاموتور جستجوی ۶گروهه (`SearXNG` + API رایگان) و خواننده تمیز `BM25` + PDF:**
  - ارتقای `src/aaip/web/` به `search_gateway.py` با پشتیبانی دقیق هر ۶ گروه `engine_group` (`general_web`, `arxiv`, `pubmed`, `scholar`, `code`, `news_wiki`)، کش `SQLite` با TTL هوشمند، مدارقطع‌کن ۴ ثانیه‌ای، و اعمال `site:` منحصراً روی `general_web`.
  - ارتقای خواننده صفحات (`reader_gateway.py`) با فیلتر `BM25` روی `focus_query`، استخراج PDF برای مقالات `arXiv`، سقف ۶,۰۰۰ کاراکتر، سد SSRF (بستن `127.0.0.0/8`, `10/8`, `172.16/12`, `192.168/16`, `169.254/16`, `::1`) و قرنطینه `<untrusted_web_content source_id="S..." url="...">`.
  - **گیت خروج:** تست هر ۶ گروه جستجو، تست PDF `arXiv` و مسدودسازی قطعی `http://127.0.0.1:8080`.

- **فاز ۳ — زیرساخت مخزن خصوصی دیالکتیکی HF (`src/aaip/vault/`):**
  - پیاده‌سازی `DialecticalVault` با `catalog.json` مقیم RAM (`kb_list_categories` آنی)، جدول `LanceDB` با بردار `float16` + شاخص `BM25` (`kb_query`)، پشتیبانی از `BAAI/bge-m3` INT8/FP16 و فالبک فوق‌سبک ۰ مگابایتی.
  - پیاده‌سازی صف تک‌نویسنده (`asyncio.Queue`) + `CommitScheduler` (آپلود دسته‌ای هر ۱۰ دقیقه به ریپوی **Private** هاگینگ‌فیس).
  - جداسازی فیزیکی در سطح کد: `READ_ONLY_TOOLS` در برابر `ARBITER_COMMIT_TOOLS`.
  - **گیت خروج:** درج/بازیابی/حذف آزمایشی ۱ کارت با تأخیر زیر ۳۰ms و تست مسدودیت فیزیکی نوشتن در چت عادی.

- **فاز ۴ — ماشین وضعیت تداوم نوبت (`Stop / Play` SSE) و ۴ گارد ضدباگ خانواده Qwen:**
  - ارتقای `src/aaip/app/orchestrator.py`، `server.py` و `static/app.js` با دکمه `Stop/Play` مبتنی بر `AbortController`، حلقه `MAX_STEPS=15`، اجرای موازی ابزارها با `asyncio.gather`، و نصب دقیق **هر ۴ گارد**:
    1. ضد توقف خالی بعد از `</think>` (تا ۲ تلاش مجدد)
    2. تزریق `<tool_response>{"status": "stopped_by_user"}</tool_response>` در `asyncio.CancelledError`
    3. بازیابی از برش JSON آرگومان ابزار بدون کرش
    4. فشرده‌سازی تاریخچه میانی پس از گام ۸
  - ثبت امتیاز خط پایه (Baseline) روی `golden_eval_250.jsonl`.
  - **گیت خروج:** تست فشردن `Stop` وسط اجرای ابزار + ادامه مکالمه بدون شکستن قالب ChatML.

---

### بخش دوم: مهندسی داده و آموزش یکپارچه بدون افزایش حجم (فاز ۵ بدون GPU ← فاز ۶ و ۷ روی Colab T4)

- **فاز ۵ — مهندسی دیتاست ترکیبی واحد هسته + تقطیر پرامپت (`Prompt Distillation`):**
  - ساخت پایپ‌لاین `src/aaip/data/epistemic_dataset_builder.py` پوشش‌دهنده تمام **۸ سبد مهارتی** (از ۵۸ منبع معتبر سند مرجع + ترکیب ۲۵–۳۰٪ Replay فارسی از `AAIP_Phase1/data/train.jsonl` روی Drive):
    1. پیش‌فرض غلط ← رد محترمانه مستدل + پاسخ درست (`FalseQA`, `TruthfulQA`, `FreshQA`)
    2. پیش‌فرض درست ← پذیرش + جراحی ضعف‌ها + روش بهینه‌تر (`HelpSteer3` با `Role-Flipping`, `UltraFeedback Critique`, `Shepherd`)
    3. جستجوی بهینه ۶موتوره + خواندن صفحه + مقاومت برابر Prompt Injection (`WebLeaper`, `MiroVerse`, `WebShaper`, `ZeroSearch`, `S1-DeepResearch`)
    4. `bash` آفلاین و اثبات ریاضی/کدی (`OpenThoughts-Agent`, `openswe-success-sft-v1`)
    5. پایداری چندگامی + `ask_user` (`Toucan-1.5M`, `agentic-think-v1`, `ToolMind/When2Call`)
    6. بازیابی وفادارانه از کارت‌های دیالکتیکی و هشدار `educational_refutation_map` (`ChatQA`, `rag-dataset-12000`)
    7. داوری بی‌طرف و تولید JSON تمیز `kb_commit_discovery` (`changemyview`, `WhoFlips`, `reddit-logic`)
    8. گارد مرزی و Replay فارسی/عمومی ضدپرحرفی (`AAIP_Phase1`, `PersianSyntheticQA`, `Hermes`, `xLAM`)
  - **تقطیر پرامپت:** حذف کامل دستورالعمل رفتاری از `system` در گام آخر ساخت دیتاست (حفظ صرفاً لیست `<tools>`) تا رفتار معرفتی در وزن مدل حک شود.
  - **گیت خروج:** ممیزی خودکار ۱۰۰٪ سطرها (صفر تگ شکسته، ≥۵۵٪ فارسی روان، ≤۲۵۶۰ توکن، صفر همپوشانی با `golden_eval_250.jsonl`).

- **فاز ۶ — آموزش یک‌جای `AAIP-Epistemic-Core` (`DoRA r=16`) + `On-Policy DPO` + ادغام با ۰ مگابایت افزایش حجم (روی Colab T4):**
  - آموزش یکپارچه روی پایه تاییدشده **`AAIP-v1`** با `use_dora=True` (با فالبک خودکار LoRA)، ماسک `-100` روی `<tool_response>`، ذخیره چک‌پوینت هر ۴۰ گام در Google Drive.
  - صیقل ۱ ایپاک **`On-Policy DPO`** (`1,000–1,500` جفت ضدبله‌قربان‌گویی، نقد کامل، سرچ پربازده و ضدپرحرفی) با `ref_model=None` و `lr=5e-6`.
  - ادغام `fp32` (`merge_and_unload()`) + خروجی `fp16/bf16` + کوانتایز مجدد به `GGUF (Q8_0 / Q4_K_M)` = **دقیقاً ۰ مگابایت افزایش حجم** + آپلود **کاملاً Private**.
  - **گیت خروج روی `golden_eval_250.jsonl`:** رد پیش‌فرض غلط، نقد+بهینه‌سازی، دقت موتور و JSON ابزارها، و نشت لحن انتقادی `< 0.5%` ← **فریز کردن (Read-Only) `AAIP-Epistemic-Core`**.

- **فاز ۷ — آموزش آداپتور فوق‌سبک `Adversarial-DoRA (r=8)` (~۲.۵ تا ۶.۵ مگابایت روی `0.5B`) روی هسته منجمد (Colab T4):**
  - ساخت دیتاست `2,500` سطری SFT + `500` جفت DPO: مود مخالف مستند با دروازه کفایت جستجو (`changemyview delta==1`, `HiTZ`, `reddit-logic`, نسخه فیلترشده `devils-advocate-sft`) + نبرد آینه‌ای زیر ۲۵۰ کلمه با `<quote source_id="...">` زبان اصلی (`deep-argmap`, `deepa2`, `Kialo`, `OpenDebateEvidence`).
  - آموزش `DoRA r=8, alpha=16` روی هسته منجمد **بدون Merge** + ذخیره جداگانه در Drive و ریپوی Private هاگینگ‌فیس.

---

### بخش سوم: سامانه کشف دوتایی و قفل‌گشایی حافظه خصوصی ابری

- **فاز ۸ — ارکستریتور ۶ مرحله‌ای «سامانه کشف دوتایی» در حالت آزمایشی (`ENABLE_HF_VAULT_COMMIT=False`):**
  - پیاده‌سازی `src/aaip/discovery/orchestrator.py`:
    1. چک میان‌بر کش (`score > 0.85` و `valid_until > now()`)
    2. نبرد نامتقارن آینه ۱ (آماری/تجربی) در برابر آینه ۲ (علّی/مرزی + `bash`) با آداپتور `Adversarial-DoRA`
    3. تطبیق‌گر قطعی پایتون (`<quote>` ← `<v_quote>` یا `<u_quote>` با فاصله ویرایشی `< 0.05`)
    4. داور جابه‌جاشده بدون سوگیری ترتیب (`Swap-Averaged Arbiter`) روی هسته منجمد + شروط توقف (تکرار برداری `> 0.82` یا سقف ۴ دور)
    5. فیلتر ارزش معرفتی (حذف مباحث سلیقه‌ای `unverifiable_subjective`) + استانداردسازی دسته
    6. تولید JSON کارت دیالکتیکی شامل `winning_conclusion`، `verified_evidence` و `educational_refutation_map`
  - **گیت خروج:** ۲۰ مناظره آزمایشی ← **۰.۰٪** عبور نقل‌قول جعلی + فیلتر **۱۰۰٪** سوالات سلیقه‌ای.

- **فاز ۹ — قفل‌گشایی نهایی `kb_commit_discovery` روی ریپوی Private هاگینگ‌فیس و تحویل نهایی:**
  - فعال‌سازی `ENABLE_HF_VAULT_COMMIT = True` منحصراً در گام ۶ کشف دوتایی.
  - اجرای **تست الف (۰٪ نفوذ چت عادی و مود مخالف به مخزن HF حتی با Prompt Injection)** و **تست ب (ذخیره کشف دوتایی و بازیابی خودکار آن همراه با هشدار `educational_refutation_map` در یک چت عادی جدید)**.
  - استقرار نهایی **۱۰۰٪ Private** (مدل هسته + آداپتور `Adversarial-DoRA` + مخزن `binary-discovery-vault` + اپلیکیشن Private Space).
