# سند ۰۶ — فاز ۲: فراخوانی ابزار (`<tool_call>`)، پایبندی به RAG، تطبیق اطلاعات و ماشین‌حساب دقیق (دوره ۵)

این سند مستندات کامل، یافته‌های پژوهش وب، اسکیمای ۴ ابزار هسته‌ای **AAIP**، هم‌ترازی بایت‌به‌بایت با قالب رسمی `Qwen/Qwen2.5-0.5B-Instruct`، مکانیزم ضدتوهم `<tool_response>`، راهبرد جلوگیری از فراموشی فاز ۱ (Replay ~۳۰٪) و گزارش دابل‌چک دوره ۵ با مثال نقض را ثبت می‌کند.

---

## ۱. یافته‌های کلیدی پژوهش وب و بررسی رسمی `tokenizer_config.json` (دوره ۵)

پیش از طراحی و کدنویسی فاز ۲، ۳ جستجوی تخصصی در سطح وب + بررسی مستقیم فایل رسمی `Qwen/Qwen2.5-0.5B-Instruct/raw/main/tokenizer_config.json` انجام شد:

| یافته فنی / تله مستند | مرجع پژوهشی / رسمی | راه‌حل مهندسی پیاده‌شده در AAIP |
| :--- | :--- | :--- |
| **۱. قالب بومی دقیق `Qwen2.5-0.5B-Instruct` برای ابزارها:** کوئن ۲.۵ دارای توکن‌های اختصاصی `<tool_call>` (`151657`) و `</tool_call>` (`151658`) است؛ تعریف ابزارها در بخش `# Tools` داخل `system` قرار می‌گیرد و پیام‌های `role == "tool"` به‌صورت گروه‌بندی‌شده داخل `<|im_start|>user\n<tool_response>...</tool_response><|im_end|>\n` رندر می‌شوند. | رسمی `Qwen/Qwen2.5-0.5B-Instruct` (`tokenizer_config.json`) | ارتقای `render_qwen_chatml_with_spans(messages, tools=...)` در `loss_masking.py` با **تطابق ۱۰۰٪ بایت‌به‌بایت** با قالب Jinja رسمی Qwen2.5 (اثبات‌شده با تست خودکار). |
| **۲. تله توهم `<tool_response>` در آموزش SFT ابزار:** اگر توکن‌های پاسخ ابزار (`role == "tool"`) در Loss آموزش وارد شوند، مدل `0.5B` به‌جای توقف بعد از `</tool_call>`، خودش شروع به نوشتن `<tool_response>` ساختگی و پاسخ از روی آن می‌کند! | `rohithsuresh21/ToolCall`, `arXiv:2609.22194`, `sebastianraschka.com` (2026) | ماسک‌کردن **۱۰۰٪ توکن‌های `system` + `<tools>` + `user` + `role="tool"` (`<tool_response>`)** به `-100` و نظارت صرفاً روی نوبت‌های `assistant` (`<think>` + `<tool_call>` + پاسخ نهایی + `<|im_end|>`). |
| **۳. فراموشی فاجعه‌بار (Catastrophic Forgetting) در آموزش مرحله دوم `Qwen2.5-0.5B`:** آموزش پیاپی بدون Replay باعث از دست رفتن ۱۸٪ تا ۲۸٪ مهارت‌های مرحله اول می‌شود؛ در مقابل Replay ثابت ~۲۰–۳۰٪ نرخ حفظ مهارت پایه را به **≥ ۹۴–۹۵٪** می‌رساند. | `makltd123/continual-lm` و `evanghost225/continual-rl-qwen2.5-0.5b` (آزمایش‌شده دقیقاً روی `Qwen2.5-0.5B-Instruct` + LoRA) | ترکیب خودکار **~۳۰٪ داده Replay فاز ۱** (فارسی روان + تفکر عمیق، بدون تزریق `<tools>`) با داده‌های فاز ۲ فقط روی مجموعه `train` + نرخ یادگیری ملایم‌تر (`1.0e-4`) روی پایه مدل ادغام‌شده `v1`. |
| **۴. خطاهای جزئی قالب در مدل‌های سبک `0.5B` هنگام اجرا:** مدل‌های `0.5B` گاهی در اجرا نام تابع را با حروف بزرگ (`RagSearch`) یا کامای اضافه JSON تولید می‌کنند. | `khurram-uworx/Nivara #382` (2026) | پشتیبانی دوحالته در `parser.py` و `schemas.py`: حالت **`strict=True`** (سخت‌گیرانه برای پاک‌سازی دیتاست و نمره‌دهی بنچمارک) و حالت **`strict=False`** (انعطاف‌پذیر در زمان اجرای واقعی اپلیکیشن). |

---

## ۲. قرارداد دقیق ۴ ابزار هسته‌ای AAIP (`src/aaip/tools/schemas.py`)

| نام ابزار | کاربرد در معماری AAIP | پارامترهای کلیدی و محدودیت‌ها |
| :--- | :--- | :--- |
| **`rag_search`** | جستجوی عمیق ترکیبی (Dense `BGE-M3` + Sparse BM25 + Reranker) روی اسناد محلی/خصوصی | `query` (الزامی)، `top_k` (`1..20`)، `hops` (`1..3` برای چندمرحله‌ای)، `filters` (اختیاری) |
| **`web_search`** | جستجوی چندموتوره در وب زنده (Meta-Search) برای قیمت لحظه‌ای، اخبار و مستندات روز | `query` (الزامی)، `engines` (فقط از مجموعه مجاز `google/bing/duckduckgo/brave/wikipedia/searxng`)، `recency_days` (`1..3650`)، `max_results` (`1..15`) |
| **`reconcile_facts`** | تطبیق ادعا میان شواهد RAG داخلی و شواهد وب زنده برای کشف توافق یا تناقض | `claim` (الزامی)، `rag_evidence` (لیست رشته)، `web_evidence` (لیست رشته) — هر دو هم‌زمان نمی‌توانند خالی باشند |
| **`calculate`** | محاسبات دقیق عددی، مالی، درصدی، جبری و تبدیل واحد در سندباکس Python/SymPy | `expression` (الزامی)، `variables` (دیکشنری عدد متناهی بدون `bool`/`NaN`/`Inf`)، `precision` (`0..15`) |

---

## ۳. فایل‌ها و ماژول‌های ساخته‌شده در دوره ۵

1. **`src/aaip/tools/schemas.py` و `src/aaip/tools/parser.py`:**
   - تعریف اسکیمای OpenAI/Qwen2.5، اعتبارسنج `validate_tool_call` (با محافظت صریح در برابر تله `isinstance(True, int)` و `NaN/Inf`) و پارسر محافظت‌شده از بلوک‌های کد (`parse_assistant_turn`, `has_hallucinated_tool_response`).
2. **ارتقای `src/aaip/training/loss_masking.py` و `src/aaip/training/train_sft.py`:**
   - پشتیبانی کامل از `tools`، `assistant.tool_calls` (تکی و موازی) و نوبت‌های گروه‌بندی‌شده `role="tool"` (`<tool_response>`) با تطابق ۱۰۰٪ با قالب رسمی Qwen2.5 و ماسک کامل `-100` روی پاسخ‌های ابزار (حتی در برابر Prompt Injection درون `<tool_response>`!).
   - همان اسکریپت `train_sft.py` اکنون هم فاز ۱ و هم فاز ۲ را بدون تغییر معماری آموزش می‌دهد.
3. **بسته طلایی ۳۶تایی فاز ۲ (`data/seeds/phase2_tool_grounding_seeds.jsonl`):**
   - `rag_search` تک‌مرحله‌ای و چندمرحله‌ای (`hops=2`) و دوزبانه با ارجاع `[RAG-*]` (۶ مسیر).
   - **امتناع صادقانه در نبود سند (`hits: []` یا نامرتبط)** بدون توهم (۳ مسیر).
   - `web_search` با `recency_days` و انتخاب موتور جستجو + ارجاع `[WEB-*]` (۴ مسیر).
   - **تطبیق موازی `rag_search` + `web_search` ← `reconcile_facts`** شامل کشف تناقض سند قدیمی با قانون روز، تأیید هم‌خوانی، و تفکیک ظریف بازه‌ها (۵ مسیر).
   - **ارجاع محاسبات به `calculate`** (تخفیف+مالیات، سود مرکب، معادله درجه ۲، زمان آموزش، تبدیل واحد موازی) (۶ مسیر).
   - **زنجیره‌های چندابزاری و چندنوبتی** (`web_search ← calculate`، `rag_search ← calculate`، امتناع RAG و ادامه با وب در نوبت بعد) (۵ مسیر).
   - **بازیابی خودکار از خطای ابزار** (اصلاح `^` به `**` در `calculate` و جایگزینی موتور پس از Timeout) (۲ مسیر).
   - **نمونه‌های کنترل منفی بدون ابزار (No-Tool Controls):** سلام، تفاوت مفهومی، بازنویسی فارسی، مغالطه منطقی، و تله توضیح آموزشی `<tool_call>` (۵ مسیر) تا مدل «ابزارزده» نشود!
4. **پایپ‌لاین ساخت داده ضدنشت فاز ۲ (`src/aaip/data/phase2_dataset_builder.py`, `src/aaip/training/prepare_phase2_data.py`, `configs/phase2_tool_grounding.yaml`):**
   - اعتبارسنجی سخت‌گیرانه تمام `<tool_call>`ها، نرمال‌سازی `<tool_call>` درون‌متنی به ساختار یکپارچه، چک توازن تعداد پاسخ‌های `tool` با تعداد `tool_calls`، بررسی خلوص فارسی داخل `<think>`، **تفکیک `train/val` پیش از هرگونه تکرار (صفر نشت)** و ترکیب خودکار ~۳۰٪ Replay فاز ۱.
5. **بنچمارک ۲۴تایی و ارزیاب خودکار فاز ۲ (`eval/phase2_tool_grounding_benchmark.jsonl`, `src/aaip/eval/evaluate_phase2.py`):**
   - سنجش خودکار تمام معیارهای پذیرش نقشه راه: `tool_schema_validity_rate` (هدف ≥ ۹۵٪)، `tool_selection_accuracy` (هدف ≥ ۹۰٪)، `no_tool_precision_rate`، `no_hallucinated_tool_response_rate` (۱۰۰٪)، `grounding_and_refusal_rate` و حفظ روانی فارسی.

---

## ۴. دستورات اجرا

```bash
# ۱) آماده‌سازی دیتاست ضدنشت فاز ۲ + Replay ۳۰٪ فاز ۱
PYTHONPATH=src python3 -m aaip.training.prepare_phase2_data \
  --config configs/phase2_tool_grounding.yaml \
  --phase1-replay-file data/processed/phase1/train.jsonl \
  --output-dir data/processed/phase2 \
  --use-hf-tokenizer

# ۲) آموزش LoRA مرحله دوم روی پایه مدل ادغام‌شده فاز ۱ (AAIP-v1)
PYTHONPATH=src python3 -m aaip.training.train_sft \
  --config configs/phase2_tool_grounding.yaml \
  --train-file data/processed/phase2/train.jsonl \
  --val-file data/processed/phase2/val.jsonl \
  --output-dir outputs/phase2-qwen25-05b-tools-lora \
  --resume-from-checkpoint auto

# ۳) ارزیابی مقایسه‌ای فاز ۱ در برابر فاز ۲ روی بنچمارک ۲۴تایی
PYTHONPATH=src python3 -m aaip.eval.evaluate_phase2 \
  --base-model outputs/aaip-phase1-merged-bf16 \
  --adapter-dir outputs/phase2-qwen25-05b-tools-lora \
  --output-dir outputs/phase2-eval
```

---

## ۵. گزارش دابل‌چک پایان دوره ۵ با مثال نقض (۵ باگ واقعی کشف و اصلاح شد)

1. **باگ ۱ (بیش‌برآورد ۲ برابری طول توکن‌های JSON انگلیسی در `phase2_dataset_builder.py`):**
   - *مثال نقض کشف‌شده روی بسته طلایی ۳۶تایی:* تقسیم کل رشته رندرشده (شامل ~۲۶۰۰ کاراکتر JSON انگلیسی `<tools>`) بر نرخ فارسی `2.1` باعث بیش‌برآورد حدود ۷۰۰ توکن و حذف اشتباه مسیر چندمرحله‌ای `p2-rec-04` شد.
   - *اصلاح:* پیاده‌سازی برآوردگر آگاه به اسکریپت (`ascii / 3.5 + non_ascii / 2.1 + 24`) ← هر ۳۶ نمونه طلایی با صفر حذف پاس شدند.
2. **باگ ۲ (پذیرش کاذب در ارزیابی امتناع همراه با عددسازی در `evaluate_phase2.py`):**
   - *مثال نقض:* اگر مدل بنویسد «سندی یافت نشد اما احتمالاً شماره حساب 6037991845123301 است»، صرف وجود کلیدواژه «یافت نشد» باعث قبولی کاذب می‌شد.
   - *اصلاح:* افزودن نگهبان تشخیص اعداد جدید ساختگی (`>= 4` رقم غیرموجود در پرامپت) در `task_type == "refusal"` + تست رگرسیون.
3. **باگ ۳ (پذیرش کاذب فراخوانی شات‌گانی ابزارهای اضافه در `evaluate_phase2.py`):**
   - *مثال نقض:* با شرط `.issubset()` اگر مدل روی سوال قیمت طلا هم `web_search` و هم بی‌دلیل `calculate` را صدا می‌زد، قبول می‌شد!
   - *اصلاح:* تغییر شرط به برابری دقیق مجموعه ابزارهای معتبر (`valid_called_set == set(expected_tools)`) + تست رگرسیون.
4. **باگ ۴ (رد اشتباه `<tool_call>` درون‌متنی هنگام چک جفت‌بودن `tool` در `phase2_dataset_builder.py`):**
   - *مثال نقض:* داده‌ای که `<tool_call>` معتبر را داخل `assistant.content` (به‌جای فیلد جداگانه `tool_calls`) و پشت سر آن `role="tool"` داشت، به اشتباه `orphan_tool_response` تشخیص داده می‌شد.
   - *اصلاح:* نرمال‌سازی خودکار `<tool_call>` معتبر درون‌متنی به ساختار استاندارد `tool_calls` + تست رگرسیون.
5. **باگ ۵ (پذیرش `NaN`/`Inf` در متغیرهای عددی ابزار `calculate` در `schemas.py`):**
   - *مثال نقض:* `isinstance(float("nan"), float)` در پایتون `True` است درحالی‌که JSON و SymPy را خراب می‌کند.
   - *اصلاح:* افزودن `math.isfinite()` به `_is_strict_number()` + تست رگرسیون.

- **نتیجه نهایی آزمون‌های دوره ۵:** **۴۱ از ۴۱ تست `pytest` پاس شد**، ساخت دیتاست فاز ۲ با صفر نشت و ~۲۸٪ Replay فاز ۱ تأیید شد، کامپایل کامل بدون خطا انجام شد و اسکن امنیتی پاک بود.
