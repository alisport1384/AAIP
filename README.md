# AAIP — دستیار هوشمند فارسی‌زبان مبتنی بر `Qwen2.5-0.5B-Instruct`

پروژه **AAIP** یک اپلیکیشن و پایپ‌لاین کامل برای **فاین‌تیون (Fine-Tuning)**، **تفکر عمیق (Deep Thinking)**، **RAG عمیق فارسی**، **جستجوی چندموتوره در وب**، **تطبیق اطلاعات (Information Reconciliation)** و **محاسبات دقیق** بر پایه مدل سبک و متن‌باز `Qwen/Qwen2.5-0.5B-Instruct` (نسخه `fp16`/`bf16`) است.

---

## اولویت فعلی پروژه

> **فاز ۱ (اولویت اول):** ارتقای چشمگیر **روان‌صحبت‌کردن و درک عمیق زبان فارسی** + **قابلیت تفکر عمیق (`<think>...</think>`)** + **حفظ تداوم گفتگوی چندنوبتی** از طریق فاین‌تیون LoRA آنلاین (بدون نیاز به سرور خصوصی) و خروجی نهایی در فرمت `bf16`/`fp16`.

---

## فهرست مستندات (`docs/`)

تمام درخواست‌ها، تحلیل‌های اولیه، نقشه راه دقیق، مشخصات فنی هر فاز و گزارش چرخه‌های کاری همراه با دابل‌چک مثال نقض در پوشه `docs/` نگهداری می‌شوند:

| فایل | محتوا |
| :--- | :--- |
| [`docs/00-requirements-and-rules.md`](docs/00-requirements-and-rules.md) | تمام درخواست‌های پروژه، اولویت‌ها و دو دستورالعمل دائمی کار |
| [`docs/01-initial-research-and-training-strategy.md`](docs/01-initial-research-and-training-strategy.md) | تحلیل کامل اولیه: فاین‌تیون بدون GPU (CPU) در برابر GPU آنلاین رایگان/Serverless، تله `bf16/fp16` روی T4، تفکیک معماری فاین‌تیون از ابزارها و دابل‌چک دوره ۱ |
| [`docs/02-master-roadmap.md`](docs/02-master-roadmap.md) | نقشه راه کامل و گام‌به‌گام پروژه (از فاز ۰ تا فاز ۷) با خروجی‌ها، معیار پذیرش و ریسک‌ها |
| [`docs/03-phase1-persian-thinking-spec.md`](docs/03-phase1-persian-thinking-spec.md) | مشخصات فنی دقیق فاز ۱: ترکیب دیتاست‌های فارسی و تفکر، قوانین پاک‌سازی، پروتکل `<think>`، تنظیمات LoRA و بنچمارک ارزیابی |
| [`docs/04-phase1-training-and-colab-guide.md`](docs/04-phase1-training-and-colab-guide.md) | راهنمای فنی گام ۱.۲: آموزش LoRA ایمن (T4/Ampere/CPU)، ماسک Assistant-Only، ادغام `bf16/fp16` و اجرا روی Colab/Kaggle |
| [`docs/CHANGELOG.md`](docs/CHANGELOG.md) | گزارش دقیق تمام دوره‌های فعالیت (سرچ ← تحلیل ← ساخت ← دابل‌چک با مثال نقض) |

---

## ساختار فعلی مخزن

```text
AAIP/
├── README.md
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── .env.example
├── configs/
│   └── phase1_persian_thinking.yaml       # تنظیمات فاز ۱ (دیتاست، پاک‌سازی، LoRA، سخت‌افزار)
├── docs/
│   ├── 00-requirements-and-rules.md
│   ├── 01-initial-research-and-training-strategy.md
│   ├── 02-master-roadmap.md
│   ├── 03-phase1-persian-thinking-spec.md
│   ├── 04-phase1-training-and-colab-guide.md
│   └── CHANGELOG.md
├── eval/
│   └── phase1_persian_thinking_benchmark.jsonl  # بنچمارک ۳۰تایی فارسی، تفکر عمیق و مثال نقض
├── notebooks/
│   └── phase1_train_colab_kaggle.ipynb    # نوت‌بوک یک‌کلیکه آموزش آنلاین روی Colab / Kaggle
├── src/
│   └── aaip/
│       ├── __init__.py
│       ├── data/
│       │   ├── persian_cleaner.py         # پاک‌سازی فارسی با محافظت کامل از بلوک‌های کد
│       │   ├── thinking_formatter.py      # پروتکل <think> بدون دوبل‌تگ و مدیریت System Prompt
│       │   └── dataset_builder.py         # لودر ایمن دیتاست‌های HF و فیلتر طول توکن و کیفیت
│       ├── training/
│       │   ├── precision.py               # تشخیص ایمن T4/P100 در برابر Ampere+ (bf16/fp16)
│       │   ├── loss_masking.py            # ماسک دقیق Assistant-Only ChatML چندنوبتی
│       │   ├── prepare_phase1_data.py     # CLI ساخت دیتاست پاک‌سازی‌شده (+ حالت Smoke Test)
│       │   ├── train_sft.py               # CLI آموزش LoRA با Auto-Resume
│       │   └── merge_export.py            # ادغام fp32 و خروجی bf16/fp16 با تست NaN و Logits
│       └── eval/
│           └── evaluate_phase1.py         # ارزیابی مقایسه‌ای Base در برابر AAIP-v1
└── tests/
    ├── test_phase1_data_pipeline.py       # تست‌های واحد و مثال‌های نقض گام ۱.۱
    └── test_phase1_training_and_eval.py   # تست‌های واحد و مثال‌های نقض گام ۱.۲
```

---

## وضعیت فازها

- [x] **فاز ۰:** زیرساخت مخزن، مستندسازی کامل درخواست‌ها، تحلیل اولیه، نقشه راه جامع و استانداردهای امنیتی
- [ ] **فاز ۱ (در حال اجرا — اولویت اول):** فاین‌تیون فارسی روان + تفکر عمیق + گفتگوی چندنوبتی
  - [x] گام ۱.۱: پایپ‌لاین پاک‌سازی فارسی، پروتکل `<think>`، پیکربندی و بنچمارک ۳۰تایی + تست‌های مثال نقض
  - [x] گام ۱.۲: اسکریپت آموزش LoRA (سازگار با T4 / Ampere / CPU Smoke-test)، ماسک Assistant-Only، ادغام وزن‌ها به `bf16/fp16`، ارزیابی خودکار و نوت‌بوک یک‌کلیکه Colab/Kaggle
  - [ ] گام ۱.۳: اجرای آموزش آنلاین روی GPU (با نوت‌بوک Colab/Kaggle)، ثبت نتایج قبل/بعد و انتشار مدل `AAIP-Qwen2.5-0.5B-v1`
- [ ] **فاز ۲:** فاین‌تیون مرحله دوم (فراخوانی ابزار `<tool_call>`، ارجاع RAG، تطبیق و ماشین‌حساب)
- [ ] **فاز ۳:** موتور RAG عمیق فارسی (`BGE-M3` ترکیبی + Reranker + بازیابی چندمرحله‌ای)
- [ ] **فاز ۴:** لایه جستجوی چندموتوره در وب (Meta-Search)
- [ ] **فاز ۵:** موتور تطبیق اطلاعات (RAG + وب + دانش مدل) و ماشین‌حساب دقیق (Python/SymPy)
- [ ] **فاز ۶:** اپلیکیشن کامل چت ادامه‌دار (Backend + رابط کاربری فارسی راست‌به‌چپ)
- [ ] **فاز ۷:** ارزیابی سرتاسری، تست استرس با مثال نقض و دیپلوی نهایی

---

## اجرای تست‌های فعلی

```bash
PYTHONPATH=src pytest -v
```

> **نکته امنیتی:** هیچ توکن یا کلید API (مثل توکن GitHub یا Hugging Face) هرگز نباید داخل فایل‌های مخزن ذخیره یا کامیت شود. تمام کلیدها صرفاً از طریق متغیرهای محیطی (`.env` محلی یا Secrets) خوانده می‌شوند.
