# گزارش دوره‌های فعالیت پروژه AAIP (Changelog & Counterexample Audits)

این فایل تمام دوره‌های کاری پروژه را طبق دو دستورالعمل دائمی ثبت می‌کند:
1. **سرچ وب ← تحلیل ← ساخت/تغییر**
2. **دابل‌چک پایان هر دوره با مثال نقض ← خروج و ادامه**

---

## دوره ۱ — پژوهش زیرساختی و استراتژی فاین‌تیون بدون GPU / آنلاین
- **تاریخ:** ۲۰۲۶-۱۱-۲۹
- **سرچ وب انجام‌شده:**
  - بررسی امکان فاین‌تیون `Qwen2.5-0.5B-Instruct` روی CPU-only (زمان اجرا، رم، PEFT/LoRA و `llama-finetune`).
  - بررسی پلتفرم‌های GPU آنلاین رایگان و Serverless (Google Colab Free، Kaggle Notebooks، Lightning AI، Modal، Hugging Face Jobs/AutoTrain، Together AI، Fireworks AI).
  - بررسی خطاهای `bf16` و `fp16` روی NVIDIA T4/P100 و محدودیت‌های مدل `0.5B` در RAG و Tool Calling.
- **تحلیل و تصمیم:**
  - CPU فقط برای Smoke Test و دیتاست بسیار کوچک؛ آموزش اصلی روی GPU آنلاین رایگان (Colab/Kaggle/Lightning) یا Serverless (Modal).
  - تفکیک معماری بین هسته فاین‌تیون‌شده (فارسی روان، تفکر، مکالمه، فرمت فراخوانی ابزار) و لایه اپلیکیشن (Deep RAG، Meta-Search، تطبیق اطلاعات و ماشین‌حساب واقعی).
- **دابل‌چک با مثال نقض:** ۵ مثال نقض (CPU OOM، تله `is_bf16_supported()` روی T4، محدودیت احراز هویت پلتفرم‌ها، سوال قیمت لحظه‌ای طلا و درصد، نشت امنیتی کلیدها) بررسی و در `docs/01-initial-research-and-training-strategy.md` اصلاح شدند.
- **وضعیت دوره ۱:** ✅ تأیید و خروج.

---

## دوره ۲ — راه‌اندازی مخزن، مستندات کامل، نقشه راه جامع و گام ۱.۱ (پایپ‌لاین داده فارسی و تفکر)
- **تاریخ:** ۲۰۲۶-۱۱-۲۹
- **سرچ وب و ممیزی داده انجام‌شده:**
  - بررسی دیتاست‌های جدید فارسی روی Hugging Face (`amiralifirouzi/tiny-persian-sft-15k`، `amiralifirouzi/Persian-SFT-102K`، `hosseinhimself/persian-alpaca-reasoning-v1`).
  - بررسی واقعی ردیف‌های دیتاست‌ها در HF Dataset Viewer که منجر به کشف ۳ باگ بالقوه پیش از کدنویسی شد:
    1. یک‌کانفیگه بودن `tiny-persian-sft-15k` (`default` + ستون `config`) در مقایسه با دوکانفیگه بودن `Persian-SFT-102K`.
    2. وجود نمونه‌های ترجمه‌ماشینی خراب و اطلاعات غلط در دیتاست‌های خام (نیاز قطعی به فیلتر کیفیت).
    3. وجود System Promptهای نقش‌محور در کنار System Promptهای عمومی و وجود تگ‌های `<think>` در برخی ردیف‌ها (خطر دوبل‌تگ یا تخریب نقش).
  - بررسی بهترین مدل‌های امبدینگ و Reranker فارسی برای فاز ۳ بر پایه بنچمارک FaMTEB (`BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3`).
- **تغییرات و فایل‌های ساخته‌شده:**
  - `.gitignore` و `.env.example` و `README.md`
  - `docs/00-requirements-and-rules.md`
  - `docs/01-initial-research-and-training-strategy.md`
  - `docs/02-master-roadmap.md`
  - `docs/03-phase1-persian-thinking-spec.md`
  - `docs/CHANGELOG.md`
  - `configs/phase1_persian_thinking.yaml`
  - `src/aaip/data/persian_cleaner.py`
  - `src/aaip/data/thinking_formatter.py`
  - `src/aaip/data/dataset_builder.py`
  - `eval/phase1_persian_thinking_benchmark.jsonl` (۳۰ سناریو استاندارد فارسی، تفکر، مکالمه و مثال نقض)
  - `tests/test_phase1_data_pipeline.py` (تست‌های واحد + مثال‌های نقض)
- **دابل‌چک با مثال نقض (اجراشده پس از تست‌ها — ۳ باگ واقعی کشف و اصلاح شد):**
  - محافظت کد داخل ```` ``` ```` و `` ` `` هنگام نرمال‌سازی `ي/ك` ← تست خودکار پاس شد.
  - **باگ ۱ کشف‌شده با مثال نقض:** اگر داخل بلوک `<think>` در کد inline عبارت `` `</think>` `` ذکر شود، Regex غیرحریصانه باعث برش نادرست مرز `<think>` می‌شد ← با ماسک‌کردن کد با حفظ طول و شاخص (`_strip_code_preserving_length`) اصلاح و با تست خودکار تأیید شد.
  - **باگ ۲ کشف‌شده با مثال نقض:** اگر `qc_flags` به صورت رشته (مثلاً `"contamination_mmlu"`) یا آرایه numpy ذخیره شده باشد، بررسی صرف `list/tuple/set` آن را جا می‌انداخت ← با تابع `_has_non_empty_qc_flags` اصلاح و تست شد.
  - **باگ ۳ کشف‌شده با مثال نقض:** در `split_train_val` اگر دیتاست خیلی کوچک شامل سطل‌های تک‌عنصری باشد، مجموعه `val` خالی می‌شد ← مکانیزم Fallback اضافه و با تست خودکار تأیید شد.
  - جلوگیری از دوبل‌تگ `<think><think>` و رد تگ بازمانده یا پاسخ خالی بعد از `</think>` ← تست خودکار پاس شد.
  - حفظ System Prompt نقش‌محور و جایگزینی امن System Prompt عمومی ← تست خودکار پاس شد.
  - جلوگیری از قطع پاسخ دستیار در طول‌های بالای `max_seq_length` (Drop به جای Truncation مخرب) ← تست خودکار پاس شد.
  - اسکن امنیتی مخزن برای اطمینان از عدم وجود هرگونه توکن یا کلید حساس ← پاک (۰ مورد).
- **وضعیت دوره ۲:** ✅ پس از اجرای `pytest` و اسکن امنیتی، پوش به `origin/main` و آماده‌ی ورود به گام ۱.۲ (اسکریپت آموزش LoRA + Merge به `bf16`/`fp16` + نوت‌بوک Colab/Kaggle).
