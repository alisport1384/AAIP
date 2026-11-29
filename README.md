# AAIP — دستیار هوشمند فارسی‌زبان مبتنی بر `Qwen2.5-0.5B-Instruct`

پروژه **AAIP** یک اپلیکیشن و پایپ‌لاین کامل برای **فاین‌تیون (Fine-Tuning)**، **تفکر عمیق (Deep Thinking)**، **RAG عمیق فارسی**، **جستجوی چندموتوره در وب**، **تطبیق اطلاعات (Information Reconciliation)** و **محاسبات دقیق** بر پایه مدل سبک و متن‌باز `Qwen/Qwen2.5-0.5B-Instruct` (نسخه `fp16`/`bf16`) است.

---

## وضعیت فعلی پروژه (`v1.0.0` آماده استفاده و استقرار ۱۰۰٪ آنلاین)

> **تمام فازهای طراحی، کدنویسی، RAG عمیق، جستجوی چندموتوره وب، تطبیق اطلاعات، ماشین‌حساب امن، وب‌اپلیکیشن فارسی RTL، پایپ‌لاین آموزش/تبدیل GGUF و بسته دیپلوی ۱۰۰٪ آنلاین تکمیل و با ۱۲۱ تست خودکار تأیید شده‌اند.**
>
> - 👉 **راهنمای فوق‌ساده (بدون دانش فنی):** [`docs/13-simple-step-by-step-guide-fa.md`](docs/13-simple-step-by-step-guide-fa.md)
> - 🚀 **اجرای فوری وب‌اپ در Google Colab:** [Open Phase-6 Web App in Colab](https://colab.research.google.com/github/alisport1384/AAIP/blob/main/notebooks/phase6_launch_web_app_colab.ipynb)
> - 🧠 **آموزش GPU مرحله ۱ (`AAIP-v1`):** [Open Phase-1 Training in Colab](https://colab.research.google.com/github/alisport1384/AAIP/blob/main/notebooks/phase1_train_colab_kaggle.ipynb)
> - 🛠️ **آموزش GPU مرحله ۲ (`AAIP-v2` + `GGUF`):** [Open Phase-2 Training in Colab](https://colab.research.google.com/github/alisport1384/AAIP/blob/main/notebooks/phase2_train_colab_kaggle.ipynb)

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
| [`docs/05-phase1-deep-thinking-and-chat-engine.md`](docs/05-phase1-deep-thinking-and-chat-engine.md) | راهنمای فنی گام ۱.۳: بوستر ضدنشت تفکر عمیق فارسی، بسته طلایی ۲۴تایی، موتور گفتگوی پیوسته چندنوبتی و دابل‌چک دوره ۴ |
| [`docs/06-phase2-tool-calling-and-grounding-spec.md`](docs/06-phase2-tool-calling-and-grounding-spec.md) | راهنمای فنی فاز ۲: قرارداد ۴ ابزار هسته‌ای Qwen2.5، ماسک ضدتوهم `<tool_response>`، بسته طلایی ۳۶تایی، Replay ۳۰٪ و دابل‌چک دوره ۵ |
| [`docs/07-phase3-deep-hybrid-rag-spec.md`](docs/07-phase3-deep-hybrid-rag-spec.md) | راهنمای فنی فاز ۳: موتور RAG عمیق فارسی (BM25+، BGE-M3، RRF، Reranker، MMR، Multi-Hop، گارد Prompt Injection) و دابل‌چک دوره ۶ |
| [`docs/08-phase4-multi-engine-web-search-spec.md`](docs/08-phase4-multi-engine-web-search-spec.md) | راهنمای فنی فاز ۴: جستجوی چندموتوره موازی در وب (۶ موتور رسمی، RRF/اجماع، دفاع SSRF، استخراج تمیز فارسی) و دابل‌چک دوره ۷ |
| [`docs/09-phase5-reconciler-and-calculator-spec.md`](docs/09-phase5-reconciler-and-calculator-spec.md) | راهنمای فنی فاز ۵: موتور تطبیق اطلاعات (RAG + وب + مدل)، ماشین‌حساب امن AST/SymPy، تقویم جلالی برکوفسکی و دابل‌چک دوره ۸ |
| [`docs/10-phase6-fullstack-web-app-spec.md`](docs/10-phase6-fullstack-web-app-spec.md) | راهنمای فنی فاز ۶: اپلیکیشن کامل ۱۰۰٪ آنلاین فارسی RTL (`FastAPI SSE`، آپلود امن RAG، کشوی تفکر، HF Spaces / Colab) و دابل‌چک دوره ۹ |
| [`docs/11-phase7-e2e-stress-and-release-report.md`](docs/11-phase7-e2e-stress-and-release-report.md) | گزارش نهایی فاز ۷ (`v1.0.0`): نتایج ۷ گیت سرتاسری، تست استرس ۱۰ نوبتی، کش TTL، پایپ‌لاین GGUF و بسته دیپلوی ۱۰۰٪ آنلاین |
| [`docs/12-gpu-training-release-runbook-v1-v2.md`](docs/12-gpu-training-release-runbook-v1-v2.md) | راهنمای عملیاتی گام‌های ۱.۴ و ۲.۵: اجرای Colab/Kaggle (`v1` ← `v2` ← `GGUF`)، گیت خودکار انتشار، Model Card و اتصال به وب‌اپ |
| [`docs/13-simple-step-by-step-guide-fa.md`](docs/13-simple-step-by-step-guide-fa.md) | **راهنمای فوق‌ساده مرحله‌به‌مرحله به فارسی روان** (با لینک‌های مستقیم یک‌کلیکه Colab و آموزش ساخت توکن HF در ۴ کلیک) |
| [`docs/CHANGELOG.md`](docs/CHANGELOG.md) | گزارش دقیق تمام دوره‌های فعالیت (سرچ ← تحلیل ← ساخت ← دابل‌چک با مثال نقض) |

---

## ساختار فعلی مخزن

```text
AAIP/
├── README.md
├── pyproject.toml
├── requirements.txt
├── requirements-app.txt                   # وابستگی‌های سبک اجرای ۱۰۰٪ آنلاین وب‌اپ فاز ۶
├── Dockerfile                             # داکرفایل سخت‌سازی‌شده HF Spaces (UID 1000، پورت 7860، HEALTHCHECK)
├── .dockerignore                          # حذف فایل‌های غیرتولیدی از بیلد Docker
├── docker-compose.yml                     # استقرار تولیدی Docker Compose (+ پروفایل اختیاری llama-cpp-server)
├── deploy/
│   └── huggingface_space_README.md        # هدر YAML و راهنمای استقرار مرورگری روی Hugging Face Spaces
├── .gitignore
├── .env.example
├── configs/
│   ├── phase1_persian_thinking.yaml       # تنظیمات فاز ۱ (دیتاست، پاک‌سازی، بوست تفکر، LoRA)
│   └── phase2_tool_grounding.yaml         # تنظیمات فاز ۲ (ابزارها، RAG Grounding، Replay 30%)
├── data/
│   └── seeds/
│       ├── persian_deep_thinking_seeds.jsonl  # بسته طلایی ۲۴تایی تفکر عمیق، مثال نقض و مکالمه فارسی
│       └── phase2_tool_grounding_seeds.jsonl  # بسته طلایی ۳۶تایی فراخوانی ابزار، RAG، تطبیق و ماشین‌حساب
├── docs/
│   ├── 00-requirements-and-rules.md
│   ├── 01-initial-research-and-training-strategy.md
│   ├── 02-master-roadmap.md
│   ├── 03-phase1-persian-thinking-spec.md
│   ├── 04-phase1-training-and-colab-guide.md
│   ├── 05-phase1-deep-thinking-and-chat-engine.md
│   ├── 06-phase2-tool-calling-and-grounding-spec.md
│   ├── 07-phase3-deep-hybrid-rag-spec.md
│   ├── 08-phase4-multi-engine-web-search-spec.md
│   ├── 09-phase5-reconciler-and-calculator-spec.md
│   ├── 10-phase6-fullstack-web-app-spec.md
│   ├── 11-phase7-e2e-stress-and-release-report.md
│   ├── 12-gpu-training-release-runbook-v1-v2.md
│   ├── 13-simple-step-by-step-guide-fa.md
│   └── CHANGELOG.md
├── eval/
│   ├── phase1_persian_thinking_benchmark.jsonl  # بنچمارک ۳۰تایی فارسی، تفکر عمیق و مثال نقض
│   └── phase2_tool_grounding_benchmark.jsonl    # بنچمارک ۲۴تایی ابزارها، RAG Grounding، تطبیق و امتناع
├── notebooks/
│   ├── phase1_train_colab_kaggle.ipynb                   # نوت‌بوک گام ۱.۴: آموزش آنلاین AAIP-v1 + گیت انتشار روی Colab/Kaggle
│   ├── phase2_train_colab_kaggle.ipynb                   # نوت‌بوک گام ۲.۵: آموزش آنلاین AAIP-v2 روی پایه v1 + ضدفراموشی + GGUF
│   ├── phase6_launch_web_app_colab.ipynb                 # نوت‌بوک یک‌کلیکه اجرای وب‌اپ فارسی AAIP روی Colab با لینک HTTPS
│   └── phase7_full_pipeline_export_and_deploy_colab.ipynb # نوت‌بوک جامع فاز ۷: ارزیابی، تبدیل GGUF و دیپلوی HF Spaces
├── src/
│   └── aaip/
│       ├── __init__.py
│       ├── data/
│       │   ├── persian_cleaner.py         # پاک‌سازی فارسی با محافظت خطی از بلوک‌های کد
│       │   ├── thinking_formatter.py      # پروتکل <think> بدون دوبل‌تگ و مدیریت System Prompt
│       │   ├── thinking_booster.py        # گیت خلوص فارسی در <think>، حذف تاریخچه و بالانس ضدنشت
│       │   ├── dataset_builder.py         # لودر ایمن دیتاست‌های HF و فیلتر طول توکن و کیفیت
│       │   └── phase2_dataset_builder.py  # اعتبارسنجی مسیرهای ابزار و ترکیب ضدنشت Replay ۳۰٪
│       ├── tools/
│       │   ├── schemas.py                 # اسکیمای رسمی ۴ ابزار AAIP و اعتبارسنج سخت/منعطف
│       │   ├── parser.py                  # پارسر <tool_call> و کشف توهم <tool_response>
│       │   ├── jalali.py                  # تبدیل دقیق تقویم جلالی ↔ میلادی (برکوفسکی) و استخراج تاریخ
│       │   ├── calculator.py              # ماشین‌حساب امن AST/SymPy (بدون eval/sympify، ضد DoS)
│       │   └── dispatcher.py              # دیسپچر یکپارچه اجرای هر ۴ ابزار هسته‌ای AAIP
│       ├── reconciler/
│       │   └── engine.py                  # موتور تطبیق چندمنبعی (RAG + وب + مدل، تومان/ریال، بازه، تاریخ)
│       ├── training/
│       │   ├── precision.py               # تشخیص ایمن T4/P100 در برابر Ampere+ (bf16/fp16)
│       │   ├── loss_masking.py            # ماسک دقیق Assistant-Only ChatML + ابزارها (تطابق رسمی Qwen2.5)
│       │   ├── prepare_phase1_data.py     # CLI ساخت دیتاست پاک‌سازی‌شده فاز ۱ + بوست تفکر
│       │   ├── prepare_phase2_data.py     # CLI ساخت دیتاست ضدنشت فاز ۲ + Replay ۳۰٪ فاز ۱
│       │   ├── train_sft.py               # CLI آموزش LoRA (فاز ۱ و فاز ۲ با --base-model) با Auto-Resume
│       │   ├── merge_export.py            # ادغام fp32 و خروجی bf16/fp16 + Model Card رسمی HF Hub
│       │   ├── model_card.py              # تولید و اعتبارسنجی YAML رسمی Model Card (v1/v2/GGUF)
│       │   └── export_gguf.py             # تبدیل ۲مرحله‌ای GGUF (f16/bf16 ← Q8_0/Q5_K_M/Q4_K_M) + بازرس هدر
│       ├── inference/
│       │   ├── session_store.py           # ذخیره اتمی جلسات گفتگو (جداسازی UI thinking از prompt)
│       │   ├── chat_engine.py             # موتور گفتگوی پیوسته چندنوبتی + خلاصه‌سازی چرخشی + /think
│       │   ├── gguf_backend.py            # بک‌اند سبک CPU/GPU برای اجرای فایل‌های GGUF (`llama-cpp-python`)
│       │   └── chat_cli.py                # رابط تعاملی ترمینال برای گفتگوی ادامه‌دار فارسی
│       ├── rag/
│       │   ├── loaders.py                 # بارگذاری چندفرمته (MD/TXT/JSON/PDF/DOCX) + ترمیم NFKC فارسی
│       │   ├── chunker.py                 # برش ساختاری فارسی با تیتر و حفظ جداول/بلوک‌های کد
│       │   ├── persian_bm25.py            # BM25+ فارسی (ZWNJ، IDF مثبت، نجات غلط املایی)
│       │   ├── embeddings.py              # BGE-M3 + bge-reranker-v2-m3 و پشتیبان آفلاین بدون GPU
│       │   ├── engine.py                  # موتور Deep Hybrid RAG (RRF، MMR، Multi-Hop، گارد تزریق)
│       │   └── rag_cli.py                 # خط فرمان نمایه‌سازی و جستجوی چندمرحله‌ای RAG
│       ├── web/
│       │   ├── url_utils.py               # یکسان‌سازی لینک، امتیاز اعتبار دامنه و دفاع سخت SSRF
│       │   ├── extractor.py               # واکشی ایمن (با چک SSRF در هر ریدایرکت) و استخراج تمیز فارسی
│       │   ├── adapters.py                # ۶ آداپتور رسمی (Wikipedia/DDG/SearXNG/Brave/Google/Bing)
│       │   ├── meta_search.py             # جستجوی موازی Async، RRF/اجماع و خروجی قرارداد web_search
│       │   └── web_cli.py                 # خط فرمان جستجوی چندموتوره در وب
│       ├── app/
│       │   ├── cache.py                   # کش محدود LRU+TTL برای RAG و وب با ابطال فوری پس از تغییرات
│       │   ├── rag_manager.py             # مدیریت امن آپلود، متن مستقیم، حذف اتمی و بازسازی نمایه RAG
│       │   ├── orchestrator.py            # ارکستراتور ناهمگام SSE (ابری بدون GPU / OpenAI / HF / GGUF)
│       │   ├── server.py                  # سرور FastAPI v1.0.0 + استریم SSE + اندپوینت‌های گفتگو و RAG
│       │   ├── __main__.py                # اجراکننده CLI (`python -m aaip.app`)
│       │   └── static/                    # رابط کاربری فارسی راست‌به‌چپ (index.html, styles.css, app.js)
│       ├── deploy/
│       │   └── push_hf_space.py           # بسته‌بندی امن، اسکن ضدنشت و انتشار تک‌دستوری روی HF Docker Spaces
│       └── eval/
│           ├── evaluate_phase1.py         # ارزیابی مقایسه‌ای فاز ۱ (+ خلوص <think> و آزادسازی VRAM)
│           ├── evaluate_phase2.py         # ارزیابی مقایسه‌ای فاز ۲ (ابزارها، ارجاع، تطبیق، امتناع)
│           ├── release_gate.py            # گیت خودکار انتشار گام ۱.۴ و ۲.۵ (+ گارد ضدفراموشی ≥۹۴٪)
│           └── evaluate_e2e_phase7.py     # مجموعه ارزیابی سرتاسری ۷گیته و تست استرس ۱۰ نوبتی فاز ۷
└── tests/
    ├── test_phase1_data_pipeline.py             # تست‌های واحد و مثال‌های نقض گام ۱.۱
    ├── test_phase1_training_and_eval.py         # تست‌های واحد و مثال‌های نقض گام ۱.۲
    ├── test_phase1_booster_and_chat_engine.py   # تست‌های واحد و مثال‌های نقض گام ۱.۳
    ├── test_phase2_tools_and_grounding.py       # تست‌های واحد و مثال‌های نقض فاز ۲
    ├── test_phase3_deep_rag.py                  # تست‌های واحد، مثال‌های نقض و تست واقعی فاز ۳
    ├── test_phase4_meta_search.py               # تست‌های واحد، ۲۲ سناریوی SSRF و موازی فاز ۴
    ├── test_phase5_reconciler_and_calculator.py # تست‌های RCE/DoS، تقویم جلالی، تطبیق و دیسپچر
    ├── test_phase6_web_app.py                   # تست‌های SSE، امنیت آپلود، چت پیوسته و حلقه ابزار
    ├── test_phase7_e2e_gguf_and_deploy.py       # تست‌های کش، GGUF، دیپلوی HF Space و استرس ۷گیته
    └── test_phase8_release_gate_and_gpu_pipeline.py # تست‌های Model Card، گیت انتشار و نوت‌بوک‌های GPU (۱۲۱ تست کل)
```

---

## وضعیت فازها

- [x] **فاز ۰:** زیرساخت مخزن، مستندسازی کامل درخواست‌ها، تحلیل اولیه، نقشه راه جامع و استانداردهای امنیتی
- [ ] **فاز ۱ (در حال اجرا — اولویت اول):** فاین‌تیون فارسی روان + تفکر عمیق + گفتگوی چندنوبتی
  - [x] گام ۱.۱: پایپ‌لاین پاک‌سازی فارسی، پروتکل `<think>`، پیکربندی و بنچمارک ۳۰تایی + تست‌های مثال نقض
  - [x] گام ۱.۲: اسکریپت آموزش LoRA (سازگار با T4 / Ampere / CPU Smoke-test)، ماسک Assistant-Only، ادغام وزن‌ها به `bf16/fp16`، ارزیابی خودکار و نوت‌بوک یک‌کلیکه Colab/Kaggle
  - [x] گام ۱.۳ (بسته تقویت تفکر فارسی + موتور گفتگوی پیوسته): بسته طلایی ۲۴تایی تفکر عمیق فارسی، بوستر ضدنشت با گیت خلوص فارسی داخل `<think>`، موتور گفتگوی چندنوبتی پیوسته (`SessionStore`, `ContextWindowManager`, `AAIPChatEngine`, `chat_cli`) و معیار `thinking_persian_purity_rate`
  - [ ] گام ۱.۴: اجرای واقعی آموزش آنلاین روی GPU (نوت‌بوک `notebooks/phase1_train_colab_kaggle.ipynb` + گیت انتشار `release_gate.py` + `Model Card` آماده یک‌کلیک در `docs/12-gpu-training-release-runbook-v1-v2.md`)
- [ ] **فاز ۲ (زیرساخت، داده، ارزیاب، گیت ضدفراموشی و نوت‌بوک GPU تکمیل ✅ — آماده اجرا پس از v1):** فاین‌تیون مرحله دوم (فراخوانی ابزار `<tool_call>`، ارجاع RAG، تطبیق و ماشین‌حساب)
  - [x] گام ۲.۱–۲.۴: اسکیما و پارسر ۴ ابزار رسمی Qwen2.5، ماسک ضدتوهم `<tool_response>`، بسته طلایی ۳۶تایی، پایپ‌لاین ضدنشت با Replay ۳۰٪ فاز ۱ و بنچمارک ۲۴تایی
  - [ ] گام ۲.۵: اجرای واقعی آموزش مرحله دوم روی پایه `AAIP-v1` (نوت‌بوک `notebooks/phase2_train_colab_kaggle.ipynb` + `--base-model` + گارد ضدفراموشی ≥۹۴٪ + `GGUF` آماده یک‌کلیک)
- [x] **فاز ۳ (تکمیل در دوره ۶ ✅):** موتور RAG عمیق فارسی (`BM25+`، `BGE-M3`، `RRF k=60`، `Reranker`، `MMR`، بازیابی چندمرحله‌ای `hops=1..3`، گارد Prompt Injection و CLI)
- [x] **فاز ۴ (تکمیل در دوره ۷ ✅):** لایه جستجوی چندموتوره موازی در وب (۶ موتور رسمی، RRF/اجماع، دفاع SSRF، استخراج تمیز فارسی و CLI)
- [x] **فاز ۵ (تکمیل در دوره ۸ ✅):** موتور تطبیق اطلاعات (`RAG + وب + مدل`)، ماشین‌حساب امن AST/SymPy، تقویم دقیق جلالی و دیسپچر یکپارچه ۴ ابزار
- [x] **فاز ۶ (تکمیل در دوره ۹ ✅):** اپلیکیشن کامل چت ادامه‌دار ۱۰۰٪ آنلاین (`FastAPI SSE` + رابط کاربری فارسی RTL + مدیریت امن اسناد RAG + `Dockerfile` / HF Spaces / Colab)
- [x] **فاز ۷ (تکمیل در دوره ۱۰ ✅ — انتشار `v1.0.0`):** ارزیابی سرتاسری ۷گیته و استرس ۱۰ نوبتی، کش LRU+TTL، تبدیل و اجرای `GGUF` (`llama.cpp`) و بسته دیپلوی ۱۰۰٪ آنلاین (`Dockerfile` / Compose / `push_hf_space` / Colab)

---

## اجرای تست‌ها، وب‌اپلیکیشن فارسی، ارزیابی سرتاسری و استقرار

```bash
# اجرای کل مجموعه تست‌های واحد و مثال‌های نقض (۱۲۱ تست)
PYTHONPATH=src pytest -v

# اجرای ۷ گیت ارزیابی سرتاسری و تست استرس ۱۰ نوبتی فاز ۷ (تولید گزارش آماده انتشار)
PYTHONPATH=src python3 -m aaip.eval.evaluate_e2e_phase7 --output-md docs/11-phase7-e2e-stress-and-release-report.md

# تست خشک بسته‌بندی و اسکن امنیتی Hugging Face Docker Space (بدون نیاز به توکن)
PYTHONPATH=src python3 -m aaip.deploy.push_hf_space --repo-id <your-hf-user>/aaip-assistant --dry-run

# انتشار واقعی روی Hugging Face Docker Space (نیازمند متغیر محیطی HF_TOKEN با دسترسی Write)
HF_TOKEN=hf_... PYTHONPATH=src python3 -m aaip.deploy.push_hf_space --repo-id <your-hf-user>/aaip-assistant

# اجرای اپلیکیشن کامل وب فارسی RTL روی پورت 7860 (با پیش‌بارگذاری اسناد پروژه در RAG)
PYTHONPATH=src AAIP_PRELOAD_DOCS=docs python3 -m aaip.app --host 0.0.0.0 --port 7860

# اجرای آزمایشی موتور گفتگوی پیوسته فارسی بدون نیاز به GPU
PYTHONPATH=src python3 -m aaip.inference.chat_cli --demo

# نمایه‌سازی و جستجوی چندمرحله‌ای RAG عمیق فارسی روی اسناد مخزن
PYTHONPATH=src python3 -m aaip.rag.rag_cli index --input-dir docs --index-dir outputs/rag_index
PYTHONPATH=src python3 -m aaip.rag.rag_cli query --index-dir outputs/rag_index --query "چرا استفاده از bf16 روی T4 ممنوع است؟" --hops 2

# جستجوی چندموتوره موازی در وب (بدون نیاز به کلید API با ویکی‌پدیا و داک‌داک‌گو)
PYTHONPATH=src python3 -m aaip.web.web_cli search --query "زبان برنامه‌نویسی پایتون" --engines wikipedia duckduckgo --max-results 4

# اجرا با مدل ادغام‌شده AAIP-v1 (پس از آموزش روی Colab/Kaggle)
PYTHONPATH=src python3 -m aaip.inference.chat_cli --model outputs/aaip-phase1-merged-bf16
```

> **نکته امنیتی:** هیچ توکن یا کلید API (مثل توکن GitHub یا Hugging Face) هرگز نباید داخل فایل‌های مخزن ذخیره یا کامیت شود. تمام کلیدها صرفاً از طریق متغیرهای محیطی (`.env` محلی یا Secrets) خوانده می‌شوند.
