# سند ۰۲ — نقشه راه کامل و گام‌به‌گام پروژه AAIP (از فاز ۰ تا فاز ۷)

این سند نقشه راه دقیق، مرحله‌به‌مرحله و قابل ردیابی ساخت اپلیکیشن **AAIP** از صفر تا استقرار نهایی است. هر فاز تنها پس از عبور از **معیار پذیرش (Acceptance Criteria)** و **دابل‌چک با مثال نقض** بسته شده و به فاز بعدی منتقل می‌شود.

---

## نمای کلی فازها و ترتیب اجرا

```text
فاز ۰: زیرساخت مخزن، مستندات، امنیت و استانداردها                    [تکمیل در دوره ۲]
  │
  ▼
فاز ۱ (پایه فارسی و تفکر عمیق): فاین‌تیون فارسی روان + تفکر عمیق + گفتگوی چندنوبتی
  │  ├── گام ۱.۱: پایپ‌لاین پاک‌سازی فارسی، پروتکل <think>، بنچمارک و تست‌ها      [تکمیل در دوره ۲ ✅]
  │  ├── گام ۱.۲: آموزش LoRA (T4/Ampere/CPU)، Merge به bf16/fp16 و Colab/Kaggle [تکمیل در دوره ۳ ✅]
  │  ├── گام ۱.۳: بوستر تفکر عمیق فارسی، بسته طلایی ۲۴تایی و موتور گفتگوی پیوسته  [تکمیل در دوره ۴ ✅]
  │  └── گام ۱.۴: نوت‌بوک یک‌کلیکه Colab + گیت انتشار + Model Card آماده اجرا    [زیرساخت تکمیل در دوره ۱۱ ✅ | اجرای GPU روی Colab]
  ▼
فاز ۲: فاین‌تیون مرحله دوم (Tool Calling + RAG + تطبیق + ماشین‌حساب + ضدفراموشی ≥۹۴٪ + نوت‌بوک GPU) [زیرساخت تکمیل در دوره‌های ۵ و ۱۱ ✅ | اجرای GPU روی Colab]
  │
  ▼
فاز ۳: موتور RAG عمیق فارسی (BGE-M3 Hybrid + Reranker + Chunking فارسی + Multi-hop Deep RAG) [تکمیل در دوره ۶ ✅]
  │
  ▼
فاز ۴: لایه جستجوی چندموتوره در وب (Meta-Search across Google/Bing/DDG/Brave/Wiki/SearXNG) [تکمیل در دوره ۷ ✅]
  │
  ▼
فاز ۵: موتور تطبیق اطلاعات (RAG + وب + دانش داخلی) + موتور محاسبات دقیق (Python/SymPy Sandbox) [تکمیل در دوره ۸ ✅]
  │
  ▼
فاز ۶: اپلیکیشن کامل با پنجره گفتگوی ادامه‌دار (FastAPI Streaming + حافظه چندنوبتی + UI فارسی RTL) [تکمیل در دوره ۹ ✅]
  │
  ▼
فاز ۷: ارزیابی سرتاسری، تست استرس ۱۰ نوبتی، کش + خروجی GGUF و بسته دیپلوی نهایی v1.0.0 [تکمیل در دوره ۱۰ ✅]
```

---

## جزئیات مو‌به‌مو هر فاز

---

### فاز ۰ — زیرساخت مخزن، مستندات جامع و استانداردهای امنیتی
**هدف:** ایجاد ساختار تمیز پروژه، ثبت تمام درخواست‌ها و پژوهش اولیه، تعریف دقیق تمام فازها و استانداردهای تست و امنیت.

- **گام ۰.۱:** ایجاد `.gitignore` (حذف مدل‌های سنگین، کش‌ها و تمام فایل‌های حساس `.env`) و `.env.example`.
- **گام ۰.۲:** تدوین مستندات پایه در `docs/`:
  - `00-requirements-and-rules.md`
  - `01-initial-research-and-training-strategy.md`
  - `02-master-roadmap.md`
  - `03-phase1-persian-thinking-spec.md`
  - `CHANGELOG.md`
- **گام ۰.۳:** تعریف استاندارد امنیتی (عدم ورود هیچ توکن/رمز در کد و تاریخچه گیت).
- **معیار پذیرش:** تمام اسناد در `docs/` و `README.md` موجود، بدون نشت کلید امنیتی، و پوش‌شده در شاخه `main`.

---

### فاز ۱ (اولویت اول فعلی 🔥) — فاین‌تیون فارسی روان، تفکر عمیق و تداوم گفتگو
**هدف:** تبدیل `Qwen/Qwen2.5-0.5B-Instruct` به نسخه‌ی `AAIP-Qwen2.5-0.5B-v1` که فارسی را روان و طبیعی بفهمد و بنویسد، قبل از پاسخ‌های نیازمند تحلیل در قالب `<think>...</think>` به‌صورت عمیق فکر کند و جریان مکالمه چندنوبتی را حفظ نماید.

#### گام ۱.۱ — پایپ‌لاین داده، پاک‌سازی فارسی، پروتکل تفکر و بنچمارک
- پیاده‌سازی ماژول `persian_cleaner.py`:
  - نرمال‌سازی امن `ي`→`ی` و `ك`→`ک`، حذف کاراکترهای کنترلی مخرب و حفظ کامل بلوک‌های کد (```` ``` ```` و `` ` ``).
  - تشخیص و حذف نمونه‌های ترجمه‌ماشینی خراب، حلقه‌های تکرار متن و فیلدهای خالی.
- پیاده‌سازی ماژول `thinking_formatter.py`:
  - پشتیبانی دوحالته: پاسخ مستقیم (برای سوالات ساده/محاوره‌ای) و تفکر عمیق با `<think>...</think>` (برای سوالات استدلالی/تحلیلی/چندمرحله‌ای).
  - جلوگیری از دوبل‌تگ (`<think><think>`) و رد کردن تگ‌های بازمانده/ناقص.
  - مدیریت هوشمند System Prompt (حفظ System Promptهای نقش‌محور برای جلوگیری از تناقض؛ تزریق System Prompt استاندارد AAIP در نمونه‌های عمومی).
- پیاده‌سازی `dataset_builder.py`:
  - لود ایمن دیتاست‌های تاییدشده (`amiralifirouzi/tiny-persian-sft-15k` برای نسخه سریع v1.0 و `amiralifirouzi/Persian-SFT-102K` برای نسخه توسعه‌یافته v1.1).
  - حفظ نسبت ~۱۵–۲۰٪ داده‌ی انگلیسی `fa_replay` برای جلوگیری از فراموشی فاجعه‌بار (Catastrophic Forgetting).
  - فیلتر نمونه‌هایی که به دلیل طول زیاد، بخش پاسخ یا `</think>` آن‌ها در `max_seq_length` قطع (Truncate) می‌شود.
  - تفکیک قطعی `train` و `validation` (بدون نشت داده بین دو مجموعه).
- ایجاد بنچمارک ۳۰تایی `eval/phase1_persian_thinking_benchmark.jsonl` (فارسی محاوره‌ای، رسمی، تفکر عمیق، مکالمه چندنوبتی، و سوالات تله/مثال نقض).
- نوشتن تست‌های واحد (`tests/test_phase1_data_pipeline.py`) شامل مثال‌های نقض و پاس‌کردن کامل `pytest`.

#### گام ۱.۲ — پایپ‌لاین آموزش LoRA آنلاین، Merge به `bf16/fp16` و نوت‌بوک یک‌کلیکه ✅ *(تکمیل در دوره ۳)*
- پیاده‌سازی `src/aaip/training/precision.py` با چک سخت‌افزاری `compute_capability >= 8` (پیشگیری از تله `bf16` روی T4/P100).
- پیاده‌سازی `src/aaip/training/loss_masking.py` برای ماسک دقیق Assistant-Only (`-100` روی System/User، حفظ نظارت روی تمام نوبت‌های دستیار و `<|im_end|>`, مصون از تغییرات TRL و Prompt Injection).
- پیاده‌سازی `src/aaip/training/prepare_phase1_data.py` و `src/aaip/training/train_sft.py` با `Transformers Trainer` + `PEFT LoRA`:
  - تنظیم `LoRA (r=16, alpha=32)` روی کل لایه‌های خطی Attention + MLP (`q/k/v/o/gate/up/down_proj`).
  - ذخیره خودکار Checkpoint و Auto-Resume روی Colab/Kaggle و حفظ `pad_token = <|endoftext|>` مجزا از `eos_token = <|im_end|>`.
  - پشتیبانی از حالت `--smoke-test` روی CPU برای تست سلامت کل پایپ‌لاین.
- پیاده‌سازی `src/aaip/training/merge_export.py`:
  - ادغام آداپتور LoRA با `Qwen/Qwen2.5-0.5B-Instruct` در دقت کامل `fp32` و خروجی استاندارد در هر دو فرمت **`bf16`** و **`fp16`** (`safetensors`) همراه با تست `NaN`/`Inf` و Logits + آپلود اختیاری به Hugging Face Hub.
- پیاده‌سازی `src/aaip/eval/evaluate_phase1.py`:
  - مقایسه خودکار مدل پایه (`Qwen2.5-0.5B-Instruct`) و مدل فاین‌تیون‌شده روی بنچمارک ۳۰تایی و تولید گزارش Markdown.
- ساخت نوت‌بوک آماده `notebooks/phase1_train_colab_kaggle.ipynb` برای اجرای بدون سرور خصوصی روی Google Colab یا Kaggle.

#### گام ۱.۳ — تقویت تفکر عمیق فارسی و موتور گفتگوی پیوسته چندنوبتی ✅ *(تکمیل در دوره ۴)*
- ایجاد بسته طلایی ۲۴تایی تفکر عمیق، مثال نقض و مکالمه چندنوبتی فارسی (`data/seeds/persian_deep_thinking_seeds.jsonl`).
- پیاده‌سازی `src/aaip/data/thinking_booster.py` و یکپارچه‌سازی ضدنشت با `prepare_phase1_data.py`:
  - گیت خلوص فارسی درون `<think>` (رد نمونه‌های «تفکر انگلیسی در سوال فارسی» مانند `Farsi-Reasoning-SFT`).
  - حذف `<think>` از نوبت‌های غیرآخر در مکالمات چندنوبتی مطابق قانون رسمی Qwen.
  - بالانس نسبت تفکر فارسی به ~۲۸٪ + سقف‌گذاری روی Replay تفکر انگلیسی **صرفاً پس از `split_train_val` و فقط روی `train.jsonl`**.
- پیاده‌سازی موتور گفتگوی پیوسته فارسی (`src/aaip/inference/{session_store,chat_engine,chat_cli}.py`):
  - جداسازی کامل `assistant_thinking` (ذخیره اتمی JSON برای UI) از `assistant_answer` (ارسال به پرامپت نوبت بعدی).
  - خلاصه‌سازی چرخشی (Rolling Summary) برای گفتگوهای طولانی، دستورات `/think` و `/no_think` (`/فکر` و `/مستقیم`)، پروفایل‌های نمونه غیرحریصانه Qwen، و مدیریت تمیز قطع `<think>` در سقف توکن.
- ارتقای `evaluate_phase1.py` با معیار `thinking_persian_purity_rate` و پروفایل‌های مجزای تفکر/مستقیم.
- مستندسازی کامل در `docs/05-phase1-deep-thinking-and-chat-engine.md` و تأیید با **۳۵ تست خودکار `pytest`**.

#### گام ۱.۴ — اجرای واقعی آموزش آنلاین و تثبیت مدل `v1`
- اجرای آزمایشی (`v1.0` روی `tiny-persian-sft-15k` + بسته طلایی و بوستر تفکر روی Colab T4 یا Kaggle T4/P100).
- تحلیل لاگ `train_loss` و `eval_loss`، بررسی خطاهای نمونه‌های بنچمارک با مثال نقض (Overfitting، تکرار، قطع تفکر، تفکر انگلیسی، افت دقت ریاضی).
- در صورت نیاز، ارتقا به `v1.1` (دیتاست بزرگ‌تر `Persian-SFT-102K` + بسته تقویتی تفکر فارسی).
- ثبت گزارش کامل نتایج و آدرس وزن‌های `bf16`/`fp16` در `docs/06-phase1-results.md`.

**معیار پذیرش فاز ۱:**
- کاهش معنادار خطای گرامری و ترجمه‌ماشینی فارسی نسبت به مدل پایه در بنچمارک ۳۰تایی.
- تولید ساختارمند `<think>...</think>` (نرخ قالب معتبر ≥ ۹۵٪ بدون تگ بازمانده یا حلقه تکرار) در سوالات تحلیلی و پاسخ مستقیم در سلام/سوالات ساده.
- حفظ انسجام در مکالمات ۳ تا ۵ نوبتی بدون افت کیفیت.
- خروجی مدل ادغام‌شده معتبر در `bf16` و `fp16` قابل لود بدون خطا.

---

### فاز ۲ — فاین‌تیون مرحله دوم (فراخوانی ابزار، پایبندی RAG، تطبیق و ماشین‌حساب) ✅ *(زیرساخت، داده طلایی، پایپ‌لاین و ارزیاب تکمیل در دوره ۵)*
**هدف:** آموزش مدل `v1` (با آداپتور مرحله دوم یا Curriculum SFT) برای همکاری دقیق با ابزارهای اپلیکیشن در محیط فارسی بدون افت مهارت‌های فاز ۱.

- **گام ۲.۱ ✅:** تعریف اسکیمای رسمی Qwen2.5/OpenAI و اعتبارسنج سخت‌گیرانه/منعطف ۴ ابزار هسته‌ای (`src/aaip/tools/schemas.py`, `src/aaip/tools/parser.py`):
  1. `rag_search(query, top_k, hops, filters)`
  2. `web_search(query, engines, recency_days, max_results)`
  3. `reconcile_facts(claim, rag_evidence, web_evidence)`
  4. `calculate(expression, variables, precision)`
- **گام ۲.۲ ✅:** تولید بسته طلایی ۳۶تایی فارسی-دوزبانه Tool Calling + RAG Grounding + Refusal + Conflict Reconciliation + Calculator + Error Recovery + No-Tool Controls (`data/seeds/phase2_tool_grounding_seeds.jsonl`) و پایپ‌لاین ضدنشت (`phase2_dataset_builder.py`, `prepare_phase2_data.py`).
- **گام ۲.۳ ✅:** ارتقای `loss_masking.py` و `train_sft.py` با تطابق بایت‌به‌بایت قالب رسمی `Qwen2.5` (ماسک کامل `-100` روی `<tools>` و `<tool_response>`) + پیکربندی `configs/phase2_tool_grounding.yaml` با ~۳۰٪ Replay فاز ۱ و نرخ یادگیری `1e-4`.
- **گام ۲.۴ ✅:** بنچمارک ۲۴تایی و ارزیاب خودکار (`eval/phase2_tool_grounding_benchmark.jsonl`, `evaluate_phase2.py`) برای سنجش Tool-Call Schema Validity (هدف ≥ ۹۵٪)، دقت انتخاب ابزار (هدف ≥ ۹۰٪)، صفر توهم `<tool_response>`، و امتناع صادقانه در نبود سند + مستندسازی در `docs/06-phase2-tool-calling-and-grounding-spec.md` (**۴۱ تست `pytest` پاس**).
- **گام ۲.۵ (اجرای GPU پس از گام ۱.۴):** اجرای آموزش مرحله دوم روی پایه `AAIP-v1` در Colab/Kaggle و ثبت نتایج مقایسه‌ای `v1` در برابر `v2`.

---

### فاز ۳ — موتور RAG عمیق فارسی (Deep Hybrid RAG) ✅ *(تکمیل در دوره ۶)*
**هدف:** ساخت سامانه بازیابی عمیق برای اسناد فارسی و دوزبانه (PDF، Markdown، TXT، DOCX، JSON/JSONL).

- **گام ۳.۱ ✅:** بارگذاری چندفرمته با ترمیم NFKC فارسی و حذف تکراری SHA-256 (`src/aaip/rag/loaders.py`) + Chunking آگاه از ساختار فارسی با افزودن مسیر تیتر به `indexed_text`، حفظ اتمی جداول/بلوک‌های کد و تقسیم سطربه‌سطر جداول بزرگ با تکرار هدر (`src/aaip/rag/chunker.py`).
- **گام ۳.۲ ✅:** نمایه‌سازی ترکیبی (Hybrid Indexing):
  - شاخص واژگانی **BM25+ فارسی** (`src/aaip/rag/persian_bm25.py`) با IDF اکیداً مثبت، یکسان‌سازی `ي/ك` و ارقام، مدیریت دوگانه نیم‌فاصله ZWNJ و نجات غلط املایی با Character Trigram.
  - امبدینگ برداری پلاگینی (`src/aaip/rag/embeddings.py`): `BgeM3Embedder` (`BAAI/bge-m3`) برای تولید + `HashedNgramEmbedder` آفلاین/بدون GPU برای CI و اجرای سریع محلی، به‌همراه ذخیره اتمی و چک `embedder_id`.
- **گام ۳.۳ ✅:** ادغام **RRF (`k=60`)** + بازرتبه‌بندی (**Reranker**) با `BgeCrossEncoderReranker` (`BAAI/bge-reranker-v2-m3` با Sigmoid) یا `LexicalCrossReranker` + انتخاب متنوع **MMR** با مرتب‌سازی نزولی نهایی + گارد خنثی‌سازی Prompt Injection درون اسناد (`sanitize_rag_chunk_text`).
- **گام ۳.۴ ✅:** **جستجوی عمیق در RAG (`DeepHybridRAGEngine`, `hops=1..3`):**
  - تجزیه پرسش‌های چندبخشی، استخراج کلیدواژه‌های پل (Bridge Terms) از Hop 1، حذف تکراری سراسری `seen_chunk_ids`، توقف زودهنگام، دروازه کف اطمینان (`sufficient_evidence: false` برای امتناع صادقانه)، خط فرمان `rag_cli.py` و خروجی منطبق بر قرارداد `rag_search` فاز ۲ + مستندسازی در `docs/07-phase3-deep-hybrid-rag-spec.md` (**۴۶ تست `pytest` پاس**).

---

### فاز ۴ — لایه جستجوی چندموتوره در وب (Multi-Engine Meta-Search) ✅ *(تکمیل در دوره ۷)*
**هدف:** جستجوی هم‌زمان در چند موتور جستجو، یکپارچه‌سازی نتایج، محافظت SSRF و استخراج محتوای تمیز صفحات.

- **گام ۴.۱ ✅:** معماری پلاگینی `SearchEngineAdapter` (`src/aaip/web/adapters.py`) برای هر ۶ موتور رسمی فاز ۲:
  - موتورهای بدون کلید (آماده اجرای ۱۰۰٪ آنلاین): **Wikipedia** (`fa.wikipedia.org` خودکار برای فارسی و `en` برای انگلیسی) و **DuckDuckGo** (`ddgs` / `duckduckgo_search` با نمونه تازه در هر فراخوانی + پشتیبان HTML-lite).
  - موتورهای کلیددار/خصوصی: **SearXNG** (`SEARXNG_URL`)، **Brave Search** (`BRAVE_API_KEY`)، **Google CSE** (`GOOGLE_API_KEY`/`GOOGLE_CSE_ID`) و **Bing** (`BING_API_KEY`) همراه با Fallback خودکار.
- **گام ۴.۲ ✅:** اجرای موازی (`asyncio.gather(..., return_exceptions=True)`) با `Timeout` مستقل برای هر موتور و گزارش وضعیت هر موتور (`src/aaip/web/meta_search.py`).
- **گام ۴.۳ ✅:** یکسان‌سازی لینک و حذف تکراری بین‌موتوری با امتیازدهی RRF + اجماع + اعتبار دامنه (`src/aaip/web/url_utils.py`)، نگهبان سخت‌گیرانه **SSRF** (در درخواست اول و هر هاپ ریدایرکت)، استخراج متن اصلی و تاریخ انتشار با گارد Prompt Injection (`src/aaip/web/extractor.py`)، خط فرمان `web_cli.py` و مستندسازی در `docs/08-phase4-multi-engine-web-search-spec.md` (**۷۳ تست `pytest` پاس**).

---

### فاز ۵ — موتور تطبیق اطلاعات (Reconciliation) و موتور محاسبات دقیق (Math Sandbox) ✅ *(تکمیل در دوره ۸)*
**هدف:** حذف توهم عددی و حل سیستماتیک تناقض بین دانش RAG، نتایج وب و دانش داخلی مدل.

- **گام ۵.۱ ✅ — موتور تطبیق اطلاعات (`src/aaip/reconciler/engine.py`):**
  - تطبیق سه‌منبعی (`[RAG]`، `[Web]` و ادعای اختیاری `[Model Internal]`) با نرمال‌سازی واحدها (از جمله `تومان` ↔ `ریال` ۱۰× و `هزار/میلیون/میلیارد`)، تشخیص بازه‌های عددی (`۳۵۰ تا ۵۵۰ وات`)، تشخیص تغییرات جهت‌دار (`از ۹٪ به ۱۰٪`) و مقایسه یکپارچه تاریخ‌های شمسی و میلادی.
  - صدور ۵ وضعیت شفاف مطابق قرارداد `reconcile_facts` فاز ۲: `verified_agreement`، `compatible_scopes`، `internal_document_outdated`/`web_outdated`، `api_deprecated_removed`/`direct_contradiction` و `insufficient_evidence`.
- **گام ۵.۲ ✅ — موتور محاسبات امن و تقویم جلالی (`src/aaip/tools/{calculator,jalali,dispatcher}.py`):**
  - مفسر ایمن AST-only بدون `eval`/`exec`/`sympify` (ایمن در برابر `CVE-2026-55546` و حملات DoS `10**10**10`، `exp(exp(100))`، `factorial(100000)`) با پشتیبانی ارقام فارسی، مالی، آمار، جبر نمادین AST-to-SymPy (`solve`, `diff`, `factor`, `integrate`)، تبدیل واحد و تقویم دقیق نجومی جلالی برکوفسکی.
  - دیسپچر یکپارچه `AAIPToolDispatcher` متصل به هر ۴ ابزار هسته‌ای + مستندسازی در `docs/09-phase5-reconciler-and-calculator-spec.md` (**۹۶ تست `pytest` پاس**).

---

### فاز ۶ — اپلیکیشن کامل چت ادامه‌دار (Backend + رابط کاربری فارسی RTL) ✅ *(تکمیل در دوره ۹)*
**هدف:** تبدیل تمام موتورها به یک اپلیکیشن کاربردی ۱۰۰٪ آنلاین با پنجره گفتگوی ادامه‌دار و تجربه کاربری روان فارسی.

- **گام ۶.۱ ✅ — Backend API (`FastAPI` + Streaming SSE):**
  - مدیریت نشست‌های گفتگو (`SessionStore` JSON اتمی) و حافظه چندنوبتی با جداسازی کامل `assistant_thinking` از پرامپت نوبت بعد.
  - مدیریت هوشمند پنجره کانتکست (`ContextWindowManager`): حفظ پیام‌های اخیر به‌طور کامل + خلاصه‌سازی چرخشی نوبت‌های قدیمی‌تر.
  - استریم ناهمگام SSE (`X-Accel-Buffering: no`, `asyncio.Semaphore` درون Generator) با رویدادهای مجزا: `session`، `thinking`، `tool_call`، `rag_sources`، `web_sources`، `reconciliation`، `calculation`، `answer` و `done`.
  - مدیریت امن آپلود و حذف اسناد RAG (`src/aaip/app/rag_manager.py`: فهرست مجاز پسوند، سقف حجم حین استریم، دفاع Path Traversal POSIX/Windows، چک Magic Bytes و بازسازی اتمی نمایه پس از حذف).
- **گام ۶.۲ ✅ — رابط کاربری فارسی راست‌به‌چپ (RTL Web UI) و استقرار ۱۰۰٪ آنلاین:**
  - پنجره گفتگوی ادامه‌دار با لیست چت‌ها، پوسته تاریک/روشن، فونت `Vazirmatn` و رندرر Markdown ضد-XSS با جداسازی BiDi (`dir="ltr"` روی کد و فرمول).
  - کشوی باز/بسته‌شدنی **«فرآیند تفکر عمیق»** (استریم زنده بلوک `<think>`).
  - ۵ کلید کنترلی برای فعال/غیرفعال‌سازی: `تفکر عمیق`، `جستجوی RAG` (با انتخاب ۱ تا ۳ گام)، `جستجوی وب`، `تطبیق اطلاعات` و `ماشین‌حساب`.
  - آپلود فایل + افزودن متن مستقیم از مرورگر در RAG + نمایش کارت منابع، کارت ماشین‌حساب و گزارش تطبیق + `Dockerfile` (استاندارد Hugging Face Spaces پورت `7860`)، راهنمای Space و نوت‌بوک Colab با تونل HTTPS (`docs/10-phase6-fullstack-web-app-spec.md` — **۱۰۷ تست `pytest` پاس**).

---

### فاز ۷ — ارزیابی نهایی، تست استرس با مثال نقض و دیپلوی (`v1.0.0` — تکمیل‌شده در دوره ۱۰ ✅)
**هدف:** اثبات کیفیت عملی سیستم پیش از نسخه انتشار `v1.0.0`.

- **گام ۷.۱ (تکمیل ✅):** اجرای مجموعه آزمون سرتاسری ۷گیته (`src/aaip/eval/evaluate_e2e_phase7.py` + گزارش خودکار `docs/11-phase7-e2e-stress-and-release-report.md`): فارسی و دستورات `/فکر`/`/مستقیم`، RAG عمیق چندگامی، جستجوی وب + ۱۰ بردار SSRF، ماتریس ۶تایی تطبیق، ماشین‌حساب + تقویم جلالی + ۷ بردار RCE/DoS، تست استرس گفتگوی پیوسته ۱۰ نوبتی (`p50 ≈ 4.8ms`) و ۶ استریم SSE هم‌زمان.
- **گام ۷.۲ (تکمیل ✅):** بهینه‌سازی سرعت/حافظه (`src/aaip/app/cache.py` با کش محدود LRU+TTL و ابطال فوری پس از حذف/آپلود سند با سرعت‌بخشی ~۷ برابری روی RAG) + پایپ‌لاین دو‌مرحله‌ای `GGUF` (`src/aaip/training/export_gguf.py` با ممیزی ضد-LoRA، تبدیل `f16/bf16 ← Q8_0/Q5_K_M/Q4_K_M` و بازرس باینری هدر GGUF) + بک‌اند `GGUFGenerationBackend` (`src/aaip/inference/gguf_backend.py`).
- **گام ۷.۳ (تکمیل ✅):** بسته‌بندی نهایی `v1.0.0`: `Dockerfile` سخت‌سازی‌شده با `HEALTHCHECK` بومی پایتون، `.dockerignore`، `docker-compose.yml` (با پروفایل اختیاری `llama-cpp-server`), ابزار استقرار تک‌دستوری Hugging Face Docker Space با اسکن ضدنشت کلید (`src/aaip/deploy/push_hf_space.py`) و نوت‌بوک جامع آنلاین `notebooks/phase7_full_pipeline_export_and_deploy_colab.ipynb`.
