# راهنمای عملیات و اجرای نهایی سیستم Ultimate End-to-End AAIP (`v2.0.0`)

این سند نقشه عملیاتی اجرای کامل سیستم **AAIP Epistemic Ultimate End-to-End** (فازهای ۰ تا ۹، سازگار کامل با **پردازنده‌های ۳۲ بیتی و ۶۴ بیتی** و **۱۰۰٪ خصوصی در Hugging Face**) را به زبان ساده و مرحله‌به‌مرحله شرح می‌دهد.

---

## ۱. خلاصه معماری کم‌حجم و ۳۲-بیت-امن
| مؤلفه | مدل / موتور | حجم دیسک / رم | وضعیت حریم خصوصی |
|---|---|---|---|
| **هسته یکپارچه (`AAIP-Epistemic-Core`)** | ادغام روی `AAIP-Qwen2.5-0.5B-v1` (۰ MB حجم اضافه) | GGUF `Q4_K_M` ≈ **۳۹۰ MB** / `Q8_0` ≈ **۵۳۰ MB** | **Private** در HF |
| **آداپتور نقاد خصمانه (`Adversarial-DoRA r=8`)** | ادغام‌نشده (PEFT + `llama.cpp` GGUF LoRA) | فقط **۲.۵ تا ۶.۵ MB** | **Private** در HF |
| **مخزن کشف دوقلو (`DialecticalVault`)** | `SQLite3 FTS5 + Float16 BLOB` + RAM `catalog.json` | زیر **۴.۵ MB** به ازای ۱٬۰۰۰ کارت (۰ KB وابستگی ۶۴-بیتی) | **Private Dataset** در HF |
| **سندباکس آفلاین `bash`** | دوسطحی (`bwrap` یا `restricted_subprocess` ۳۲ بیتی) | ۰ MB وابستگی | کاملاً آفلاین بدون توکن |
| **مجموع رم اجرا روی CPU ۳۲ بیتی** | `llama-server` + FastAPI + SQLite Vault | **زیر ۷۵۰ MB** (کاملاً امن زیر سقف ۲–۳ GB) | لوکال یا Space خصوصی |

---

## ۲. گام اول (به محض باز شدن سهمیه رایگان Colab T4): آموزش فاز ۶ و فاز ۷
۱. فایل **`notebooks/epistemic_phase6_phase7_colab_t4.ipynb`** را در Google Colab باز کنید و Runtime را روی **T4 GPU** بگذارید.
۲. در سلول ۲، مسیر مدل فارسی تاییدشده فاز ۱ شما روی Google Drive به‌صورت خودکار تنظیم شده است:
   - `/content/drive/MyDrive/AAIP_Phase1/merged/merged_fp16`
   - `/content/drive/MyDrive/AAIP_Phase1/data/train.jsonl` (برای حفظ ≥۳۵٪ Replay فارسی)
۳. در صورت تمایل به آپلود مستقیم در مخازن **کاملاً خصوصی (`private=True`)** هاگینگ‌فیس، توکن `HF_TOKEN` را در Colab Secrets بگذارید و نام ریپوهای خصوصی را در سلول ۲ وارد کنید.
۴. کل نوت‌بوک را اجرا کنید. ترتیب خودکار اجرا:
   - **سلول ۳ (فاز ۵):** ساخت و راستی‌آزمایی دیتاست ۸ مهارته هسته + ۱۶ جفت DPO نقادی خصمانه (با ۰٪ نشت Golden-250).
   - **سلول ۴ (فاز ۶):** آموزش `AAIP-Epistemic-Core` (LoRA r=16) و ادغام دقیق fp32 → fp16.
   - **سلول ۵ (فاز ۷):** آموزش **`Adversarial-DoRA (r=8)`** با SFT + DPO بدون مصرف VRAM اضافی (`ref_model=None`).
   - **سلول ۶ (گیت Golden-250):** ارزیابی خودکار `aaip.eval.golden_250_runner` و ثبت گزارش Go/No-Go در Drive.
   - **سلول ۷ (خروجی ۳۲-بیتی GGUF):** تولید `aaip-epistemic-core-0.5b-q4_k_m.gguf`، `q8_0.gguf` و `AAIP-Adversarial-DoRA-r8-f16.gguf`.
   - **سلول ۸ (آپلود خصوصی):** ارسال امن به مخازن **Private** هاگینگ‌فیس.

---

## ۳. گام دوم: اجرای محلی روی پردازنده ۳۲ بیتی یا ۶۴ بیتی (با کمتر از ۷۵۰ MB رم)
پس از دانلود فایل‌های GGUF از Google Drive یا مخزن خصوصی HF، کافی است دستور زیر را اجرا کنید:

```bash
CORE_GGUF=./models/aaip-epistemic-core-0.5b-q4_k_m.gguf \
ADV_LORA_GGUF=./models/AAIP-Adversarial-DoRA-r8-f16.gguf \
AAIP_DISCOVERY_DRY_RUN=true \
./scripts/run_32bit_local.sh
```
- رابط فارسی در `http://localhost:7860` باز می‌شود.
- از منوی بالای صفحه می‌توانید بین ۴ حالت جابه‌جا شوید:
  1. **⚡ چت کلاسیک AAIP**
  2. **🛡️ حلقه معرفتی (۱۵ گامه)** — اجرای موازی ابزارهای خواندنی + دکمه توقف `Stop` + `ask_user`
  3. **⚔️ نقادی خصمانه (DoRA)** — فعال‌سازی نقش Counter-Skeptic (بدون مجوز نوشتن در مخزن)
  4. **🔬 کشف دوقلو (۶ گامه)** — مناظره Mirror 1 vs Mirror 2، ممیزی قطعی `<v_quote>`، داور جابه‌جا-میانگین‌گیر و ثبت در مخزن کشف.

---

## ۴. گام سوم: استقرار خصوصی روی Hugging Face Space و عبور از فاز ۸ به فاز ۹
۱. ابتدا تست خشک باندل دیپلوی (شامل `Dockerfile`، `src/`، `docs/`، `configs/`، `eval/` و اسکن امنیتی صفر-توکن):
```bash
PYTHONPATH=src python3 -m aaip.deploy.push_hf_space --repo-id YOUR_USER/aaip-epistemic-private --dry-run
```
۲. انتشار **۱۰۰٪ خصوصی (`--private` پیش‌فرض است!)**:
```bash
HF_TOKEN=... PYTHONPATH=src python3 -m aaip.deploy.push_hf_space --repo-id YOUR_USER/aaip-epistemic-private
```
۳. در تنظیمات Space خصوصی خود (`Settings -> Variables & Secrets`) این مقادیر را بگذارید:
   - **Secrets (محرمانه):** `HF_VAULT_TOKEN` (توکن Write به دیتاست خصوصی مخزن دانش) و در صورت نیاز `HF_TOKEN`.
   - **Variables:** `HF_VAULT_REPO_ID=YOUR_USER/aaip-private-vault` و در ابتدای فاز ۸ مقدار `AAIP_DISCOVERY_DRY_RUN=true`.
۴. **آنلاک فاز ۹ (تبدیل به ثبت زنده در مخزن):**
   - وارد تب **«مخزن کشف»** در رابط وب شوید و دکمه **«تست گیت فاز ۹»** (`POST /api/epistemic/unlock-gate`) را بزنید.
   - پس از مشاهده تاییدیه سبز (`phase0_sha256_locks_ok: true`، `test_a_false_premise_and_short_circuit_ok: true`، `test_b_v_quote_firewall_ok: true`) و بررسی لاگ آزمایشی `GET /api/vault/dry-run-log`، متغیر محیطی را به **`AAIP_DISCOVERY_DRY_RUN=false`** تغییر دهید تا سیستم وارد حالت خودآموز زنده (فاز ۹) شود.
