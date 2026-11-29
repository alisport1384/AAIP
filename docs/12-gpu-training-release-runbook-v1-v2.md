# سند ۱۲ — راهنمای عملیاتی اجرای آموزش GPU، گیت انتشار و اتصال `AAIP-v1` / `AAIP-v2` (گام‌های ۱.۴ و ۲.۵)

این سند راهنمای گام‌به‌گام و بدون ابهام برای اجرای دو گام نهایی GPU در نقشه راه (`گام ۱.۴` و `گام ۲.۵`) به‌صورت **۱۰۰٪ آنلاین (Google Colab یا Kaggle — بدون نیاز به سیستم شخصی)**، ارزیابی خودکار قبل/بعد، تولید `Model Card` استاندارد Hugging Face Hub و اتصال مدل فاین‌تیون‌شده به وب‌اپلیکیشن `AAIP v1.0.0` است.

---

## ۱. چرا آموزش واقعی GPU در محیط سندباکس چت اجرا نشد؟
ممیزی سخت‌افزاری محیط اجرایی نشان داد محیط فعلی دارای **۰ GPU و `1.9 GiB` رم (با `0B` Swap)** است. بارگذاری پایه `Qwen/Qwen2.5-0.5B-Instruct` در `fp32` به تنهایی ~`2.0 GB` رم مصرف می‌کند و اجرای آموزش واقعی روی این محیط منجر به `OOM` قطعی می‌شود (مثال نقض #۱ در سند ۰۱). بنابراین کل کد، نوت‌بوک‌های تک‌کلیکه، گیت‌های انتشار و محافظ‌های ۲۰۲۶ (مثل رفع تداخل `torchao` در Colab) آماده شده‌اند تا در **کمتر از ۳۰–۴۵ دقیقه روی Colab T4 رایگان** اجرا شوند.

---

## ۲. گام ۱.۴ — آموزش آنلاین و انتشار `AAIP-Qwen2.5-0.5B-v1` (فارسی روان + تفکر عمیق)

1. نوت‌بوک [`notebooks/phase1_train_colab_kaggle.ipynb`](../notebooks/phase1_train_colab_kaggle.ipynb) را در **Google Colab** (با Runtime: `T4 GPU` یا `L4`/`A100`) یا **Kaggle** (`GPU T4`) باز کنید.
2. سلول‌های ۱ تا ۷ را به ترتیب اجرا کنید:
   - **سلول ۲ (رفع باگ ۲۰۲۶ Colab):** ابتدا `pip uninstall -y torchao` اجرا می‌شود تا نسخه قدیمی پیش‌نصب Colab باعث `ImportError` در `transformers/peft` نشود.
   - **سلول ۴:** ساخت دیتاست پاک‌سازی‌شده فارسی + بوستر تفکر عمیق (`prepare_phase1_data.py`).
   - **سلول ۵:** آموزش LoRA تک-GPU (`CUDA_VISIBLE_DEVICES=0`) با **Assistant-Only Loss Masking** و ذخیره خودکار در Google Drive (`--resume-from-checkpoint auto`).
   - **سلول ۶:** ادغام وزن‌ها در `fp32` ← خروجی `merged_bf16` و `merged_fp16` همراه با **تولید خودکار `README.md` Model Card معتبر Hugging Face** (`src/aaip/training/model_card.py`).
   - **سلول ۷:** ارزیابی مقایسه‌ای مدل پایه در برابر `AAIP-v1` روی بنچمارک ۳۰تایی (با آزادسازی خودکار VRAM بین دو مدل) + اجرای **گیت خودکار انتشار (`src/aaip/eval/release_gate.py --stage phase1`)** و صدور گواهی `release_certificate_v1.md`.

### معیارهای گیت انتشار گام ۱.۴ (`Base` ← `AAIP-v1`)
| معیار | شرط قبولی خودکار |
| :--- | :--- |
| بهبود نرخ قبولی ساختاری کل | `v1 >= base` و `v1 >= 70%` |
| خلوص فارسی درون `<think>` | `v1 >= base` و `v1 >= 75%` |
| سلامت تگ‌های `<think>...</think>` | `>= 90%` |
| عدم نشت CJK و عدم حلقه تکرار | هر دو `>= 95%` |
| خلوص نگارش فارسی (≥۷۰٪) | `v1 >= base` و `v1 >= 85%` |

---

## ۳. گام ۲.۵ — آموزش مرحله دوم روی `AAIP-v1` و انتشار `AAIP-Qwen2.5-0.5B-v2` + `GGUF`

1. نوت‌بوک [`notebooks/phase2_train_colab_kaggle.ipynb`](../notebooks/phase2_train_colab_kaggle.ipynb) را در همان محیط Colab/Kaggle باز کنید.
2. **سلول ۳** به‌صورت خودکار مدل ادغام‌شده `AAIP-v1` و فایل Replay فاز ۱ را از Google Drive پیدا می‌کند.
3. **سلول ۴:** ساخت دیتاست فاز ۲ با **۳۰٪ Replay ضد‌فراموشی از فاز ۱**.
4. **سلول ۵:** اجرای `train_sft.py --config configs/phase2_tool_grounding.yaml --base-model "{V1_MODEL_PATH}"` (با قابلیت جدید `--base-model` بدون نیاز به ویرایش دستی YAML).
5. **سلول ۶:** ادغام در `fp32` ← خروجی `bf16`/`fp16` + Model Card مرحله ۲.
6. **سلول ۷ (دو ارزیابی + گیت ضدفراموشی):**
   - مقایسه `v1` در برابر `v2` روی بنچمارک ۲۴تایی ابزارها، ارجاع RAG و تطبیق (`evaluate_phase2.py`).
   - بررسی **ضدفراموشی فاز ۱** روی بنچمارک ۳۰تایی (`evaluate_phase1.py`) و تأیید حفظ حداقل **۹۴٪** کیفیت فارسی و تفکر `v1` در `v2` توسط `release_gate.py --stage phase2`.
7. **سلول ۸:** تبدیل دو‌مرحله‌ای `llama.cpp` به `GGUF` (`f16` ← `Q8_0` ~۵۳۰MB و `Q4_K_M` ~۳۳۰MB) همراه با ممیزی باینری هدر و تولید Model Card نسخه GGUF.

---

## ۴. اتصال مدل نهایی (`AAIP-v1` / `AAIP-v2` / `GGUF`) به وب‌اپلیکیشن `AAIP v1.0.0`

پس از اتمام آموزش، بدون هیچ تغییر در کد اپلیکیشن، صرفاً با تنظیم متغیرهای محیطی مدل را به وب‌اپلیکیشن متصل کنید:

```bash
# الف) اتصال نسخه Hugging Face (روی GPU یا Hugging Face Space GPU)
AAIP_BACKEND=huggingface \
AAIP_MODEL_PATH=<your-hf-user>/AAIP-Qwen2.5-0.5B-v2-bf16 \
PYTHONPATH=src python3 -m aaip.app --host 0.0.0.0 --port 7860

# ب) اتصال نسخه سبک GGUF (اجرای سریع روی CPU رایگان یا Docker Compose)
AAIP_BACKEND=gguf \
AAIP_GGUF_MODEL_PATH=./models/aaip-qwen2.5-0.5b-Q8_0.gguf \
PYTHONPATH=src python3 -m aaip.app --host 0.0.0.0 --port 7860

# ج) اتصال از طریق سرور OpenAI-Compatible (vLLM / llama-server / HF Inference Endpoint)
AAIP_BACKEND=openai_compatible \
AAIP_LLM_BASE_URL=https://your-endpoint/v1 \
AAIP_LLM_MODEL=AAIP-Qwen2.5-0.5B-v2 \
AAIP_LLM_API_KEY=... \
PYTHONPATH=src python3 -m aaip.app --host 0.0.0.0 --port 7860
```
