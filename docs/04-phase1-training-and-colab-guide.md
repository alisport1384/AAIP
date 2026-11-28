# سند ۰۴ — راهنمای فنی آموزش LoRA فاز ۱، ادغام `bf16/fp16` و اجرای آنلاین روی Colab / Kaggle

این سند مستندات مهندسی **گام ۱.۲ (دوره ۳)** است و توضیح می‌دهد چرا معماری آموزش فاز ۱ به این شکل طراحی شده و چگونه می‌توان آن را بدون سرور خصوصی روی **Google Colab** یا **Kaggle** اجرا کرد.

---

## ۱. یافته‌های سرچ وب و باگ‌های جلوگیری‌شده در گام ۱.۲

پیش از نوشتن کد آموزش در دوره ۳، مستندات رسمی ۲۰۲۵–۲۰۲۶ کتابخانه‌های `TRL`، `Transformers`، `PEFT` و فایل واقعی `tokenizer_config.json` مدل `Qwen/Qwen2.5-0.5B-Instruct` بررسی شد و ۴ باگ بحرانی پیش از اجرا شناسایی و حذف شدند:

1. **باگ حذف `DataCollatorForCompletionOnlyLM` در TRL جدید و نبود `{% generation %}` در Qwen2.5:**
   - در نسخه‌های جدید TRL (`0.20+` تا `0.29`) کلاس `DataCollatorForCompletionOnlyLM` حذف شده است.
   - پرچم `assistant_only_loss=True` در TRL نیازمند وجود تگ `{% generation %}` در `chat_template` مدل است، اما بررسی مستقیم `tokenizer_config.json` رسمی `Qwen/Qwen2.5-0.5B-Instruct` تأیید کرد که قالب رسمی Qwen2.5 این تگ را ندارد.
   - **راه‌حل AAIP (`src/aaip/training/loss_masking.py`):** پیاده‌سازی دقیق و مستقل از نسخه TRL با ثبت دقیق بازه‌های کاراکتری `(start, end)` هر پاسخ دستیار (`{content}<|im_end|>`) هنگام رندر ChatML رسمی و نگاشت یک‌باره با `return_offsets_mapping=True` (و Fallback مطمئن برای توکنایزرهای Slow). این روش:
     - از خطای مرزی BPE جلوگیری می‌کند؛
     - در برابر Prompt Injection (نوشتن `<|im_start|>assistant` توسط کاربر داخل پیامش) ۱۰۰٪ مصون است؛
     - در مکالمات چندنوبتی روی **تمام** نوبت‌های دستیار آموزش می‌دهد و تمام نوبت‌های `system` و `user` را به `-100` ماسک می‌کند؛
     - نمونه‌های بلندتر از `max_length` را **حذف** می‌کند تا هرگز `</think>` یا پایان پاسخ دستیار قطع نشود.

2. **باگ خراب‌کردن توکن توقف (`<|im_end|>`) هنگام ست‌کردن `pad_token = eos_token`:**
   - در `tokenizer_config.json` رسمی `Qwen/Qwen2.5-0.5B-Instruct` توکن پدینگ به‌صورت پیش‌فرض **`<|endoftext|>` (ID: 151643)** و توکن پایان پاسخ **`<|im_end|>` (ID: 151645)** است و از هم جدا هستند.
   - کپی کورکورانه `tokenizer.pad_token = tokenizer.eos_token` باعث می‌شود توکن `<|im_end|>` با پدینگ قاطی و ماسک شود و مدل یاد نگیرد کجا پاسخ را تمام کند.
   - **راه‌حل AAIP (`ensure_qwen_pad_token`):** حفظ قطعی `<|endoftext|>` به‌عنوان `pad_token` و آموزش صریح `<|im_end|>` در پایان هر نوبت دستیار.

3. **باگ `bf16` روی T4/P100 و باگ `gradient_checkpointing` همراه با LoRA:**
   - `src/aaip/training/precision.py` به جای اعتماد به `torch.cuda.is_bf16_supported()` (که روی T4 با شبیه‌سازی کاذب `True` می‌دهد)، مستقیماً `compute_capability >= 8` را چک می‌کند:
     - روی **L4 / A100 / H100 (`sm >= 80`)**: لود در `bfloat16` + `bf16=True`.
     - روی **T4 / P100 (`sm < 80`)**: لود پایه ۰.۵B در `float32` (~۲GB VRAM) + `fp16=True` (AMP با وزن مرجع `fp32` برای جلوگیری از فروپاشی `systemsystem...`).
     - روی **CPU**: `float32` فقط برای Smoke Test.
   - هنگام فعال‌بودن `gradient_checkpointing` روی مدل PEFT LoRA، متد `model.enable_input_require_grads()` به‌طور خودکار صدا زده می‌شود تا خطای `does not require grad` رخ ندهد.

4. **باگ افت دقت هنگام Merge در ۱۶ بیت و خطای سایز خروجی:**
   - `src/aaip/training/merge_export.py` ابتدا ادغام `W + (alpha/r) * B @ A` را در دقت کامل **`float32`** انجام می‌دهد، صحت عددی (صفر بودن `NaN`/`Inf` و اختلاف Logit قبل و بعد از Merge زیر `1e-3`) را چک می‌کند، سپس دو کپی مستقل در فرمت‌های **`bfloat16`** و **`float16`** (`safetensors`) خروجی می‌گیرد و اندازه فایل خروجی را کنترل می‌کند (~۰.۹ تا ۱.۱ گیگابایت).

---

## ۲. نقشه ماژول‌های گام ۱.۲

| فایل | نقش |
| :--- | :--- |
| `src/aaip/training/precision.py` | تشخیص سخت‌افزاری امن `bf16` / `fp32+fp16 AMP` / `CPU` |
| `src/aaip/training/loss_masking.py` | رندر ChatML رسمی Qwen2.5 + ماسک دقیق Assistant-Only (`-100`) + Collator |
| `src/aaip/training/prepare_phase1_data.py` | CLI ساخت دیتاست پاک‌سازی‌شده `train.jsonl` / `val.jsonl` (+ حالت `--smoke-test`) |
| `src/aaip/training/train_sft.py` | CLI آموزش LoRA با Auto-Resume و سازگاری کامل `transformers 4.46–5.x` |
| `src/aaip/training/merge_export.py` | ادغام LoRA در `fp32` و خروجی استاندارد `bf16` و `fp16` + اعتبارسنجی Logits و NaN |
| `src/aaip/eval/evaluate_phase1.py` | ارزیابی خودکار بنچمارک ۳۰تایی (Base در برابر AAIP-v1) و تولید گزارش Markdown |
| `notebooks/phase1_train_colab_kaggle.ipynb` | نوت‌بوک یک‌کلیکه برای اجرا روی Google Colab و Kaggle بدون سرور خصوصی |

---

## ۳. راهنمای سریع اجرا روی Google Colab یا Kaggle (گام ۱.۳)

### روش ۱: اجرای یک‌کلیکه با نوت‌بوک (پیشنهادی)
1. فایل [`notebooks/phase1_train_colab_kaggle.ipynb`](../notebooks/phase1_train_colab_kaggle.ipynb) را در **Google Colab** (Runtime → Change runtime type → **T4 GPU**) یا **Kaggle Notebooks** (Accelerator → **GPU T4 x2 / P100**) باز کنید.
2. سلول‌ها را به ترتیب ۱ تا ۸ اجرا کنید:
   - در Colab، مسیر `MyDrive/AAIP_Phase1` مونت می‌شود تا Checkpointها در صورت قطع سشن حفظ شوند و با `--resume-from-checkpoint auto` آموزش از ادامه از سر گرفته شود.
   - در صورت تمایل به ذخیره مدل نهایی روی Hugging Face Hub، فقط مقدار `HF_REPO_PREFIX` را در سلول ۳ پر کنید تا توکن به‌صورت امن با `getpass` دریافت شود.

### روش ۲: اجرای CLI (مثلاً روی Modal یا سیستم دارای GPU)

```bash
# ۱. آماده‌سازی دیتاست فارسی و تفکر
PYTHONPATH=src python -m aaip.training.prepare_phase1_data \
  --config configs/phase1_persian_thinking.yaml \
  --output-dir data/processed/phase1 \
  --use-hf-tokenizer

# ۲. آموزش LoRA با Auto-Resume و تشخیص خودکار دقت عددی
PYTHONPATH=src python -m aaip.training.train_sft \
  --config configs/phase1_persian_thinking.yaml \
  --train-file data/processed/phase1/train.jsonl \
  --val-file data/processed/phase1/val.jsonl \
  --output-dir outputs/phase1-lora \
  --precision auto \
  --resume-from-checkpoint auto

# ۳. ادغام و خروجی هم‌زمان bf16 و fp16
PYTHONPATH=src python -m aaip.training.merge_export \
  --base-model Qwen/Qwen2.5-0.5B-Instruct \
  --adapter-dir outputs/phase1-lora/adapter_final \
  --output-root outputs/phase1-merged \
  --dtypes bfloat16 float16

# ۴. ارزیابی مقایسه‌ای Base در برابر AAIP-v1
PYTHONPATH=src python -m aaip.eval.evaluate_phase1 \
  --benchmark eval/phase1_persian_thinking_benchmark.jsonl \
  --base-model Qwen/Qwen2.5-0.5B-Instruct \
  --finetuned-model outputs/phase1-merged/merged_bf16 \
  --output-dir outputs/phase1-eval
```
