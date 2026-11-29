---
title: AAIP Persian Deep-Thinking Assistant
emoji: 🧠
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# استقرار ۱۰۰٪ آنلاین AAIP روی Hugging Face Spaces (بدون نیاز به کامپیوتر محلی)

این فایل دقیقاً مطابق استاندارد **Docker SDK** در Hugging Face Spaces تنظیم شده است (`sdk: docker` و `app_port: 7860`).

## مراحل استقرار تمام‌آنلاین از طریق مرورگر

1. وارد حساب کاربری خود در [huggingface.co/spaces](https://huggingface.co/spaces) شوید و روی **Create new Space** کلیک کنید.
2. نام دلخواه (مثلاً `aaip-persian-assistant`) را انتخاب کرده و **SDK** را روی **Docker** (قالب Blank) و سخت‌افزار را روی **CPU basic (رایگان)** قرار دهید.
3. فایل‌های مخزن `alisport1384/AAIP` (`Dockerfile`, `requirements-app.txt`, `pyproject.toml`, پوشه `src/` و `docs/`) را از طریق اتصال مستقیم GitHub یا آپلود مرورگری در Space قرار دهید، و بالای `README.md` خود Space بلوک YAML ابتدای همین سند را قرار دهید.
4. *(اختیاری — برای اتصال مدل زبان)* در بخش **Settings → Variables and secrets** متغیرهای زیر را می‌توانید اضافه کنید:
   - حالت پیش‌فرض (`AAIP_BACKEND=auto`): بدون نیاز به GPU و بدون کلید API، تمام ۴ ابزار (RAG عمیق، جستجوی چندموتوره وب، تطبیق اطلاعات، ماشین‌حساب امن و تفکر شفاف) فوراً اجرا می‌شوند.
   - اتصال مدل سبک `GGUF` روی CPU (`AAIP_BACKEND=gguf` و `AAIP_GGUF_MODEL_PATH=/path/to/model.gguf`).
   - اتصال به مدل ادغام‌شده Hugging Face (`AAIP_BACKEND=huggingface` و `AAIP_MODEL_PATH=<user>/AAIP-Qwen2.5-0.5B-v2-bf16`).
   - اتصال به API مدل ابری (OpenRouter / HF Inference / vLLM):
     - `AAIP_BACKEND=openai_compatible`
     - `AAIP_LLM_BASE_URL=https://...`
     - `AAIP_LLM_MODEL=...`
     - `AAIP_LLM_API_KEY=...` (به‌صورت Secret ثبت شود)
   - اتصال به موتورهای جستجوی کلیددار (اختیاری؛ ویکی‌پدیا و DuckDuckGo بدون کلید فعال‌اند):
     - `BRAVE_API_KEY`, `SEARXNG_URL`, `GOOGLE_API_KEY`, `GOOGLE_CSE_ID`, `BING_API_KEY`
5. همچنین می‌توانید کل این استقرار را به‌صورت خودکار و تک‌دستوری با ابزار `python3 -m aaip.deploy.push_hf_space --repo-id <user>/aaip-assistant` (با متغیر محیطی `HF_TOKEN`) انجام دهید.
6. پس از اتمام Build، اپلیکیشن فارسی راست‌به‌چپ AAIP نسخه `v1.0.0` روی آدرس عمومی Space شما در دسترس خواهد بود.
