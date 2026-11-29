"""Official 2026 Hugging Face Hub Model Card Generator & YAML Validator for AAIP.

Follows the Hugging Face Model Release Checklist (2026):
- Declares `language`, `license`, `library_name`, `pipeline_tag`, `base_model`,
  `base_model_relation` (`finetune` or `quantized`), `datasets`, and `tags`.
- Validates the YAML frontmatter with `yaml.safe_load` so malformed YAML can never be uploaded.
- Embeds clean Persian/English model specs, usage snippets, and optional evaluation tables.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

DEFAULT_PHASE1_DATASETS: tuple[str, ...] = (
    "amiralifirouzi/tiny-persian-sft-15k",
    "amiralifirouzi/Persian-SFT-102K",
    "hosseinhimself/persian-alpaca-reasoning-v1",
)

REQUIRED_YAML_KEYS: tuple[str, ...] = (
    "language",
    "license",
    "library_name",
    "pipeline_tag",
    "base_model",
    "base_model_relation",
)


def build_model_card_metadata(
    *,
    stage: str = "phase1",
    base_model: str = "Qwen/Qwen2.5-0.5B-Instruct",
    precision_tag: str = "bf16",
    relation: str = "finetune",
    datasets: list[str] | tuple[str, ...] | None = None,
    extra_tags: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Build Hub-compliant YAML frontmatter metadata dict."""
    norm_stage = stage.strip().lower()
    if norm_stage not in {"phase1", "phase2", "gguf"}:
        raise ValueError(f"Unsupported stage {stage!r}. Expected 'phase1', 'phase2', or 'gguf'.")
    norm_rel = relation.strip().lower()
    if norm_rel not in {"finetune", "quantized", "adapter", "merge"}:
        raise ValueError(f"Unsupported base_model_relation {relation!r}.")

    is_gguf = norm_stage == "gguf" or norm_rel == "quantized"
    tags = ["aaip", "persian", "farsi", "qwen2.5", "reasoning", "deep-thinking"]
    if norm_stage == "phase2":
        tags.extend(["tool-calling", "rag", "reconciliation", "function-calling"])
    if is_gguf:
        tags.extend(["gguf", "llama.cpp", "cpu-inference"])
    else:
        tags.append(precision_tag.lower())
    if extra_tags:
        for t in extra_tags:
            clean = str(t).strip()
            if clean and clean not in tags:
                tags.append(clean)

    ds_list = list(datasets) if datasets is not None else list(DEFAULT_PHASE1_DATASETS)

    meta: dict[str, Any] = {
        "language": ["fa", "en"],
        "license": "apache-2.0",
        "library_name": "gguf" if is_gguf else "transformers",
        "pipeline_tag": "text-generation",
        "base_model": base_model,
        "base_model_relation": norm_rel,
        "tags": tags,
    }
    if ds_list:
        meta["datasets"] = ds_list
    return meta


def validate_model_card_markdown(markdown_text: str) -> dict[str, Any]:
    """Parse and validate YAML frontmatter of a Hugging Face Model Card README.md."""
    if not markdown_text.startswith("---\n"):
        raise ValueError("Model card must begin with YAML frontmatter delimiter '---'.")
    end_idx = markdown_text.find("\n---\n", 4)
    if end_idx == -1:
        raise ValueError("Model card YAML frontmatter closing delimiter '---' not found.")

    raw_yaml = markdown_text[4:end_idx]
    parsed = yaml.safe_load(raw_yaml)
    if not isinstance(parsed, dict):
        raise ValueError("Model card YAML frontmatter did not parse to a mapping.")

    missing = [k for k in REQUIRED_YAML_KEYS if not parsed.get(k)]
    if missing:
        raise ValueError(f"Model card YAML missing required Hugging Face Hub keys: {missing}")
    if "fa" not in (parsed.get("language") or []):
        raise ValueError("Model card must include Persian ISO code 'fa' in `language`.")
    return parsed


def generate_model_card_markdown(
    *,
    model_name: str,
    stage: str = "phase1",
    base_model: str = "Qwen/Qwen2.5-0.5B-Instruct",
    precision_tag: str = "bf16",
    relation: str = "finetune",
    datasets: list[str] | tuple[str, ...] | None = None,
    eval_markdown: str | None = None,
    repo_url: str = "https://github.com/alisport1384/AAIP",
) -> str:
    """Render a complete, YAML-validated Hugging Face Model Card in Persian & English."""
    meta = build_model_card_metadata(
        stage=stage,
        base_model=base_model,
        precision_tag=precision_tag,
        relation=relation,
        datasets=datasets,
    )
    yaml_block = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True).strip()

    stage_title = {
        "phase1": "مرحله ۱ — فارسی روان، تفکر عمیق (`<think>`) و گفتگوی چندنوبتی (`AAIP-v1`)",
        "phase2": "مرحله ۲ — فراخوانی ابزار Qwen2.5، پایبندی RAG، تطبیق و ماشین‌حساب (`AAIP-v2`)",
        "gguf": "نسخه کوانتایزشده `GGUF` (`llama.cpp`) برای اجرای سریع روی CPU",
    }[stage.strip().lower()]

    usage_block = (
        f"""```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_id = "{model_name}"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.{"bfloat16" if precision_tag == "bf16" else "float16"}, device_map="auto")

messages = [
    {{"role": "system", "content": "تو دستیار هوشمند فارسی‌زبان AAIP هستی. برای مسائل تحلیلی ابتدا درون <think>...</think> به فارسی فکر کن."}},
    {{"role": "user", "content": "یک چوب و یک توپ با هم ۱۱۰ هزار تومان قیمت دارند. چوب ۱۰۰ هزار تومان از توپ گران‌تر است. قیمت توپ چقدر است؟"}},
]
prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=384, temperature=0.6, top_p=0.95)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```"""
        if stage.strip().lower() != "gguf"
        else f"""```bash
# اجرای سریع با llama.cpp یا وب‌اپلیکیشن AAIP:
AAIP_BACKEND=gguf AAIP_GGUF_MODEL_PATH=./aaip-qwen2.5-0.5b-Q8_0.gguf \\
    PYTHONPATH=src python3 -m aaip.app --host 0.0.0.0 --port 7860
```"""
    )

    sections = [
        "---",
        yaml_block,
        "---",
        "",
        f"# {model_name}",
        "",
        f"مدل **{model_name}** خروجی رسمی پروژه متن‌باز **[AAIP]({repo_url})** روی پایه `{base_model}` است.",
        "",
        f"- **مرحله آموزش / نوع خروجی:** {stage_title}",
        f"- **دقت عددی / قالب:** `{precision_tag}`",
        "- **پروتکل تفکر عمیق:** تفکیک شفاف استدلال فارسی درون `<think>...</think>` از پاسخ نهایی کاربر (پشتیبانی از حالت خودکار و دستورات `/فکر` و `/مستقیم`).",
        "- **اتصال به اپلیکیشن کامل AAIP:** سازگار مستقیم با موتور RAG عمیق فارسی، جستجوی چندموتوره وب، تطبیق اطلاعات و ماشین‌حساب امن AST/SymPy.",
        "",
        "## نحوه استفاده (Quickstart)",
        "",
        usage_block,
        "",
    ]

    if eval_markdown and eval_markdown.strip():
        sections.extend(
            [
                "## نتایج ارزیابی قبل و بعد از آموزش (Evaluation)",
                "",
                eval_markdown.strip(),
                "",
            ]
        )

    sections.extend(
        [
            "## محدودیت‌ها و ایمنی",
            "",
            "- این مدل `0.5B` برای پاسخ‌گویی به داده‌های زنده وب، اسناد سازمانی و محاسبات عددی دقیق باید همراه با ابزارهای اپلیکیشن AAIP (`rag_search`, `web_search`, `reconcile_facts`, `calculate`) اجرا شود.",
            f"- کد کامل آموزش، ارزیابی، تست‌های مثال نقض و وب‌اپ فارسی در مخزن رسمی: {repo_url}",
            "",
        ]
    )

    text = "\n".join(sections)
    validate_model_card_markdown(text)
    return text


def write_and_validate_model_card(
    output_dir: str | Path,
    *,
    model_name: str,
    stage: str = "phase1",
    base_model: str = "Qwen/Qwen2.5-0.5B-Instruct",
    precision_tag: str = "bf16",
    relation: str = "finetune",
    datasets: list[str] | tuple[str, ...] | None = None,
    eval_markdown: str | None = None,
) -> Path:
    """Write a Hub-validated README.md Model Card inside `output_dir`."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    card_text = generate_model_card_markdown(
        model_name=model_name,
        stage=stage,
        base_model=base_model,
        precision_tag=precision_tag,
        relation=relation,
        datasets=datasets,
        eval_markdown=eval_markdown,
    )
    readme_path = out / "README.md"
    readme_path.write_text(card_text, encoding="utf-8")
    return readme_path
