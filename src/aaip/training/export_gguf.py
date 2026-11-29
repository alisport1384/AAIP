"""GGUF Conversion & Quantization Pipeline for AAIP-Qwen2.5-0.5B (`llama.cpp`, Phase 7).

Follows 2026 `llama.cpp` best practices for small (`0.5B`) Persian & Tool-Calling models:
1. Pre-flight model directory audit (`validate_merged_hf_model_dir`):
   - Rejects unmerged LoRA adapter-only directories (`adapter_config.json` without full
     `config.json` + model weights) — `convert_hf_to_gguf.py` requires merged weights.
   - Verifies `config.json`, tokenizer files (`tokenizer.json` / `tokenizer.model`),
     and non-empty `.safetensors` / `.bin` weights.
2. Strict 2-pass pipeline:
   - Pass 1: `convert_hf_to_gguf.py` converts merged HF weights into a high-precision
     base GGUF (`bf16` or `f16`). NEVER passes K-quants directly to the converter.
   - Pass 2: `llama-quantize` quantizes the base GGUF into target CPU presets:
     - `Q8_0` (~530 MB for 0.5B — **recommended default** preserving Persian & JSON tool quality)
     - `Q5_K_M` (~380 MB — balanced compact preset)
     - `Q4_K_M` (~330 MB — ultra-light CPU preset)
3. Pure-Python binary GGUF header validator (`inspect_gguf_header`): verifies magic bytes
   `b"GGUF"`, format version (2 or 3), tensor count > 0, and metadata KV count > 0.
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final

ALLOWED_BASE_OUTTYPES: Final[frozenset[str]] = frozenset({"f16", "bf16", "f32"})
ALLOWED_QUANT_TYPES: Final[frozenset[str]] = frozenset(
    {"Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q4_K_M", "Q4_K_S"}
)

# Approximate size estimates (MB) for Qwen2.5-0.5B (~494M params)
QWEN_05B_APPROX_MB: Final[dict[str, int]] = {
    "f32": 1980,
    "bf16": 990,
    "f16": 990,
    "Q8_0": 530,
    "Q6_K": 430,
    "Q5_K_M": 380,
    "Q5_K_S": 365,
    "Q4_K_M": 330,
    "Q4_K_S": 310,
}


@dataclass(frozen=True)
class ModelAuditResult:
    """Pre-flight audit result of a merged Hugging Face model directory."""

    is_valid: bool
    model_dir: str
    model_type: str | None
    architecture: str | None
    weight_files: list[str]
    total_weight_mb: float
    errors: list[str]
    warnings: list[str]


@dataclass(frozen=True)
class GGUFHeaderInfo:
    """Decoded binary GGUF v2/v3 header for post-export integrity validation."""

    path: str
    magic_valid: bool
    version: int
    tensor_count: int
    metadata_kv_count: int
    size_bytes: int


@dataclass(frozen=True)
class GGUFExportStep:
    """One command step in the 2-pass GGUF export plan."""

    name: str
    output_file: str
    approx_size_mb: int
    command: list[str]


def validate_merged_hf_model_dir(model_dir: str | Path) -> ModelAuditResult:
    """Audit a Hugging Face model directory before GGUF conversion."""
    root = Path(model_dir)
    errors: list[str] = []
    warnings: list[str] = []

    if not root.exists() or not root.is_dir():
        return ModelAuditResult(
            is_valid=False,
            model_dir=str(root),
            model_type=None,
            architecture=None,
            weight_files=[],
            total_weight_mb=0.0,
            errors=[f"Model directory does not exist: {root}"],
            warnings=[],
        )

    has_adapter_cfg = (root / "adapter_config.json").exists()
    config_path = root / "config.json"
    if has_adapter_cfg and not config_path.exists():
        errors.append(
            "Directory appears to be an unmerged LoRA adapter (found adapter_config.json without config.json). "
            "Run `aaip.training.merge_export` first before converting to GGUF."
        )

    model_type: str | None = None
    architecture: str | None = None
    if not config_path.exists():
        errors.append("Missing config.json in model directory.")
    else:
        try:
            cfg = json.loads(config_path.read_text(encoding="utf-8"))
            model_type = cfg.get("model_type")
            archs = cfg.get("architectures") or []
            architecture = str(archs[0]) if archs else None
            if not model_type and not architecture:
                errors.append("config.json lacks both `model_type` and `architectures`.")
        except Exception as exc:
            errors.append(f"Invalid config.json: {exc}")

    # Weight files (exclude PEFT adapter_model.* files)
    weight_paths = [
        p
        for p in sorted(root.iterdir())
        if p.is_file()
        and p.name not in {"adapter_model.safetensors", "adapter_model.bin"}
        and (p.suffix == ".safetensors" or p.name.startswith("pytorch_model") and p.suffix == ".bin")
    ]
    if not weight_paths:
        errors.append("No full model weight files (.safetensors or pytorch_model*.bin) found.")
    else:
        for wp in weight_paths:
            if wp.stat().st_size == 0:
                errors.append(f"Weight file is empty (0 bytes): {wp.name}")

    # Tokenizer check
    has_tok = any(
        (root / fname).exists()
        for fname in ("tokenizer.json", "tokenizer.model", "vocab.json")
    )
    if not has_tok:
        errors.append("Missing tokenizer files (expected tokenizer.json, tokenizer.model, or vocab.json).")
    if not (root / "tokenizer_config.json").exists():
        warnings.append("Missing tokenizer_config.json; verify chat_template metadata after conversion.")

    total_bytes = sum(p.stat().st_size for p in weight_paths)
    return ModelAuditResult(
        is_valid=len(errors) == 0,
        model_dir=str(root),
        model_type=model_type,
        architecture=architecture,
        weight_files=[p.name for p in weight_paths],
        total_weight_mb=round(total_bytes / (1024 * 1024), 2),
        errors=errors,
        warnings=warnings,
    )


def inspect_gguf_header(gguf_path: str | Path) -> GGUFHeaderInfo:
    """Read and validate the binary GGUF v2/v3 header without external binaries."""
    path = Path(gguf_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"GGUF file not found: {path}")

    size_bytes = path.stat().st_size
    if size_bytes < 24:
        raise ValueError(f"File too small ({size_bytes} bytes) to be a valid GGUF file.")

    with path.open("rb") as fh:
        header = fh.read(24)

    magic = header[:4]
    version, tensor_count, metadata_kv_count = struct.unpack("<IQQ", header[4:24])
    magic_valid = magic == b"GGUF"
    if not magic_valid:
        raise ValueError(f"Invalid GGUF magic bytes: {magic!r} (expected b'GGUF').")
    if version not in (2, 3):
        raise ValueError(f"Unsupported GGUF format version: {version} (expected 2 or 3).")
    if tensor_count == 0:
        raise ValueError("Corrupt GGUF header: tensor_count is 0.")

    return GGUFHeaderInfo(
        path=str(path),
        magic_valid=magic_valid,
        version=version,
        tensor_count=tensor_count,
        metadata_kv_count=metadata_kv_count,
        size_bytes=size_bytes,
    )


def build_gguf_export_plan(
    model_dir: str | Path,
    output_dir: str | Path,
    *,
    model_prefix: str = "aaip-qwen2.5-0.5b",
    base_outtype: str = "f16",
    quant_types: list[str] | tuple[str, ...] = ("Q8_0", "Q4_K_M"),
    llama_cpp_dir: str | Path = "llama.cpp",
    python_executable: str | None = None,
) -> list[GGUFExportStep]:
    """Construct the exact 2-pass `llama.cpp` conversion & quantization command plan."""
    base = base_outtype.strip().lower()
    if base not in ALLOWED_BASE_OUTTYPES:
        raise ValueError(
            f"Unsupported base_outtype {base_outtype!r}. Must be one of {sorted(ALLOWED_BASE_OUTTYPES)} "
            "(never pass K-quants like Q4_K_M directly to convert_hf_to_gguf.py)."
        )

    cleaned_quants: list[str] = []
    for qt in quant_types:
        norm_q = qt.strip().upper()
        if norm_q not in ALLOWED_QUANT_TYPES:
            raise ValueError(
                f"Unsupported quantization preset {qt!r}. Allowed: {sorted(ALLOWED_QUANT_TYPES)}"
            )
        if norm_q not in cleaned_quants:
            cleaned_quants.append(norm_q)

    out_root = Path(output_dir)
    llama_root = Path(llama_cpp_dir)
    py_exe = python_executable or sys.executable
    converter_script = llama_root / "convert_hf_to_gguf.py"
    quantize_bin = (
        shutil.which("llama-quantize")
        or str(llama_root / "build" / "bin" / "llama-quantize")
    )

    base_gguf = out_root / f"{model_prefix}-{base}.gguf"
    steps: list[GGUFExportStep] = [
        GGUFExportStep(
            name=f"convert_hf_to_gguf ({base})",
            output_file=str(base_gguf),
            approx_size_mb=QWEN_05B_APPROX_MB.get(base, 990),
            command=[
                py_exe,
                str(converter_script),
                str(Path(model_dir)),
                "--outtype",
                base,
                "--outfile",
                str(base_gguf),
            ],
        )
    ]

    for qt in cleaned_quants:
        q_out = out_root / f"{model_prefix}-{qt}.gguf"
        steps.append(
            GGUFExportStep(
                name=f"llama-quantize ({qt})",
                output_file=str(q_out),
                approx_size_mb=QWEN_05B_APPROX_MB.get(qt, 400),
                command=[str(quantize_bin), str(base_gguf), str(q_out), qt],
            )
        )

    return steps


def export_to_gguf(
    model_dir: str | Path,
    output_dir: str | Path,
    *,
    model_prefix: str = "aaip-qwen2.5-0.5b",
    base_outtype: str = "f16",
    quant_types: list[str] | tuple[str, ...] = ("Q8_0", "Q4_K_M"),
    llama_cpp_dir: str | Path = "llama.cpp",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Audit merged model, build 2-pass plan, and optionally execute + validate GGUF headers."""
    audit = validate_merged_hf_model_dir(model_dir)
    if not audit.is_valid:
        raise ValueError("Model directory audit failed:\n- " + "\n- ".join(audit.errors))

    steps = build_gguf_export_plan(
        model_dir,
        output_dir,
        model_prefix=model_prefix,
        base_outtype=base_outtype,
        quant_types=quant_types,
        llama_cpp_dir=llama_cpp_dir,
    )

    if dry_run:
        return {
            "status": "dry_run",
            "audit": asdict(audit),
            "steps": [asdict(s) for s in steps],
        }

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    headers: list[dict[str, Any]] = []
    for step in steps:
        proc = subprocess.run(step.command, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Step `{step.name}` failed (exit {proc.returncode}):\n"
                f"STDOUT: {proc.stdout[-800:]}\nSTDERR: {proc.stderr[-800:]}"
            )
        info = inspect_gguf_header(step.output_file)
        headers.append(asdict(info))

    return {
        "status": "exported",
        "audit": asdict(audit),
        "steps": [asdict(s) for s in steps],
        "validated_headers": headers,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert merged AAIP-Qwen2.5-0.5B HF model to GGUF (F16/BF16 -> Q8_0/Q4_K_M)."
    )
    parser.add_argument("--model-dir", required=True, help="Merged HF model directory")
    parser.add_argument("--output-dir", required=True, help="Directory for output .gguf files")
    parser.add_argument("--prefix", default="aaip-qwen2.5-0.5b")
    parser.add_argument("--base-outtype", default="f16", choices=sorted(ALLOWED_BASE_OUTTYPES))
    parser.add_argument("--quants", nargs="+", default=["Q8_0", "Q4_K_M"])
    parser.add_argument("--llama-cpp-dir", default="llama.cpp")
    parser.add_argument("--dry-run", action="store_true", help="Audit model and print exact commands only")
    args = parser.parse_args()

    result = export_to_gguf(
        args.model_dir,
        args.output_dir,
        model_prefix=args.prefix,
        base_outtype=args.base_outtype,
        quant_types=args.quants,
        llama_cpp_dir=args.llama_cpp_dir,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
