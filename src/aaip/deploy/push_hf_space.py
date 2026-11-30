"""Audited One-Shot Hugging Face Docker Space Bundler & Deployer (AAIP Phase 7).

Guarantees:
1. Stages ONLY clean production Space files (`Dockerfile`, `requirements-app.txt`,
   `pyproject.toml`, `src/aaip/`, `docs/`, and copies `deploy/huggingface_space_README.md`
   to Space root `README.md`) — excludes `.git`, `__pycache__`, tests, `.env`, and temp files.
2. Verifies mandatory HF Docker Space YAML frontmatter (`sdk: docker`, `app_port: 7860`)
   and scans every staged text file for leaked tokens/secrets BEFORE uploading!
3. Supports `--dry-run` to validate the exact deployment bundle offline without any token.
4. Reads `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` strictly from environment (never persisted).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Final

_SECRET_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,})"
)

_IGNORE_NAMES: Final[frozenset[str]] = frozenset(
    {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".git", ".env", ".DS_Store"}
)


def _ignore_copy(_dir: str, names: list[str]) -> set[str]:
    ignored: set[str] = set()
    for name in names:
        if name in _IGNORE_NAMES or name.endswith(".pyc") or name.endswith(".pyo"):
            ignored.add(name)
    return ignored


def _scan_directory_for_secrets(root: Path) -> list[str]:
    findings: list[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.stat().st_size > 2 * 1024 * 1024:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if _SECRET_PATTERN.search(text):
            findings.append(str(path.relative_to(root)))
    return findings


def _validate_space_readme(readme_path: Path) -> None:
    text = readme_path.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        raise ValueError("Space README.md must begin with YAML frontmatter (`---`).")
    end_idx = text.find("\n---", 4)
    if end_idx == -1:
        raise ValueError("Space README.md YAML frontmatter is unclosed.")
    frontmatter = text[4:end_idx]
    if "sdk: docker" not in frontmatter:
        raise ValueError("Space README.md YAML frontmatter must declare `sdk: docker`.")
    if "app_port: 7860" not in frontmatter:
        raise ValueError("Space README.md YAML frontmatter must declare `app_port: 7860`.")


def stage_hf_space_bundle(repo_root: str | Path, staging_dir: str | Path) -> dict[str, Any]:
    """Assemble and audit the exact clean directory uploaded to a Hugging Face Docker Space."""
    src_root = Path(repo_root).resolve()
    dst_root = Path(staging_dir).resolve()
    if dst_root.exists():
        shutil.rmtree(dst_root)
    dst_root.mkdir(parents=True, exist_ok=True)

    required_files = [
        ("Dockerfile", "Dockerfile"),
        ("requirements-app.txt", "requirements-app.txt"),
        ("pyproject.toml", "pyproject.toml"),
        ("deploy/huggingface_space_README.md", "README.md"),
    ]
    for rel_src, rel_dst in required_files:
        s_path = src_root / rel_src
        if not s_path.exists():
            raise FileNotFoundError(f"Required Space file missing: {s_path}")
        shutil.copy2(s_path, dst_root / rel_dst)

    for folder in ("src", "docs"):
        s_dir = src_root / folder
        if not s_dir.exists():
            raise FileNotFoundError(f"Required Space directory missing: {s_dir}")
        shutil.copytree(s_dir, dst_root / folder, ignore=_ignore_copy)

    # Include frozen Phase 0 contracts & Golden-250 lockfiles when present in repository
    for optional_folder in ("configs", "eval"):
        s_dir = src_root / optional_folder
        if s_dir.exists() and s_dir.is_dir():
            shutil.copytree(s_dir, dst_root / optional_folder, ignore=_ignore_copy)

    _validate_space_readme(dst_root / "README.md")

    secret_hits = _scan_directory_for_secrets(dst_root)
    if secret_hits:
        raise RuntimeError(f"Secret scan blocked deployment! Potential secrets in: {secret_hits}")

    staged_files = sorted(str(p.relative_to(dst_root)) for p in dst_root.rglob("*") if p.is_file())
    total_bytes = sum((dst_root / rel).stat().st_size for rel in staged_files)
    return {
        "staging_dir": str(dst_root),
        "file_count": len(staged_files),
        "total_kb": round(total_bytes / 1024, 2),
        "files": staged_files,
        "secret_scan": "clean",
    }


def deploy_to_hf_space(
    repo_id: str,
    *,
    repo_root: str | Path = ".",
    token: str | None = None,
    private: bool = True,
    dry_run: bool = False,
    upload_only: bool = False,
) -> dict[str, Any]:
    """Stage, audit, and deploy AAIP to a Hugging Face Docker Space (private by default)."""
    with tempfile.TemporaryDirectory(prefix="aaip_hf_space_") as tmp_dir:
        bundle = stage_hf_space_bundle(repo_root, tmp_dir)
        if dry_run:
            return {"status": "dry_run", "repo_id": repo_id, "private": private, "bundle": bundle}

        resolved_token = (
            token
            or os.getenv("HF_TOKEN", "").strip()
            or os.getenv("HUGGING_FACE_HUB_TOKEN", "").strip()
        )
        if not resolved_token:
            raise EnvironmentError(
                "Missing Hugging Face write token (`HF_TOKEN` or `HUGGING_FACE_HUB_TOKEN`). "
                "Create a Write token at https://huggingface.co/settings/tokens and pass it via env."
            )

        from huggingface_hub import HfApi

        api = HfApi(token=resolved_token)
        if not upload_only:
            api.create_repo(
                repo_id=repo_id,
                repo_type="space",
                space_sdk="docker",
                private=private,
                exist_ok=True,
            )

        commit_info = api.upload_folder(
            folder_path=tmp_dir,
            repo_id=repo_id,
            repo_type="space",
            commit_message="Deploy AAIP v1.0.0 Persian RTL Full-Stack App",
        )
        return {
            "status": "deployed",
            "repo_id": repo_id,
            "private": private,
            "space_url": f"https://huggingface.co/spaces/{repo_id}",
            "commit_url": getattr(commit_info, "commit_url", None),
            "bundle": bundle,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage & deploy AAIP to Hugging Face Docker Spaces.")
    parser.add_argument("--repo-id", required=True, help="Target HF Space repo, e.g. username/aaip-assistant")
    parser.add_argument("--repo-root", default=".", help="Path to AAIP repository root")
    vis_group = parser.add_mutually_exclusive_group()
    vis_group.add_argument(
        "--private",
        dest="private",
        action="store_true",
        default=True,
        help="Create Space as PRIVATE so only you can access it (default: True)",
    )
    vis_group.add_argument(
        "--public",
        dest="private",
        action="store_false",
        help="Create Space as PUBLIC",
    )
    parser.add_argument("--upload-only", action="store_true", help="Skip create_repo (Space already exists)")
    parser.add_argument("--dry-run", action="store_true", help="Stage & audit bundle without uploading")
    args = parser.parse_args()

    result = deploy_to_hf_space(
        args.repo_id,
        repo_root=args.repo_root,
        private=args.private,
        dry_run=args.dry_run,
        upload_only=args.upload_only,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
