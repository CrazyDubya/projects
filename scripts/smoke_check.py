#!/usr/bin/env python3
"""
Quick safety checks across the repository (stdlib only).

  1. Syntax: every Python file in a project folder compiles.
  2. Secrets: no tracked file holds something shaped like a live API key or
     private key, and no .env file or key file is tracked.

It never runs project scripts: some act on hard-coded paths when started
(HeaderPy rewrites files in a fixed folder), so even `--help` isn't safe.
Exits 1 if anything is found. Findings show the file and line, never the secret.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from projects_cli import REPO_ROOT, discover  # noqa: E402

SECRET_PATTERNS = [
    ("Anthropic or OpenAI key", re.compile(r"\bsk-(?:ant-)?[A-Za-z0-9_-]{20,}")),
    ("GitHub token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}|\bgithub_pat_[A-Za-z0-9_]{40,}")),
    ("AWS access key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("Slack token", re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}")),
    ("Private key block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
]
SECRET_FILE_NAMES = re.compile(r"(^|/)(\.env(\..+)?|id_rsa|id_ed25519|[^/]+\.pem|[^/]+\.key)$")
ALLOWED_ENV_FILES = re.compile(r"\.env\.(example|sample|template)$")


def tracked_files(root: Path) -> List[str]:
    """Files git tracks, or every file if this isn't a git checkout."""
    try:
        out = subprocess.run(["git", "-C", str(root), "ls-files", "-z"],
                             capture_output=True, check=True)
        return [p for p in out.stdout.decode("utf-8", "replace").split("\0") if p]
    except (OSError, subprocess.CalledProcessError):
        return [p.relative_to(root).as_posix() for p in root.rglob("*")
                if p.is_file() and ".git" not in p.parts]


def syntax_errors(root: Path) -> List[Tuple[str, str]]:
    """(path, message) for every project Python file that doesn't compile."""
    errors = []
    for project in discover(root):
        for script in project.scripts:
            try:
                compile(script.read_bytes(), str(script), "exec")
            except (SyntaxError, ValueError) as exc:
                line = getattr(exc, "lineno", None)
                errors.append((f"{script.relative_to(root).as_posix()}:{line or '?'}",
                               exc.__class__.__name__ + ": " + str(getattr(exc, "msg", exc))))
    return errors


def secret_findings(root: Path, files: Iterable[str]) -> List[Tuple[str, str]]:
    """(path:line, kind) for likely secrets; the matched text is never returned."""
    findings = []
    for rel in files:
        if SECRET_FILE_NAMES.search(rel) and not ALLOWED_ENV_FILES.search(rel):
            findings.append((rel, "secret-looking file is tracked"))
        path = root / rel
        try:
            if path.stat().st_size > 2_000_000:
                continue
            data = path.read_bytes()
        except OSError:
            continue
        if b"\0" in data[:8192]:
            continue  # binary
        for number, line in enumerate(data.decode("utf-8", "replace").splitlines(), 1):
            for kind, pattern in SECRET_PATTERNS:
                if pattern.search(line):
                    findings.append((f"{rel}:{number}", kind))
    return findings


def main(argv: Optional[List[str]] = None) -> int:
    """Run both checks and print what they find."""
    parser = argparse.ArgumentParser(description="Syntax and secret checks (stdlib only).")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help=argparse.SUPPRESS)
    opts = parser.parse_args(argv)

    problems = 0
    for where, message in syntax_errors(opts.root):
        print(f"syntax  {where}  {message}")
        problems += 1
    for where, kind in secret_findings(opts.root, tracked_files(opts.root)):
        print(f"secret  {where}  {kind}")
        problems += 1
    if problems:
        print(f"{problems} problem(s) found")
        return 1
    print("No syntax errors or likely secrets found")
    return 0


if __name__ == "__main__":
    sys.exit(main())
