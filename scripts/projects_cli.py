#!/usr/bin/env python3
"""
List, run and check the standalone projects in this repository.

Commands (stdlib only):
    list                     Show each project, its entry script and a one-line summary.
    run NAME [ARGS...]       Run a project's entry script from its own directory.
                             Use NAME:script.py when a project has several scripts.
    check-index              Report project folders that INDEX.md doesn't mention,
                             and INDEX.md entries whose folder is gone. Exits 1 on drift.

INDEX.md is written by hand, so check-index only reports drift; it never rewrites it.
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent

# Top-level folders that hold support files rather than a project.
NOT_PROJECTS = {"docs", "tests", "scripts", "instance", "__pycache__"}
ENTRY_NAMES = ("main.py", "__main__.py", "cli.py", "app.py")


@dataclass
class Project:
    """A top-level project folder and what we could learn about it."""

    name: str
    path: Path
    scripts: List[Path] = field(default_factory=list)
    entry: Optional[Path] = None
    summary: str = ""


def _python_files(folder: Path) -> List[Path]:
    """Python files in a folder and one level below, skipping tests and caches."""
    found = []
    for pattern in ("*.py", "*/*.py"):
        for path in sorted(folder.glob(pattern)):
            if "__pycache__" in path.parts or path.name.startswith("test_"):
                continue
            found.append(path)
    return found


def _pick_entry(name: str, scripts: List[Path]) -> Optional[Path]:
    """Choose the script to run: a conventional name, one named after the folder, or the only one."""
    top = [s for s in scripts if s.parent == scripts[0].parent] if scripts else []
    by_name = {s.name.lower(): s for s in top}
    for candidate in ENTRY_NAMES:
        if candidate in by_name:
            return by_name[candidate]
    folder_key = re.sub(r"[^a-z0-9]", "", name.lower())
    for script in top:
        if re.sub(r"[^a-z0-9]", "", script.stem.lower()) == folder_key:
            return script
    if len(scripts) == 1:
        return scripts[0]
    return None


def _readme_summary(folder: Path) -> str:
    """First plain sentence of the folder's README, if it has one."""
    for readme in sorted(folder.glob("[Rr][Ee][Aa][Dd][Mm][Ee]*")):
        try:
            text = readme.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith(("#", "!", "[", "<", "|", "```", "---", "=")):
                continue
            if re.fullmatch(r"\*\*[^*]+\*\*:?", line):
                continue  # a bold label used as a heading
            if len(line.split()) < 4:
                continue  # a bare heading such as "Overview"
            line = re.sub(r"[*_`]", "", line).split(". ")[0]
            return line if len(line) <= 90 else line[:87].rstrip() + "..."
    return ""


def _docstring_summary(script: Optional[Path]) -> str:
    """First line of a script's module docstring."""
    if script is None:
        return ""
    try:
        tree = ast.parse(script.read_text(encoding="utf-8", errors="replace"))
    except (SyntaxError, ValueError, OSError):
        return ""
    doc = ast.get_docstring(tree) or ""
    return doc.strip().splitlines()[0][:90] if doc.strip() else ""


def discover(root: Path = REPO_ROOT) -> List[Project]:
    """Find every top-level folder that holds Python code."""
    projects = []
    for folder in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if not folder.is_dir() or folder.name.startswith(".") or folder.name in NOT_PROJECTS:
            continue
        scripts = _python_files(folder)
        if not scripts:
            continue
        entry = _pick_entry(folder.name, scripts)
        summary = _readme_summary(folder) or _docstring_summary(entry)
        projects.append(Project(folder.name, folder, scripts, entry, summary))
    return projects


def find_project(name: str, projects: List[Project]) -> Optional[Project]:
    """Match a project by folder name, ignoring case."""
    for project in projects:
        if project.name.lower() == name.lower():
            return project
    return None


def resolve_script(target: str, projects: List[Project]) -> Path:
    """Turn NAME or NAME:script.py into the script to run, or raise ValueError."""
    name, _, script_name = target.partition(":")
    project = find_project(name, projects)
    if project is None:
        raise ValueError(f"No project named {name!r}. Try: projects_cli.py list")
    if script_name:
        for script in project.scripts:
            rel = script.relative_to(project.path).as_posix()
            if script_name in (script.name, rel):
                return script
        raise ValueError(f"{project.name} has no script {script_name!r}")
    if project.entry is None:
        options = ", ".join(s.relative_to(project.path).as_posix() for s in project.scripts)
        raise ValueError(f"{project.name} has several scripts; pick one with "
                         f"{project.name}:<script>. Options: {options}")
    return project.entry


def index_drift(projects: List[Project], index_text: str, root: Path = REPO_ROOT):
    """Return (project folders INDEX.md's tables omit, table entries with no folder)."""
    listed = set(re.findall(r"^\|\s*\*\*(.+?)\*\*\s*\|", index_text, flags=re.MULTILINE))
    missing = sorted((p.name for p in projects if p.name not in listed), key=str.lower)
    stale = sorted((n for n in listed if not (root / n).is_dir()), key=str.lower)
    return missing, stale


def _cmd_list(projects: List[Project]) -> int:
    width = max((len(p.name) for p in projects), default=10)
    for project in projects:
        entry = project.entry.relative_to(project.path).as_posix() if project.entry else \
            f"({len(project.scripts)} scripts)"
        print(f"{project.name:<{width}}  {entry:<28}  {project.summary}")
    return 0


def _cmd_run(projects: List[Project], target: str, args: List[str]) -> int:
    try:
        script = resolve_script(target, projects)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    return subprocess.call([sys.executable, script.name, *args], cwd=script.parent)


def _cmd_check_index(projects: List[Project], index_path: Path) -> int:
    missing, stale = index_drift(projects, index_path.read_text(encoding="utf-8"), index_path.parent)
    for name in missing:
        print(f"not in {index_path.name}: {name}")
    for name in stale:
        print(f"in {index_path.name} but no folder: {name}")
    if missing or stale:
        return 1
    print(f"{index_path.name} lists all {len(projects)} project folders")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    """Parse arguments and run a command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help=argparse.SUPPRESS)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="show every project")
    run = sub.add_parser("run", help="run a project's entry script")
    run.add_argument("target", help="NAME or NAME:script.py")
    run.add_argument("args", nargs=argparse.REMAINDER, help="arguments for the script")
    sub.add_parser("check-index", help="report drift between folders and INDEX.md")
    opts = parser.parse_args(argv)

    projects = discover(opts.root)
    if opts.command == "list":
        return _cmd_list(projects)
    if opts.command == "run":
        return _cmd_run(projects, opts.target, opts.args)
    return _cmd_check_index(projects, opts.root / "INDEX.md")


if __name__ == "__main__":
    sys.exit(main())
