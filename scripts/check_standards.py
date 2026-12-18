#!/usr/bin/env python3
"""
Report how each project folder measures up to PROJECT_STANDARDS.md.

For every project (as found by projects_cli.py) it checks, using the stdlib only:
  - the folder has a README
  - the README has the template's core sections: Features, Installation, Usage
  - how many Python files have a module docstring
  - how many top-level functions and classes have a docstring

It is a report, not a gate: it exits 0 unless --strict is given, in which case
any project without a README, or with a README missing a core section, fails.
Docstring counts never fail the run, so existing scripts are not blocked.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from projects_cli import REPO_ROOT, Project, discover  # noqa: E402

CORE_SECTIONS = ("Features", "Installation", "Usage")


@dataclass
class Report:
    """What check_standards found for one project."""

    name: str
    has_readme: bool
    missing_sections: List[str] = field(default_factory=list)
    files: int = 0
    files_with_docstring: int = 0
    defs: int = 0
    defs_with_docstring: int = 0
    unparsable: List[str] = field(default_factory=list)

    @property
    def readme_ok(self) -> bool:
        """True when the README exists and has every core section."""
        return self.has_readme and not self.missing_sections


def readme_sections(text: str) -> List[str]:
    """Core sections the README lacks, matching markdown headings or bold/plain label lines."""
    missing = []
    for section in CORE_SECTIONS:
        pattern = rf"^\s*(#+\s*|\*\*)?[^\n]{{0,20}}\b{section}\b[^\n]{{0,30}}$"
        if not re.search(pattern, text, flags=re.MULTILINE | re.IGNORECASE):
            missing.append(section)
    return missing


def check_project(project: Project) -> Report:
    """Build the report for one project."""
    readmes = sorted(project.path.glob("[Rr][Ee][Aa][Dd][Mm][Ee]*"))
    report = Report(name=project.name, has_readme=bool(readmes))
    if readmes:
        text = readmes[0].read_text(encoding="utf-8", errors="replace")
        report.missing_sections = readme_sections(text)
    else:
        report.missing_sections = list(CORE_SECTIONS)
    for script in project.scripts:
        report.files += 1
        try:
            tree = ast.parse(script.read_text(encoding="utf-8", errors="replace"))
        except (SyntaxError, ValueError):
            report.unparsable.append(script.relative_to(project.path).as_posix())
            continue
        if ast.get_docstring(tree):
            report.files_with_docstring += 1
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                report.defs += 1
                if ast.get_docstring(node):
                    report.defs_with_docstring += 1
    return report


def _table(reports: List[Report]) -> str:
    width = max((len(r.name) for r in reports), default=10)
    mwidth = max([len(", ".join(r.missing_sections)) for r in reports] + [16])
    lines = [f"{'project':<{width}}  readme  {'missing sections':<{mwidth}}  module docs  def docs"]
    for r in reports:
        readme = "yes" if r.has_readme else "no"
        missing = ", ".join(r.missing_sections) or "-"
        mods = f"{r.files_with_docstring}/{r.files}"
        defs = f"{r.defs_with_docstring}/{r.defs}"
        lines.append(f"{r.name:<{width}}  {readme:<6}  {missing:<{mwidth}}  {mods:<11}  {defs}")
    ok = sum(r.readme_ok for r in reports)
    lines.append(f"\n{ok}/{len(reports)} projects have a README with Features, Installation and Usage.")
    bad = [f"{r.name}/{f}" for r in reports for f in r.unparsable]
    if bad:
        lines.append("Could not parse: " + ", ".join(bad))
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    """Run the report and return the exit code."""
    parser = argparse.ArgumentParser(description="Report project folders against PROJECT_STANDARDS.md.")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help=argparse.SUPPRESS)
    parser.add_argument("--format", choices=("table", "json"), default="table")
    parser.add_argument("--strict", action="store_true",
                        help="exit 1 if any project lacks a README or a core README section")
    opts = parser.parse_args(argv)

    reports = [check_project(p) for p in discover(opts.root)]
    if opts.format == "json":
        print(json.dumps([dict(asdict(r), readme_ok=r.readme_ok) for r in reports], indent=2))
    else:
        print(_table(reports))
    if opts.strict and not all(r.readme_ok for r in reports):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
