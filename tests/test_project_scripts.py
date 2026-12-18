"""Tests for scripts/projects_cli.py and scripts/check_standards.py."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import check_standards  # noqa: E402
import projects_cli  # noqa: E402


@pytest.fixture
def repo(tmp_path):
    """A small fake repository with three projects and support folders."""
    (tmp_path / "alpha").mkdir()
    (tmp_path / "alpha" / "alpha.py").write_text(
        '"""Alpha does things."""\nimport sys\n\ndef f():\n    """Doc."""\n\n'
        'print("ran", sys.argv[1:])\n'
    )
    (tmp_path / "alpha" / "README.md").write_text(
        "# Alpha\n\nAlpha is a small demo tool for tests. More text.\n\n"
        "## Features\n- x\n\n## Installation\npip\n\n## Usage\nrun it\n"
    )
    (tmp_path / "beta").mkdir()
    (tmp_path / "beta" / "one.py").write_text("x = 1\n")
    (tmp_path / "beta" / "two.py").write_text("y = 2\n")
    (tmp_path / "gamma").mkdir()
    (tmp_path / "gamma" / "main.py").write_text("def g(:\n")  # syntax error on purpose
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_x.py").write_text("")
    (tmp_path / "notes").mkdir()  # no Python, so not a project
    (tmp_path / "INDEX.md").write_text(
        "| Project | Size |\n|---|---|\n| **alpha** | 1KB |\n| **beta** | 1KB |\n| **ghost** | 1KB |\n"
    )
    return tmp_path


def test_discover_finds_projects_and_entries(repo):
    projects = {p.name: p for p in projects_cli.discover(repo)}
    assert sorted(projects) == ["alpha", "beta", "gamma"]
    assert projects["alpha"].entry.name == "alpha.py"
    assert projects["alpha"].summary == "Alpha is a small demo tool for tests"
    assert projects["beta"].entry is None
    assert projects["gamma"].entry.name == "main.py"


def test_resolve_script_needs_a_choice_when_ambiguous(repo):
    projects = projects_cli.discover(repo)
    with pytest.raises(ValueError, match="several scripts"):
        projects_cli.resolve_script("beta", projects)
    assert projects_cli.resolve_script("BETA:two.py", projects).name == "two.py"
    with pytest.raises(ValueError, match="No project"):
        projects_cli.resolve_script("nope", projects)


def test_run_forwards_arguments(repo, capfd):
    code = projects_cli.main(["--root", str(repo), "run", "alpha", "--flag", "x"])
    assert code == 0
    assert "ran ['--flag', 'x']" in capfd.readouterr().out


def test_check_index_reports_drift(repo, capsys):
    assert projects_cli.main(["--root", str(repo), "check-index"]) == 1
    out = capsys.readouterr().out
    assert "not in INDEX.md: gamma" in out
    assert "in INDEX.md but no folder: ghost" in out


def test_check_index_passes_when_in_sync(repo, capsys):
    (repo / "INDEX.md").write_text("| **alpha** |\n| **beta** |\n| **gamma** |\n")
    assert projects_cli.main(["--root", str(repo), "check-index"]) == 0


def test_check_standards_report(repo):
    reports = {r.name: r for r in map(check_standards.check_project, projects_cli.discover(repo))}
    assert reports["alpha"].readme_ok
    assert (reports["alpha"].files_with_docstring, reports["alpha"].defs_with_docstring) == (1, 1)
    assert not reports["beta"].has_readme
    assert reports["gamma"].unparsable == ["main.py"]


def test_check_standards_strict_exit_codes(repo, capsys):
    assert check_standards.main(["--root", str(repo)]) == 0
    assert check_standards.main(["--root", str(repo), "--strict"]) == 1
    assert check_standards.main(["--root", str(repo), "--format", "json"]) == 0
    assert '"readme_ok": true' in capsys.readouterr().out
