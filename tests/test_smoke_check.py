"""Tests for scripts/smoke_check.py. Fake secrets are assembled at runtime so this file itself scans clean."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import smoke_check  # noqa: E402


def make_repo(tmp_path):
    (tmp_path / "good").mkdir()
    (tmp_path / "good" / "good.py").write_text('"""Fine."""\nprint("ok")\n')
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "bad.py").write_text("def broken(:\n    pass\n")
    (tmp_path / "keys").mkdir()
    fake_key = "sk-" + "ant-" + "A" * 30
    (tmp_path / "keys" / "client.py").write_text(f'API_KEY = "{fake_key}"\n')
    (tmp_path / ".env").write_text("TOKEN=x\n")
    (tmp_path / ".env.example").write_text("TOKEN=\n")
    return tmp_path


def test_syntax_errors_are_reported(tmp_path):
    repo = make_repo(tmp_path)
    errors = smoke_check.syntax_errors(repo)
    assert [where for where, _ in errors] == ["bad/bad.py:1"]


def test_secrets_reported_without_the_value(tmp_path, capsys):
    repo = make_repo(tmp_path)
    files = ["keys/client.py", ".env", ".env.example", "good/good.py"]
    findings = smoke_check.secret_findings(repo, files)
    assert ("keys/client.py:1", "Anthropic or OpenAI key") in findings
    assert (".env", "secret-looking file is tracked") in findings
    assert all(not where.startswith(".env.example") for where, _ in findings)
    assert smoke_check.main(["--root", str(repo)]) == 1
    out = capsys.readouterr().out
    assert "A" * 30 not in out
    assert "secret  keys/client.py:1" in out


def test_clean_repo_passes(tmp_path):
    (tmp_path / "tool").mkdir()
    (tmp_path / "tool" / "tool.py").write_text("x = 1\n")
    assert smoke_check.main(["--root", str(tmp_path)]) == 0
