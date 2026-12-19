"""HeaderPy inserts a header line and never overwrites existing lines."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "headerpy", Path(__file__).resolve().parent.parent / "HeaderPy" / "header.py")
headerpy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(headerpy)


def test_inserts_without_overwriting(tmp_path):
    (tmp_path / "a.py").write_text('"""Doc."""\nx = 1\n')
    (tmp_path / "b.py").write_text("#!/usr/bin/env python3\nprint(1)\n")
    (tmp_path / "c.py").write_text("# c.py\ny = 2\n")
    (tmp_path / "notes.txt").write_text("leave me\n")

    assert headerpy.process_directory(tmp_path, dry_run=True) == [str(tmp_path / "a.py"), str(tmp_path / "b.py")]
    assert (tmp_path / "a.py").read_text() == '"""Doc."""\nx = 1\n'

    headerpy.process_directory(tmp_path)
    assert (tmp_path / "a.py").read_text() == '# a.py\n"""Doc."""\nx = 1\n'
    assert (tmp_path / "b.py").read_text() == "#!/usr/bin/env python3\n# b.py\nprint(1)\n"
    assert (tmp_path / "c.py").read_text() == "# c.py\ny = 2\n"
    assert headerpy.process_directory(tmp_path) == []
