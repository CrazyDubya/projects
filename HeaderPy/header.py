# header.py
"""Make sure every .py file in a folder starts with a "# filename.py" header line.

Usage: python header.py DIRECTORY [--dry-run]

The header is inserted as a new line (after a #! line, if there is one); no
existing line is overwritten.
"""
import argparse
import os
import re

PATTERN = re.compile(r"^# .+\.py$")


def update_file_header(path, dry_run=False):
    """Add the header to one file. Returns True if the file needed it."""
    with open(path, 'r', encoding='utf-8') as file:
        lines = file.readlines()
    if not lines:
        return False  # Skip empty files

    insert_at = 1 if lines[0].startswith('#!') else 0
    if insert_at < len(lines) and PATTERN.match(lines[insert_at].strip()):
        return False  # Header already there

    if not dry_run:
        lines.insert(insert_at, f"# {os.path.basename(path)}\n")
        with open(path, 'w', encoding='utf-8') as file:
            file.writelines(lines)
    return True


def process_directory(directory, dry_run=False):
    """Check every .py file directly inside directory; return the files changed."""
    changed = []
    for filename in sorted(os.listdir(directory)):
        if filename.endswith('.py'):
            path = os.path.join(directory, filename)
            if update_file_header(path, dry_run=dry_run):
                changed.append(path)
    return changed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('directory', help='Folder whose .py files should get a header')
    parser.add_argument('--dry-run', action='store_true', help='List files without changing them')
    args = parser.parse_args()
    changed = process_directory(args.directory, dry_run=args.dry_run)
    verb = 'Would add' if args.dry_run else 'Added'
    for path in changed:
        print(f"{verb} header: {path}")
    print(f"Header checks complete: {len(changed)} file(s) {'need' if args.dry_run else 'updated'}.")
