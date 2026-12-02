"""Find and replace <YOUR ...> placeholders in the workshop .yaml config files.

Replacement is plain text, so comments and formatting in the files are kept.
Values that are empty are skipped, so the placeholder stays visible.
"""

import re
from pathlib import Path

CONFIG_FILES = [
    "process/process.yaml",
    "process/process.athena.yaml",
    "train/train.randomforest.yaml",
    "register/register.yaml",
    "orchestrate/orchestrate.yaml",
]

PLACEHOLDER_PATTERN = re.compile(r"<YOUR [A-Z0-9 ]+>")


def _placeholder_lines(path):
    lines = Path(path).read_text().splitlines()
    return [(n, line) for n, line in enumerate(lines, 1) if PLACEHOLDER_PATTERN.search(line)]


def show_placeholders(files=CONFIG_FILES):
    """Print every line that still contains a <YOUR ...> placeholder."""
    found = False
    for path in files:
        matches = _placeholder_lines(path)
        if matches:
            found = True
            print(f"# ---- {path} ----")
            for n, line in matches:
                print(f"{n:>3}: {line}")
            print()
    if not found:
        print("No placeholders left in the config files.")


def fill_placeholders(values, files=CONFIG_FILES):
    """Replace placeholders with values and print each line that changed.

    values: dict mapping a placeholder (e.g. "<YOUR S3 BUCKET>") to its value.
    """
    values = {k: v for k, v in values.items() if v}
    for path in files:
        file = Path(path)
        lines = file.read_text().splitlines(keepends=True)
        changed = []
        for n, line in enumerate(lines, 1):
            new_line = line
            for placeholder, value in values.items():
                new_line = new_line.replace(placeholder, value)
            if new_line != line:
                lines[n - 1] = new_line
                changed.append((n, new_line.rstrip("\n")))
        if changed:
            file.write_text("".join(lines))
            print(f"# ---- {path} ----")
            for n, line in changed:
                print(f"{n:>3}: {line}")
            print()

    remaining = [(path, n, line) for path in files for n, line in _placeholder_lines(path)]
    if remaining:
        print("Placeholders still to fill:")
        for path, n, line in remaining:
            print(f"  {path}:{n}: {line.strip()}")
