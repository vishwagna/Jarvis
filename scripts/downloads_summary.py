"""Count the files in Downloads and their total size, by file type."""

from collections import defaultdict
from pathlib import Path

totals = defaultdict(lambda: [0, 0])
for path in (Path.home() / "Downloads").iterdir():
    if path.is_file() and not path.name.startswith("."):
        entry = totals[path.suffix.lower() or "(no extension)"]
        entry[0] += 1
        entry[1] += path.stat().st_size

for suffix, (count, size) in sorted(totals.items(), key=lambda kv: -kv[1][1]):
    print(f"{suffix}: {count} file(s), {size / 1024 ** 2:.1f} MB")
if not totals:
    print("Downloads is empty.")
