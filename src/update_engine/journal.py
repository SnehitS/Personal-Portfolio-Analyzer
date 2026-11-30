"""A daily commit of public market data, for `run` (keeps a GitHub contribution streak).

Only the prediction market odds go in: they're public Kalshi prices with nothing about
your portfolio, so they're safe in a public repo. The commit names that one file, so
anything else staged or changed in the working tree is left alone.
"""

from __future__ import annotations

import subprocess
from datetime import date
from pathlib import Path

JOURNAL_DIR = Path("journal/odds")


def _git(*args: str, cwd: Path) -> str:
    out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=120)
    if out.returncode != 0:
        raise RuntimeError(f"git {args[0]} failed: {(out.stderr or out.stdout).strip()}")
    return out.stdout.strip()


def write_entry(markdown: str, day: date, root: Path = Path(".")) -> Path:
    path = root / JOURNAL_DIR / f"{day.isoformat()}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"# {day:%a %b %d, %Y}\n\n{markdown.strip()}\n", encoding="utf-8")
    return path


def commit_entry(markdown: str, day: date, root: Path = Path("."), branch: str = "main",
                 push: bool = True) -> str:
    """Write the day's entry, commit just that file and push. Returns what happened."""
    current = _git("rev-parse", "--abbrev-ref", "HEAD", cwd=root)
    if current != branch:
        return f"skipped: on branch {current}, and only commits to {branch} count"
    path = write_entry(markdown, day, root)
    rel = path.relative_to(root).as_posix()
    _git("add", "--", rel, cwd=root)
    if not _git("status", "--porcelain", "--", rel, cwd=root):
        return "nothing new to commit"
    _git("commit", "-m", f"Market odds for {day:%b %d, %Y}", "--", rel, cwd=root)
    if push:
        _git("push", "origin", branch, cwd=root)
        return f"committed and pushed {rel}"
    return f"committed {rel}"
