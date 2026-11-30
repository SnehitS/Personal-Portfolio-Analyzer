import subprocess
from datetime import date

import pytest

from src.update_engine import journal

DAY = date(2026, 11, 29)


def _git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True,
                          check=True).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "test@example.com")
    _git(tmp_path, "config", "user.name", "Test")
    _git(tmp_path, "config", "commit.gpgsign", "false")
    (tmp_path / "README.md").write_text("hi\n")
    _git(tmp_path, "add", "README.md")
    _git(tmp_path, "commit", "-qm", "init")
    return tmp_path


def test_commits_only_the_journal_entry(repo):
    (repo / "holdings.txt").write_text("private\n")
    _git(repo, "add", "holdings.txt")                       # staged, but not ours to commit
    result = journal.commit_entry("## Market odds\n\n- Fed hike 92%", DAY, repo, push=False)
    assert result == "committed journal/odds/2026-11-29.md"
    assert _git(repo, "log", "-1", "--format=%s") == "Market odds for Nov 29, 2026"
    assert _git(repo, "show", "--name-only", "--format=", "HEAD") == "journal/odds/2026-11-29.md"
    assert "A  holdings.txt" in _git(repo, "status", "--porcelain")   # still staged, uncommitted
    body = (repo / "journal/odds/2026-11-29.md").read_text()
    assert body.startswith("# Sun Nov 29, 2026") and "Fed hike 92%" in body


def test_same_entry_twice_is_a_no_op(repo):
    journal.commit_entry("odds", DAY, repo, push=False)
    assert journal.commit_entry("odds", DAY, repo, push=False) == "nothing new to commit"


def test_skips_other_branches(repo):
    _git(repo, "checkout", "-qb", "feature")
    assert journal.commit_entry("odds", DAY, repo, push=False).startswith("skipped: on branch feature")
    assert not (repo / "journal").exists()
