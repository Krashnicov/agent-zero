"""Regression tests for GitPython Repo handle closing in helpers.git.

Incident a0dev-fd-20261224: Repo objects that are never closed leak a
``git cat-file --batch`` child-process pair each. These tests pin the close
contract of the cold-repo call sites.
"""

import pytest
from pathlib import Path
from git import Repo
from git.cmd import Git

from helpers import git as git_helpers


@pytest.fixture()
def repo_recorder(monkeypatch):
    """Record every Repo constructed through helpers.git.Repo."""
    created = []

    class RecordingRepo(Repo):
        """Repo subclass recording construction and close() (GitPython has no .closed)."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._a0_closed = False
            created.append(self)

        @property
        def closed(self) -> bool:
            return self._a0_closed

        def close(self) -> None:
            self._a0_closed = True
            super().close()

    monkeypatch.setattr(git_helpers, "Repo", RecordingRepo)
    return created


def _commit_file(repo, name="f.txt", content="x"):
    (Path(repo.working_tree_dir) / name).write_text(content)
    repo.index.add([name])
    repo.index.commit("commit " + content)


@pytest.fixture()
def local_repo(tmp_path):
    repo = Repo.init(tmp_path / "local", initial_branch="main")
    with repo.config_writer() as cw:
        cw.set_value("user", "name", "Test User")
        cw.set_value("user", "email", "test@example.com")
    _commit_file(repo)
    repo.close()
    return Repo.init(tmp_path / "local")  # reopen; caller-owned


def test_is_official_agent_zero_repo_closes_handle(local_repo, repo_recorder, monkeypatch):
    monkeypatch.setattr(git_helpers.files, "get_base_dir", lambda: local_repo.working_tree_dir)
    for _ in range(5):
        result = git_helpers.is_official_agent_zero_repo()
        assert result is False  # no remote configured
    assert len(repo_recorder) == 5
    assert all(repo.closed for repo in repo_recorder)


def test_is_official_agent_zero_repo_closes_handle_on_exception(local_repo, repo_recorder, monkeypatch):
    monkeypatch.setattr(git_helpers.files, "get_base_dir", lambda: local_repo.working_tree_dir)

    def boom(self):
        raise RuntimeError("remotes access failed")

    monkeypatch.setattr(Repo, "remotes", property(boom))
    assert git_helpers.is_official_agent_zero_repo() is False
    assert len(repo_recorder) == 1
    assert repo_recorder[0].closed


def test_project_repo_returns_open_handle(local_repo, repo_recorder):
    repo = git_helpers._project_repo(local_repo.working_tree_dir)
    try:
        assert not repo.closed
        assert repo.head.commit  # remains usable
    finally:
        repo.close()
    assert repo_recorder == [repo]


def test_project_repo_closes_handle_on_failure(local_repo, repo_recorder, monkeypatch):
    def boom(self, **kwargs):
        raise RuntimeError("update_environment failed")

    monkeypatch.setattr(Git, "update_environment", boom)
    with pytest.raises(RuntimeError):
        git_helpers._project_repo(local_repo.working_tree_dir)
    assert len(repo_recorder) == 1
    assert repo_recorder[0].closed


def test_update_repo_closes_handle_on_bare_repo(tmp_path, repo_recorder):
    bare = Repo.init(tmp_path / "bare", bare=True)
    bare.close()
    with pytest.raises(ValueError):
        git_helpers.update_repo(str(tmp_path / "bare"))
    assert len(repo_recorder) == 1
    assert repo_recorder[0].closed


def test_update_repo_closes_handle_on_detached_head(local_repo, repo_recorder):
    local_repo.head.reference = local_repo.head.commit
    assert local_repo.head.is_detached
    with pytest.raises(ValueError):
        git_helpers.update_repo(local_repo.working_tree_dir)
    assert len(repo_recorder) == 1
    assert repo_recorder[0].closed


def test_update_repo_closes_handle_on_no_tracking(local_repo, repo_recorder):
    with pytest.raises(ValueError):
        git_helpers.update_repo(local_repo.working_tree_dir)
    assert len(repo_recorder) == 1
    assert repo_recorder[0].closed


def test_update_repo_returns_open_usable_handle(tmp_path, repo_recorder):
    origin = Repo.init(tmp_path / "origin", initial_branch="main")
    with origin.config_writer() as cw:
        cw.set_value("user", "name", "Test User")
        cw.set_value("user", "email", "test@example.com")
    _commit_file(origin)

    clone_path = str(tmp_path / "clone")
    clone = origin.clone(clone_path)
    with clone.config_writer() as cw:
        cw.set_value("user", "name", "Test User")
        cw.set_value("user", "email", "test@example.com")
    clone.close()
    origin.close()

    repo = git_helpers.update_repo(clone_path)
    try:
        assert not repo.closed
        assert repo.head.commit  # remains usable by the caller
    finally:
        repo.close()
    assert repo_recorder == [repo]
