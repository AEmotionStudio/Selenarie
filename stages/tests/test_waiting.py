"""Waiting for the graphics card and for memory."""

import json
import subprocess

import pytest
import stagelib


@pytest.fixture
def stage(tmp_path, monkeypatch):
    (tmp_path / "stage.toml").write_text('name = "test"')
    monkeypatch.setattr(stagelib, "WAIT_SECONDS", 0)
    for name in ("STUDIO_MIN_FREE_GPU_MIB", "STUDIO_MIN_FREE_MEMORY_MIB", "STUDIO_WAIT_MINUTES"):
        monkeypatch.delenv(name, raising=False)
    return stagelib.Stage(tmp_path, ["--job", str(tmp_path)])


def card(monkeypatch, *used, total=12000):
    """A card that others use this much of, each time it is looked at. The last figure stays."""
    left = list(used)

    def run(*_, **__):
        return subprocess.CompletedProcess([], 0, stdout=f"{left.pop(0) if len(left) > 1 else left[0]}, {total}\n")

    monkeypatch.setattr(stagelib.subprocess, "run", run)


def events(capsys):
    return [json.loads(line) for line in capsys.readouterr().out.splitlines()]


def test_a_busy_card_is_waited_for(stage, monkeypatch, capsys):
    card(monkeypatch, 9000, 9000, 1000)
    stage.require_free_gpu("load", 7000)
    said = events(capsys)
    assert [bool(e["message"]) for e in said] == [True, True, False]
    assert "Waiting for the graphics card: 2.9 GB free, 6.8 needed" in said[0]["message"]


def test_a_free_card_is_not_mentioned(stage, monkeypatch, capsys):
    card(monkeypatch, 1000)
    stage.require_free_gpu("load", 7000)
    assert not events(capsys)


def test_a_card_that_is_too_small_is_said_at_once(stage, monkeypatch):
    card(monkeypatch, 100, total=6000)
    with pytest.raises(SystemExit, match="has only 6000 in all"):
        stage.require_free_gpu("load", 7000)


def test_waiting_ends_some_time(stage, monkeypatch, capsys):
    monkeypatch.setenv("STUDIO_WAIT_MINUTES", "0")
    card(monkeypatch, 9000)
    with pytest.raises(SystemExit, match="other programs are using the graphics card"):
        stage.require_free_gpu("load", 7000)
    assert events(capsys)[-1]["reason"] == "gpu_busy"


def test_memory_is_waited_for_too(stage, monkeypatch, capsys):
    texts = iter([f"MemTotal: 32000000 kB\nMemAvailable: {free} kB\n" for free in (1_000_000, 20_000_000)])
    monkeypatch.setattr(stagelib.Path, "read_text", lambda _: next(texts))
    stage.require_free_memory("load", 9000)
    assert "Waiting for memory" in events(capsys)[0]["message"]


def test_without_a_figure_for_memory_it_goes_on(stage, monkeypatch):
    monkeypatch.setattr(stagelib.Path, "read_text", lambda _: "MemTotal: 32000000 kB\n")
    stage.require_free_memory("load", 9000)
