"""Regression tests for todo snapshot injection after context compression (GHSA-xq8w-9jvx-gm3v / CVE-2026-10221)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from agent.context_compressor import SUMMARY_PREFIX
from agent.conversation_compression import compress_context
from tools.todo_tool import TODO_INJECTION_HEADER, TodoStore


def _make_agent(tmp_path: Path, compressed_tail: dict, todos: list[dict]):
    store = TodoStore()
    store.write(todos)

    compressor = MagicMock()
    compressor.compress.return_value = [
        {"role": "user", "content": "[CONTEXT COMPACTION] summary"},
        {"role": "assistant", "content": "acknowledged"},
        compressed_tail,
    ]
    compressor.get_active_focus_topic.return_value = None
    compressor._last_compress_aborted = False
    compressor._last_summary_error = None
    compressor._last_aux_model_failure_model = None
    compressor._last_aux_model_failure_error = None
    compressor.last_compression_tokens = 100
    compressor.last_compression_method = "summary"
    compressor.compression_count = 1

    agent = SimpleNamespace(
        session_id="S1",
        _session_db=None,
        _todo_store=store,
        context_compressor=compressor,
        _memory_manager=None,
        _context_engine=None,
        _compression_feasibility_checked=True,
        _emit_status=MagicMock(),
        _emit_warning=MagicMock(),
        _invalidate_system_prompt=MagicMock(),
        _build_system_prompt=MagicMock(return_value="sys"),
        _cached_system_prompt="sys",
        _status_callback=None,
        _last_aux_fallback_warning_key=None,
        platform="cli",
        model="test-model",
        _compression_lock_dir=tmp_path,
        _compression_lock_timeout=5.0,
        _log_prefix="",
        log_prefix="",
        tools=None,
        _vprint=MagicMock(),
        quiet_mode=True,
    )
    return agent


def test_snapshot_merges_into_trailing_real_user_turn(tmp_path: Path):
    agent = _make_agent(
        tmp_path,
        {"role": "user", "content": "tail question"},
        [{"id": "t1", "content": "task A", "status": "pending"}],
    )
    compressed, _ = compress_context(
        agent,
        [{"role": "user", "content": f"m{i}"} if i % 2 == 0 else {"role": "assistant", "content": f"r{i}"} for i in range(6)],
        "sys",
        approx_tokens=120_000,
    )

    assert len(compressed) == 3
    tail = compressed[-1]
    assert tail["role"] == "user"
    assert "tail question" in tail["content"]
    assert "task A" in tail["content"]
    assert not any(
        prev.get("role") == cur.get("role") == "user"
        for prev, cur in zip(compressed, compressed[1:])
    )


def test_snapshot_stays_standalone_after_summary_as_user_tail(tmp_path: Path):
    summary_as_user = f"{SUMMARY_PREFIX}\nzero-user summary body"
    agent = _make_agent(
        tmp_path,
        {"role": "user", "content": summary_as_user},
        [{"id": "t1", "content": "task A", "status": "pending"}],
    )
    compressed, _ = compress_context(
        agent,
        [{"role": "user", "content": f"m{i}"} if i % 2 == 0 else {"role": "assistant", "content": f"r{i}"} for i in range(6)],
        "sys",
        approx_tokens=120_000,
    )

    tail = compressed[-1]
    assert tail.get("_todo_snapshot_synthetic") is True
    assert "task A" in tail["content"]
    assert compressed[-2]["content"].startswith(SUMMARY_PREFIX)


def test_stale_snapshot_row_is_refreshed_not_stacked(tmp_path: Path):
    stale = f"{TODO_INJECTION_HEADER}\n- [ ] t0. old finished task (pending)"
    agent = _make_agent(
        tmp_path,
        {"role": "user", "content": stale},
        [{"id": "t1", "content": "task A", "status": "pending"}],
    )
    compressed, _ = compress_context(
        agent,
        [{"role": "user", "content": f"m{i}"} if i % 2 == 0 else {"role": "assistant", "content": f"r{i}"} for i in range(6)],
        "sys",
        approx_tokens=120_000,
    )

    tail = compressed[-1]
    assert tail.get("_todo_snapshot_synthetic") is True
    assert "task A" in tail["content"]
    assert "old finished task" not in tail["content"]
    assert (
        sum(
            1
            for m in compressed
            if str(m.get("content") or "").startswith(TODO_INJECTION_HEADER)
        )
        == 1
    )


def test_previously_merged_snapshot_is_stripped_before_reinjection(tmp_path: Path):
    previously_merged = (
        "please fix the login bug\n\n"
        f"{TODO_INJECTION_HEADER}\n- [ ] t0. old finished task (pending)"
    )
    agent = _make_agent(
        tmp_path,
        {"role": "user", "content": previously_merged},
        [{"id": "t1", "content": "task A", "status": "pending"}],
    )
    compressed, _ = compress_context(
        agent,
        [{"role": "user", "content": f"m{i}"} if i % 2 == 0 else {"role": "assistant", "content": f"r{i}"} for i in range(6)],
        "sys",
        approx_tokens=120_000,
    )

    tail = compressed[-1]
    assert tail["role"] == "user"
    assert "please fix the login bug" in tail["content"]
    assert "task A" in tail["content"]
    assert "old finished task" not in tail["content"]
    assert tail["content"].count(TODO_INJECTION_HEADER) == 1


def test_empty_todo_store_injects_nothing(tmp_path: Path):
    agent = _make_agent(
        tmp_path,
        {"role": "user", "content": "tail"},
        [{"id": "t1", "content": "done thing", "status": "completed"}],
    )
    compressed, _ = compress_context(
        agent,
        [{"role": "user", "content": f"m{i}"} if i % 2 == 0 else {"role": "assistant", "content": f"r{i}"} for i in range(6)],
        "sys",
        approx_tokens=120_000,
    )

    assert len(compressed) == 3
    assert not any(
        TODO_INJECTION_HEADER in str(m.get("content") or "") for m in compressed
    )
