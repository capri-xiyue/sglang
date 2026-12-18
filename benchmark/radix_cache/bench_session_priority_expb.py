#!/usr/bin/env python3
"""Layered Option-A Benchmark on real DeepSeek-V4 FreeInference traces (expb_ds47_256k.json).

Supports two modes:
  1. CPU exact SGLang RadixTree simulation (default):
     Uses the real SGLang LRUStrategy and SessionPriorityStrategy modules to
     compare 6 arms apples-to-apples:
       - lru
       - inband_max   (1-turn lag, request-time guess, max aggregation, TTL-only)
       - oob_max      (0-turn lag OOB update_session_priority + close_session, max)
       - oob_sum_noclose (0-turn lag OOB update_session_priority only, sum, TTL-only)
       - oob_sum      (Option A full: 0-turn lag OOB update + close, sum)
       - oracle       (clairvoyant Agent-Oracle upper bound)

  2. Real-GPU live HTTP benchmark (--live-url http://127.0.0.1:30000):
     Replays the exact block_hash prefix structure as deterministic token IDs
     against a live SGLang server via /v1/completions + X-SGLang-Session-Id,
     issuing real async POST /update_session_priority and POST /close_session
     requests on every response completion in Option-A arms.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import deque
from dataclasses import dataclass, field
import heapq
import importlib.util
import json
import math
from pathlib import Path
import statistics
import sys
import time
from types import SimpleNamespace
from typing import Any, Optional


def _load_sglang_strategies():
    repo_root = Path(__file__).resolve().parents[2]
    mem_cache = repo_root / "python" / "sglang" / "srt" / "mem_cache"

    def _load(name: str, path: Path):
        spec = importlib.util.spec_from_file_location(name, str(path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    evict_mod = _load("_bench_evict_policy", mem_cache / "evict_policy.py")
    saved = {
        k: sys.modules.get(k)
        for k in (
            "sglang",
            "sglang.srt",
            "sglang.srt.mem_cache",
            "sglang.srt.mem_cache.evict_policy",
        )
    }
    try:
        for pkg in ("sglang", "sglang.srt", "sglang.srt.mem_cache"):
            if pkg not in sys.modules:
                sys.modules[pkg] = SimpleNamespace(__path__=[])  # type: ignore[assignment]
        sys.modules["sglang.srt.mem_cache.evict_policy"] = evict_mod
        sp_mod = _load("_bench_session_priority", mem_cache / "session_priority.py")
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev

    return evict_mod.LRUStrategy, sp_mod.SessionPriorityStrategy


# ---------------------------------------------------------------------------
# External Router-side TransitionLearner (CacheScout §3.2)
# ---------------------------------------------------------------------------


class TransitionLearner:
    """Router-side 4-level backoff sliding-window median return-rate learner."""

    def __init__(
        self,
        window: int = 4096,
        n_min: int = 8,
        s_max: int = 4,
        default_gap: float = 10.0,
        min_gap: float = 0.05,
    ) -> None:
        self.window = window
        self.n_min = n_min
        self.s_max = s_max
        self.default_gap = default_gap
        self.min_gap = min_gap
        self._buf: deque[tuple[str, int, str, bool, float]] = deque()
        self._pools: dict[tuple, list[tuple[bool, float]]] = {}

    def _keys(self, role: str, step: int, action: str) -> tuple[tuple, ...]:
        s = min(max(step, 1), self.s_max)
        return (
            ("type", role, s, action),
            ("ra", role, action),
            ("role", role),
            ("global",),
        )

    def observe(
        self, role: str, step: int, action: str, ended: bool, gap: float
    ) -> None:
        rec = (role, step, action, ended, max(self.min_gap, gap) if not ended else 0.0)
        if len(self._buf) >= self.window:
            old = self._buf.popleft()
            orole, ostep, oact, oend, ogap = old
            for k in self._keys(orole, ostep, oact):
                lst = self._pools.get(k)
                if lst:
                    try:
                        lst.remove((oend, ogap))
                    except ValueError:
                        pass
                    if not lst:
                        self._pools.pop(k, None)
        self._buf.append(rec)
        for k in self._keys(role, step, action):
            self._pools.setdefault(k, []).append((ended, rec[4]))

    def predict(self, role: str, step: int, action: str) -> tuple[float, float, float]:
        chosen = None
        for k in self._keys(role, step, action):
            lst = self._pools.get(k)
            if lst and len(lst) >= self.n_min:
                chosen = lst
                break
        if chosen is None:
            return (1.0 / self.default_gap, 1.0, self.default_gap)
        gaps = sorted(g for ended, g in chosen if not ended)
        n = len(chosen)
        if not gaps:
            return (0.0, 0.0, self.default_gap)
        rho = len(gaps) / n
        med = max(self.min_gap, gaps[len(gaps) // 2])
        return (rho / med, rho, med)


# ---------------------------------------------------------------------------
# Trace Loading (expb_ds47_256k.json)
# ---------------------------------------------------------------------------


@dataclass
class TraceEvent:
    trace_id: str
    agent_id: str  # flat unique engine session_id: "<trace_id>:<agent>"
    parent_agent_id: Optional[str]
    role: str
    step: int
    action: str
    stop: str
    t_rel: float
    api_time: float
    prompt_tokens: int
    output_tokens: int
    block_hashes: tuple[int, ...]
    block_size: int
    # Ground-truth future info (ONLY used for Oracle & MRE evaluation!)
    next_gap_s: Optional[float] = None
    is_last_turn_of_agent: bool = False
    is_last_turn_of_trace: bool = False


def load_expb_traces(path: str, max_traces: Optional[int] = None) -> list[list[TraceEvent]]:
    """Load expb_ds47_256k.json into per-trace chronologically sorted event lists."""
    with open(path) as f:
        data = json.load(f)
    rows = data["rows"]
    if max_traces is not None:
        rows = rows[:max_traces]

    traces: list[list[TraceEvent]] = []
    for entry in rows:
        row = entry["row"]
        tid = str(row["id"])
        bsize = int(row.get("block_size", 64))
        raw_events: list[TraceEvent] = []

        def _walk(items: list[dict], cur_agent: str, parent_agent: Optional[str]):
            for it in items:
                if it.get("type") == "subagent" or "requests" in it:
                    sub_id = str(it.get("agent_id") or f"sub_{len(raw_events)}")
                    sub_parent = str(it.get("parent_agent_id") or cur_agent)
                    _walk(it.get("requests") or [], sub_id, sub_parent)
                else:
                    hids = tuple(int(x) for x in (it.get("hash_ids") or []))
                    if not hids:
                        continue
                    raw_events.append(
                        TraceEvent(
                            trace_id=tid,
                            agent_id=f"{tid}:{cur_agent}",
                            parent_agent_id=(
                                f"{tid}:{parent_agent}" if parent_agent is not None else None
                            ),
                            role=str(it.get("role") or "main"),
                            step=int(it.get("step") or 1),
                            action=str(it.get("action") or "unknown"),
                            stop=str(it.get("stop") or "unknown"),
                            t_rel=float(it.get("t") or 0.0),
                            api_time=max(0.05, float(it.get("api_time") or 0.5)),
                            prompt_tokens=int(it.get("in") or len(hids) * bsize),
                            output_tokens=max(1, int(it.get("out") or 64)),
                            block_hashes=hids,
                            block_size=bsize,
                        )
                    )

        _walk(row.get("requests") or [], "main", None)
        if not raw_events:
            continue
        raw_events.sort(key=lambda e: e.t_rel)
        # Normalize t_rel to start at 0
        t0 = raw_events[0].t_rel
        for ev in raw_events:
            ev.t_rel -= t0

        # Compute ground-truth next_gap_s & is_last_turn_of_agent per agent
        by_agent: dict[str, list[TraceEvent]] = {}
        for ev in raw_events:
            by_agent.setdefault(ev.agent_id, []).append(ev)
        for evs in by_agent.values():
            for i, ev in enumerate(evs):
                if i + 1 < len(evs):
                    finish_t = ev.t_rel + ev.api_time
                    ev.next_gap_s = max(0.05, evs[i + 1].t_rel - finish_t)
                    ev.is_last_turn_of_agent = False
                else:
                    ev.next_gap_s = None
                    ev.is_last_turn_of_agent = True
        raw_events[-1].is_last_turn_of_trace = True
        traces.append(raw_events)
    return traces


def build_concurrent_schedule(
    traces: list[list[TraceEvent]], concurrency: int = 16
) -> list[tuple[float, TraceEvent]]:
    """Pack traces across `concurrency` slots so multiple real agent sessions overlap."""
    slot_free_at = [0.0] * concurrency
    scheduled: list[tuple[float, TraceEvent]] = []
    # Sort longest traces first or preserve order; round-robin earliest-free slot
    for tr in traces:
        slot = min(range(concurrency), key=lambda i: slot_free_at[i])
        base_t = slot_free_at[slot]
        end_t = base_t
        for ev in tr:
            arr = base_t + ev.t_rel
            scheduled.append((arr, ev))
            end_t = max(end_t, arr + ev.api_time)
        slot_free_at[slot] = end_t + 1.0
    scheduled.sort(key=lambda x: x[0])
    return scheduled


# ---------------------------------------------------------------------------
# Exact SGLang RadixTree Simulator (CPU)
# ---------------------------------------------------------------------------


class _SimNode:
    __slots__ = (
        "id",
        "key",
        "parent",
        "children",
        "last_access_time",
        "evicted",
        "_sp_score",
        "_sp_ref_count",
        "_sp_holds",
    )
    _next_id = 1

    def __init__(self, key: tuple[int, ...], parent: Optional[_SimNode], ts: float):
        self.id = _SimNode._next_id
        _SimNode._next_id += 1
        self.key = key
        self.parent = parent
        self.children: dict[int, _SimNode] = {}
        self.last_access_time = ts
        self.evicted = False
        self._sp_score = 0.0
        self._sp_ref_count = 0

    def __lt__(self, other: _SimNode) -> bool:
        return self.id < other.id


class _SimRadixTree:
    """Exact block-level RadixTree running real SGLang eviction strategies."""

    def __init__(self, capacity_blocks: int, strategy: Any, is_sp: bool):
        self.capacity = capacity_blocks
        self.strategy = strategy
        self.is_sp = is_sp
        self.root = _SimNode((), None, 0.0)
        self.leaves: set[_SimNode] = set()
        self.used_blocks = 0
        self.evict_calls = 0
        self.evict_time_s = 0.0
        self.oob_calls = 0
        self.oob_time_s = 0.0

    def _split(self, child: _SimNode, k: int) -> _SimNode:
        parent = child.parent
        assert parent is not None
        new_node = _SimNode(child.key[:k], parent, child.last_access_time)
        child.key = child.key[k:]
        child.parent = new_node
        new_node.children[child.key[0]] = child
        parent.children[new_node.key[0]] = new_node
        if self.is_sp:
            self.strategy.on_node_split(new_node, child)
        return new_node

    def match_and_insert(
        self,
        key: tuple[int, ...],
        ts: float,
        session_id: Optional[str],
    ) -> tuple[int, _SimNode]:
        # 1. Prefix match
        node = self.root
        matched = 0
        rem = key
        while rem and rem[0] in node.children:
            child = node.children[rem[0]]
            k = 0
            lim = min(len(child.key), len(rem))
            while k < lim and child.key[k] == rem[k]:
                k += 1
            if k < len(child.key):
                child = self._split(child, k)
            child.last_access_time = ts
            matched += k
            node = child
            rem = rem[k:]

        # 2. Evict if needed (protecting matched path nodes!)
        need = len(rem)
        if need > 0 and self.used_blocks + need > self.capacity:
            protected = set()
            cur = node
            while cur is not None:
                protected.add(cur.id)
                cur = cur.parent
            to_free = self.used_blocks + need - self.capacity
            self._evict(to_free, protected)

        # 3. Insert suffix
        if rem:
            if node in self.leaves:
                self.leaves.remove(node)
            leaf = _SimNode(rem, node, ts)
            node.children[rem[0]] = leaf
            self.leaves.add(leaf)
            self.used_blocks += len(rem)
            node = leaf

        # 4. Anchor session at completion
        if self.is_sp and session_id is not None:
            self.strategy.on_request_finished(SimpleNamespace(session_id=session_id), node)

        return matched, node

    def _evict(self, num_blocks: int, protected_ids: set[int]) -> None:
        t0 = time.perf_counter()
        self.evict_calls += 1
        if self.is_sp:
            self.strategy.expire_stale_sessions()
        heap = [
            (self.strategy.get_priority(n), n)
            for n in self.leaves
            if n.id not in protected_ids
        ]
        heapq.heapify(heap)
        freed = 0
        while freed < num_blocks and heap:
            _, victim = heapq.heappop(heap)
            if victim.evicted or victim.id in protected_ids or victim.children:
                continue
            self.leaves.discard(victim)
            parent = victim.parent
            assert parent is not None
            parent.children.pop(victim.key[0], None)
            victim.evicted = True
            freed += len(victim.key)
            self.used_blocks -= len(victim.key)
            if self.is_sp:
                self.strategy.on_node_evicted(victim)
            if parent is not self.root and not parent.children:
                self.leaves.add(parent)
                if parent.id not in protected_ids:
                    heapq.heappush(heap, (self.strategy.get_priority(parent), parent))
        self.evict_time_s += time.perf_counter() - t0


def run_cpu_arm(
    arm: str,
    schedule: list[tuple[float, TraceEvent]],
    capacity_blocks: int,
    LRUStrategy: Any,
    SessionPriorityStrategy: Any,
    ttl_s: float = 600.0,
) -> dict[str, Any]:
    sim_time = [0.0]
    clock = lambda: sim_time[0]

    if arm == "lru":
        strat = LRUStrategy()
        tree = _SimRadixTree(capacity_blocks, strat, is_sp=False)
    else:
        agg = "max" if arm in ("inband_max", "oob_max") else "sum"
        strat = SessionPriorityStrategy(
            default_priority=0.0, default_ttl_s=ttl_s, aggregation=agg, clock=clock
        )
        tree = _SimRadixTree(capacity_blocks, strat, is_sp=True)

    learner = TransitionLearner()
    # Router per-agent state for learning & in-band vs OOB simulation
    last_turn: dict[str, tuple[str, int, str, float]] = {}  # agent_id -> (role, step, action, finish_ts)
    children_of: dict[str, set[str]] = {}
    finished_subagents: set[str] = set()

    total_blocks = 0
    hit_blocks = 0
    mre_errs: list[float] = []

    for arr_t, ev in schedule:
        sim_time[0] = arr_t
        # Make block hashes globally unique per trace (matching hash_id_scope=per_trace)
        tid_prefix = hash(ev.trace_id) & 0xFFFFFFFF
        key = tuple((tid_prefix << 32) | h for h in ev.block_hashes)

        # Router arrival observation -> close previous idle gap in learner
        prev = last_turn.get(ev.agent_id)
        if prev is not None:
            prole, pstep, pact, pfin = prev
            gap = max(0.05, arr_t - pfin)
            learner.observe(prole, pstep, pact, ended=False, gap=gap)
        if ev.parent_agent_id is not None:
            children_of.setdefault(ev.parent_agent_id, set()).add(ev.agent_id)

        # Parent resuming retires finished child subagents (Commit 1 heuristic)
        if arm in ("oob_sum", "oob_sum_adpttl", "oob_max") and ev.agent_id in children_of:
            for csid in list(children_of[ev.agent_id]):
                if csid in finished_subagents:
                    finished_subagents.discard(csid)
                    children_of[ev.agent_id].discard(csid)
                    t0 = time.perf_counter()
                    strat.on_session_released(csid)
                    tree.oob_calls += 1
                    tree.oob_time_s += time.perf_counter() - t0

        # In-band (1-turn lag): Router MUST guess priority BEFORE decode using previous turn's action!
        inband_prio = None
        if arm == "inband_max":
            if prev is not None:
                inband_prio, _, _ = learner.predict(prev[0], prev[1], prev[2])
            else:
                inband_prio, _, _ = learner.predict(ev.role, ev.step, "unknown")

        # Execute request on SGLang RadixTree
        matched, _ = tree.match_and_insert(
            key,
            ts=arr_t,
            session_id=(ev.agent_id if arm != "lru" else None),
        )
        total_blocks += len(key)
        hit_blocks += matched

        # Request finishes at arr_t + api_time
        fin_t = arr_t + ev.api_time
        sim_time[0] = fin_t
        last_turn[ev.agent_id] = (ev.role, ev.step, ev.action, fin_t)

        # Measure learner MRE on returning turns
        pred_rate, _, pred_gap = learner.predict(ev.role, ev.step, ev.action)
        if ev.next_gap_s is not None and ev.next_gap_s > 0:
            mre_errs.append(abs(pred_gap - ev.next_gap_s) / ev.next_gap_s)

        if ev.is_last_turn_of_agent:
            learner.observe(ev.role, ev.step, ev.action, ended=True, gap=0.0)
            if ev.parent_agent_id is not None:
                finished_subagents.add(ev.agent_id)

        if arm == "lru":
            continue

        # Apply priority according to arm
        t0 = time.perf_counter()
        if arm == "inband_max":
            # Applied at completion, but value was frozen at admission (1-turn lag), no /close_session.
            strat.update_session_priority(ev.agent_id, inband_prio or 0.0, ttl_s=ttl_s)
        elif arm == "oob_sum_noclose":
            # OOB 0-turn lag update, but NO /close_session (tests TTL-only ablation).
            if ev.action == "end_turn":
                strat.update_session_priority(ev.agent_id, 0.0, ttl_s=ttl_s)
            else:
                strat.update_session_priority(ev.agent_id, pred_rate, ttl_s=ttl_s)
        elif arm == "oob_sum_adpttl":
            # Option A full + per-turn adaptive TTL proportional to predicted gap
            # (zero extra RPCs; prevents stalled fast-tool outliers from squatting in HBM).
            if ev.is_last_turn_of_agent and (
                ev.stop == "stop" or ev.action == "end_turn"
            ):
                strat.on_session_released(ev.agent_id)
            else:
                adp_ttl = min(max(5.0 * pred_gap, 10.0), 600.0)
                strat.update_session_priority(ev.agent_id, pred_rate, ttl_s=adp_ttl)
            if ev.is_last_turn_of_trace:
                strat.on_session_released(ev.trace_id)
        elif arm in ("oob_sum", "oob_max"):
            # Full Option A: OOB 0-turn lag update + /close_session on agent/subagent end.
            if ev.is_last_turn_of_agent and (
                ev.stop == "stop" or ev.action == "end_turn"
            ):
                strat.on_session_released(ev.agent_id)
            else:
                strat.update_session_priority(ev.agent_id, pred_rate, ttl_s=ttl_s)
            if ev.is_last_turn_of_trace:
                strat.on_session_released(ev.trace_id)
        elif arm == "oracle":
            if ev.is_last_turn_of_agent or ev.next_gap_s is None:
                strat.on_session_released(ev.agent_id)
            else:
                strat.update_session_priority(ev.agent_id, 1.0 / ev.next_gap_s, ttl_s=ttl_s)
        tree.oob_calls += 1
        tree.oob_time_s += time.perf_counter() - t0

    hit_rate = 100.0 * hit_blocks / max(1, total_blocks)
    miss_blocks = total_blocks - hit_blocks
    return {
        "arm": arm,
        "hit_rate": hit_rate,
        "hit_blocks": hit_blocks,
        "miss_blocks": miss_blocks,
        "total_blocks": total_blocks,
        "mre_pct": 100.0 * statistics.median(mre_errs) if mre_errs else 0.0,
        "evict_us": (tree.evict_time_s * 1e6 / tree.evict_calls) if tree.evict_calls else 0.0,
        "oob_us": (tree.oob_time_s * 1e6 / tree.oob_calls) if tree.oob_calls else 0.0,
    }


# ---------------------------------------------------------------------------
# Real-GPU Live HTTP Benchmark Mode (--live-url)
# ---------------------------------------------------------------------------


async def run_live_benchmark(args: argparse.Namespace) -> None:
    import http.client
    from urllib.parse import urlparse

    traces = load_expb_traces(args.trace, max_traces=args.max_traces)
    block_tokens = args.block_tokens
    max_blocks = max(1, args.max_prompt_tokens // block_tokens)
    vocab_min, vocab_max = 1000, 30000

    def _block_to_tokens(trace_idx: int, hid: int) -> list[int]:
        seed = ((trace_idx + 1) * 1315423911 ^ (hid * 2654435761)) & 0x7FFFFFFF
        span = vocab_max - vocab_min
        return [vocab_min + ((seed + i * 7919) % span) for i in range(block_tokens)]

    learner = TransitionLearner()
    sem = asyncio.Semaphore(args.max_inflight)
    parsed = urlparse(args.live_url.rstrip("/"))
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)

    results: list[dict[str, Any]] = []
    oob_latencies_ms: list[float] = []
    oob_counts = {"update": 0, "close": 0, "error": 0}
    learner_lock = asyncio.Lock()

    def _post_json(path: str, payload: dict[str, Any], timeout: float = 30.0) -> tuple[int, bytes]:
        body = json.dumps(payload).encode("utf-8")
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
        try:
            conn.request("POST", path, body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw = resp.read()
            return resp.status, raw
        finally:
            conn.close()

    def _post_generate_stream(payload: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
        """Stream /generate SSE to measure exact client-side TTFT and E2E."""
        body = json.dumps(payload).encode("utf-8")
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
        t0 = time.perf_counter()
        ttft_ms: Optional[float] = None
        last_obj: dict[str, Any] = {}
        try:
            conn.request("POST", "/generate", body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            if resp.status != 200:
                err_body = resp.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"/generate HTTP {resp.status}: {err_body[:300]}")
            while True:
                line = resp.readline()
                if not line:
                    break
                if line.startswith(b"data: "):
                    chunk = line[6:].strip()
                    if not chunk or chunk == b"[DONE]":
                        continue
                    obj = json.loads(chunk.decode("utf-8"))
                    if ttft_ms is None:
                        meta = obj.get("meta_info") or {}
                        if meta.get("completion_tokens", 0) >= 1 or obj.get("text"):
                            ttft_ms = (time.perf_counter() - t0) * 1000.0
                    last_obj = obj
            e2e_ms = (time.perf_counter() - t0) * 1000.0
            if ttft_ms is None:
                ttft_ms = e2e_ms
            meta = last_obj.get("meta_info") or {}
            return {
                "prompt_tokens": int(meta.get("prompt_tokens") or len(payload["input_ids"])),
                "cached_tokens": int(meta.get("cached_tokens") or 0),
                "completion_tokens": int(meta.get("completion_tokens") or payload["sampling_params"]["max_new_tokens"]),
                "ttft_ms": ttft_ms,
                "e2e_ms": e2e_ms,
            }
        finally:
            conn.close()

    async def _send_oob(path: str, payload: dict[str, Any], kind: str) -> None:
        t0 = time.perf_counter()
        try:
            status, _ = await asyncio.to_thread(_post_json, path, payload, 5.0)
            if 200 <= status < 300:
                oob_counts[kind] += 1
                oob_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            else:
                oob_counts["error"] += 1
        except Exception:
            oob_counts["error"] += 1

    # Flush cache before arm starts
    try:
        await asyncio.to_thread(_post_json, "/flush_cache", {}, 15.0)
    except Exception as e:
        print(f"[warn] /flush_cache failed: {e}", file=sys.stderr)

    trace_queue: asyncio.Queue[tuple[int, list[TraceEvent]]] = asyncio.Queue()
    for idx, tr in enumerate(traces):
        trace_queue.put_nowait((idx, tr))

    t_bench_start = time.perf_counter()
    bg_tasks: list[asyncio.Task] = []

    async def _worker(worker_id: int) -> None:
        # Slight initial stagger so concurrent traces interleave smoothly.
        await asyncio.sleep(worker_id * 0.05)
        while not trace_queue.empty():
            try:
                t_idx, tr = trace_queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            last_finish: dict[str, tuple[str, int, str, float]] = {}
            children_of: dict[str, set[str]] = {}
            finished_subagents: set[str] = set()
            prev_t_rel = 0.0
            for ev in tr:
                dt = max(0.0, (ev.t_rel - prev_t_rel) * args.time_scale)
                if dt > 0:
                    await asyncio.sleep(min(dt, args.max_sleep_s))
                prev_t_rel = ev.t_rel

                hashes = ev.block_hashes[:max_blocks]
                prompt_ids: list[int] = []
                for h in hashes:
                    prompt_ids.extend(_block_to_tokens(t_idx, h))
                out_toks = min(max(1, ev.output_tokens), args.max_output_tokens)

                arr_now = time.perf_counter()
                inband_prio = None
                to_close_children: list[str] = []
                async with learner_lock:
                    prev = last_finish.get(ev.agent_id)
                    if prev is not None:
                        learner.observe(
                            prev[0], prev[1], prev[2], ended=False, gap=max(0.05, arr_now - prev[3])
                        )
                    if ev.parent_agent_id is not None:
                        children_of.setdefault(ev.parent_agent_id, set()).add(ev.agent_id)
                    if args.arm == "oob_sum" and ev.agent_id in children_of:
                        for csid in list(children_of[ev.agent_id]):
                            if csid in finished_subagents:
                                finished_subagents.discard(csid)
                                children_of[ev.agent_id].discard(csid)
                                to_close_children.append(csid)
                    if args.arm == "inband":
                        if prev is not None:
                            inband_prio, _, _ = learner.predict(prev[0], prev[1], prev[2])
                        else:
                            inband_prio, _, _ = learner.predict(ev.role, ev.step, "unknown")

                for csid in to_close_children:
                    bg_tasks.append(
                        asyncio.create_task(_send_oob("/close_session", {"session_id": csid}, "close"))
                    )

                payload: dict[str, Any] = {
                    "input_ids": prompt_ids,
                    "stream": True,
                    "sampling_params": {
                        "max_new_tokens": out_toks,
                        "temperature": 0.0,
                        "ignore_eos": True,
                    },
                }
                if args.arm != "lru":
                    payload["session_id"] = ev.agent_id

                async with sem:
                    rec = await asyncio.to_thread(_post_generate_stream, payload, 300.0)
                fin_now = time.perf_counter()
                results.append(rec)

                async with learner_lock:
                    last_finish[ev.agent_id] = (ev.role, ev.step, ev.action, fin_now)
                    pred_rate, _, pred_gap = learner.predict(ev.role, ev.step, ev.action)
                    if ev.is_last_turn_of_agent:
                        learner.observe(ev.role, ev.step, ev.action, ended=True, gap=0.0)
                        if ev.parent_agent_id is not None:
                            finished_subagents.add(ev.agent_id)

                if args.arm == "inband":
                    bg_tasks.append(
                        asyncio.create_task(
                            _send_oob(
                                "/update_session_priority",
                                {"session_id": ev.agent_id, "priority": inband_prio or 0.0, "ttl_s": args.ttl_s},
                                "update",
                            )
                        )
                    )
                elif args.arm == "oob_sum":
                    if ev.is_last_turn_of_agent and (ev.stop == "stop" or ev.action == "end_turn"):
                        bg_tasks.append(
                            asyncio.create_task(_send_oob("/close_session", {"session_id": ev.agent_id}, "close"))
                        )
                    else:
                        ttl_send = (
                            min(max(5.0 * pred_gap, 3.0), args.ttl_s)
                            if args.adaptive_ttl
                            else args.ttl_s
                        )
                        bg_tasks.append(
                            asyncio.create_task(
                                _send_oob(
                                    "/update_session_priority",
                                    {"session_id": ev.agent_id, "priority": pred_rate, "ttl_s": ttl_send},
                                    "update",
                                )
                            )
                        )
                    if ev.is_last_turn_of_trace:
                        bg_tasks.append(
                            asyncio.create_task(_send_oob("/close_session", {"session_id": ev.trace_id}, "close"))
                        )

    workers = [asyncio.create_task(_worker(i)) for i in range(args.concurrency)]
    await asyncio.gather(*workers)
    if bg_tasks:
        await asyncio.gather(*bg_tasks, return_exceptions=True)
    wall_s = time.perf_counter() - t_bench_start

    tot_p = sum(r["prompt_tokens"] for r in results)
    tot_c = sum(r["cached_tokens"] for r in results)
    uncached = tot_p - tot_c
    ttfts = sorted(r["ttft_ms"] for r in results)
    e2es = sorted(r["e2e_ms"] for r in results)

    def _pct(arr: list[float], q: float) -> float:
        return round(arr[min(len(arr) - 1, int(len(arr) * q))], 1) if arr else 0.0

    summary = {
        "arm": args.arm,
        "requests": len(results),
        "wall_s": round(wall_s, 2),
        "req_per_s": round(len(results) / max(0.001, wall_s), 2),
        "prompt_tokens": tot_p,
        "cached_tokens": tot_c,
        "uncached_tokens_per_req": round(uncached / max(1, len(results)), 1),
        "hit_rate_pct": round(100.0 * tot_c / max(1, tot_p), 2),
        "ttft_mean_ms": round(sum(ttfts) / max(1, len(ttfts)), 1),
        "ttft_p50_ms": _pct(ttfts, 0.50),
        "ttft_p90_ms": _pct(ttfts, 0.90),
        "ttft_p99_ms": _pct(ttfts, 0.99),
        "e2e_mean_ms": round(sum(e2es) / max(1, len(e2es)), 1),
        "e2e_p50_ms": _pct(e2es, 0.50),
        "e2e_p90_ms": _pct(e2es, 0.90),
        "oob_counts": oob_counts,
        "oob_p50_ms": round(statistics.median(oob_latencies_ms), 2) if oob_latencies_ms else 0.0,
        "oob_p99_ms": _pct(sorted(oob_latencies_ms), 0.99) if oob_latencies_ms else 0.0,
    }
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", default="/tmp/freeinference/expb_ds47_256k.json")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--capacities-k", type=str, default="256,512,768,1024,1536", help="KV cache capacities in K tokens (CPU sim)")
    parser.add_argument("--ttl-s", type=float, default=600.0)
    parser.add_argument("--max-traces", type=int, default=None)
    # Live GPU server options
    parser.add_argument("--live-url", type=str, default=None)
    parser.add_argument("--arm", type=str, default="oob_sum", choices=["lru", "inband", "oob_sum"])
    parser.add_argument("--max-inflight", type=int, default=32)
    parser.add_argument("--block-tokens", type=int, default=16)
    parser.add_argument("--max-prompt-tokens", type=int, default=38912)
    parser.add_argument("--max-output-tokens", type=int, default=16)
    parser.add_argument("--time-scale", type=float, default=0.02)
    parser.add_argument("--max-sleep-s", type=float, default=6.0)
    parser.add_argument("--adaptive-ttl", action="store_true")
    args = parser.parse_args()

    if args.live_url:
        asyncio.run(run_live_benchmark(args))
        return

    LRUStrategy, SessionPriorityStrategy = _load_sglang_strategies()
    traces = load_expb_traces(args.trace, max_traces=args.max_traces)
    schedule = build_concurrent_schedule(traces, concurrency=args.concurrency)
    bsize = traces[0][0].block_size if traces else 64
    total_reqs = len(schedule)
    unlimited = run_cpu_arm("lru", schedule, 10**9, LRUStrategy, SessionPriorityStrategy)

    print(
        f"Dataset: {args.trace} | traces={len(traces)} | reqs={total_reqs} | "
        f"block_size={bsize} | concurrency={args.concurrency} | "
        f"unlimited_hit_ceiling={unlimited['hit_rate']:.2f}%"
    )
    print()

    arms = ["lru", "inband_max", "oob_max", "oob_sum_noclose", "oob_sum", "oob_sum_adpttl", "oracle"]
    caps_k = [int(x) for x in args.capacities_k.split(",") if x.strip()]

    header = (
        f"{'Cap':>7} | {'LRU':>7} | {'InBand':>7} | {'OOB-Max':>7} | "
        f"{'OOB-NoCls':>9} | {'OOB-Sum':>7} | {'AdpTTL':>7} | {'Oracle':>7} | "
        f"{'ΔAdp-LRU':>9} | {'ΔAdp-InB':>9} | {'Recomp':>8} | {'GapCls':>7}"
    )
    print(header)
    print("-" * len(header))

    for cap_k in caps_k:
        cap_blocks = (cap_k * 1024) // bsize
        res = {
            a: run_cpu_arm(a, schedule, cap_blocks, LRUStrategy, SessionPriorityStrategy, ttl_s=args.ttl_s)
            for a in arms
        }
        lru_h = res["lru"]["hit_rate"]
        inb_h = res["inband_max"]["hit_rate"]
        omax_h = res["oob_max"]["hit_rate"]
        onoc_h = res["oob_sum_noclose"]["hit_rate"]
        osum_h = res["oob_sum"]["hit_rate"]
        adp_h = res["oob_sum_adpttl"]["hit_rate"]
        ora_h = res["oracle"]["hit_rate"]
        d_lru = adp_h - lru_h
        d_inb = adp_h - inb_h
        recomp = 100.0 * (res["oob_sum_adpttl"]["miss_blocks"] - res["lru"]["miss_blocks"]) / max(1, res["lru"]["miss_blocks"])
        gap_cls = 100.0 * d_lru / (ora_h - lru_h) if (ora_h - lru_h) > 1e-6 else 0.0
        print(
            f"{cap_k:>5}K | {lru_h:>6.2f}% | {inb_h:>6.2f}% | {omax_h:>6.2f}% | "
            f"{onoc_h:>8.2f}% | {osum_h:>6.2f}% | {adp_h:>6.2f}% | {ora_h:>6.2f}% | "
            f"{d_lru:>+8.2f}pp | {d_inb:>+8.2f}pp | {recomp:>+7.1f}% | {gap_cls:>6.1f}%"
        )
    print()
    sample = run_cpu_arm("oob_sum", schedule, (caps_k[len(caps_k)//2] * 1024) // bsize, LRUStrategy, SessionPriorityStrategy, ttl_s=args.ttl_s)
    print(
        f"OOB-Sum diagnostics (@{caps_k[len(caps_k)//2]}K): "
        f"Learner MRE={sample['mre_pct']:.1f}%, "
        f"evict={sample['evict_us']:.1f} us/call, "
        f"oob_update={sample['oob_us']:.1f} us/call"
    )


if __name__ == "__main__":
    main()
