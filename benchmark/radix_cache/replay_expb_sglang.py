#!/usr/bin/env python3
"""Experiment-B aligned closed-loop multi-agent replay benchmark for SGLang.

Matches vllm_plugin/replay_bench.py 1:1 on:
  - Trace parser (`expb_ds47_256k_aligned.json`, orchestrator + parallel subagent waves)
  - Deterministic prefix-preserving 64-token block builder (blake2b, exact prompt length)
  - Poisson task arrival (`--rate`, `--max-active-tasks`, `--seed`, `--max-tool-sleep`)
  - Exact streaming TTFT & E2E latency + exact server-reported `cached_tokens / prompt_tokens`

In `--mode oob_sum`, runs an external Router-side CacheScout TransitionLearner
and dispatches real async fire-and-forget out-of-band HTTP calls:
  - POST /update_session_priority  (0-turn-lag rate + adaptive TTL)
  - POST /close_session            (immediate release on agent/subagent/task end)
"""

from __future__ import annotations

import argparse
import asyncio
from collections import deque
from dataclasses import dataclass, field
import hashlib
import http.client
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any, Optional
from urllib.parse import urlparse


@dataclass
class TurnSpec:
    task_id: str
    agent_id: str
    role: str
    step: int
    action: str
    in_tokens: int
    out_tokens: int
    tool_exec_sec: float
    hash_ids: list[int]
    agent_ended: bool = False
    task_ended: bool = False


@dataclass
class SubagentSpec:
    agent_id: str
    role: str
    turns: list[TurnSpec]


@dataclass
class OrchestratorStep:
    turn: TurnSpec
    spawned: list[SubagentSpec] = field(default_factory=list)


@dataclass
class TaskSpec:
    trace_idx: int
    task_id: str
    steps: list[OrchestratorStep]
    total_reqs: int


def parse_traces(traces_path: Path, max_tasks: int = 0) -> list[TaskSpec]:
    with open(traces_path) as f:
        data = json.load(f)
    rows = data.get("rows", [])
    if max_tasks > 0:
        rows = rows[:max_tasks]

    tasks: list[TaskSpec] = []
    for idx, entry in enumerate(rows):
        row = entry["row"]
        task_id = row["id"]
        raw_items = row["requests"]

        steps: list[OrchestratorStep] = []
        total_reqs = 0
        for item in raw_items:
            if item.get("type") == "subagent":
                sub_reqs = item.get("requests", [])
                if not sub_reqs:
                    continue
                aid = item.get("agent_id") or f"sub_{len(steps)}"
                role = item.get("subagent_type") or sub_reqs[0].get("role", "worker")
                turns: list[TurnSpec] = []
                for j, r in enumerate(sub_reqs):
                    turns.append(
                        TurnSpec(
                            task_id=task_id,
                            agent_id=aid,
                            role=r.get("role") or role,
                            step=int(r.get("step") or (j + 1)),
                            action=str(r.get("action") or "tool"),
                            in_tokens=int(r["in"]),
                            out_tokens=max(1, int(r.get("out") or 1)),
                            tool_exec_sec=max(0.0, float(r.get("tool_exec_ms") or 0.0) / 1000.0),
                            hash_ids=list(r.get("hash_ids") or []),
                            agent_ended=(j == len(sub_reqs) - 1),
                            task_ended=False,
                        )
                    )
                    total_reqs += 1
                sub_spec = SubagentSpec(agent_id=aid, role=role, turns=turns)
                if steps:
                    steps[-1].spawned.append(sub_spec)
            else:
                turn = TurnSpec(
                    task_id=task_id,
                    agent_id="orchestrator",
                    role=str(item.get("role") or "orchestrator"),
                    step=int(item.get("step") or (len(steps) + 1)),
                    action=str(item.get("action") or "tool"),
                    in_tokens=int(item["in"]),
                    out_tokens=max(1, int(item.get("out") or 1)),
                    tool_exec_sec=max(0.0, float(item.get("tool_exec_ms") or 0.0) / 1000.0),
                    hash_ids=list(item.get("hash_ids") or []),
                    agent_ended=False,
                    task_ended=False,
                )
                steps.append(OrchestratorStep(turn=turn))
                total_reqs += 1

        if steps:
            steps[-1].turn.agent_ended = True
            steps[-1].turn.task_ended = True
            tasks.append(
                TaskSpec(trace_idx=idx, task_id=task_id, steps=steps, total_reqs=total_reqs)
            )
    return tasks


class PromptTokenBuilder:
    """Deterministic prefix-preserving token ID builder matching replay_bench.py."""

    def __init__(self, block_size: int = 64, vocab_lo: int = 1000, vocab_hi: int = 120000) -> None:
        self.block_size = block_size
        self.vocab_lo = vocab_lo
        self.vocab_span = vocab_hi - vocab_lo
        self._block_cache: dict[tuple[int, int], list[int]] = {}

    def _tokens_for_block(self, trace_idx: int, hash_id: int) -> list[int]:
        key = (trace_idx, hash_id)
        toks = self._block_cache.get(key)
        if toks is not None:
            return toks
        seed = hashlib.blake2b(f"t{trace_idx}:b{hash_id}".encode(), digest_size=16).digest()
        rng = random.Random(int.from_bytes(seed, "little"))
        toks = [self.vocab_lo + rng.randrange(self.vocab_span) for _ in range(self.block_size)]
        self._block_cache[key] = toks
        return toks

    def build(self, trace_idx: int, turn: TurnSpec) -> list[int]:
        out: list[int] = []
        for hid in turn.hash_ids:
            out.extend(self._tokens_for_block(trace_idx, hid))
        target = max(1, turn.in_tokens)
        if len(out) > target:
            return out[:target]
        rem = target - len(out)
        if rem > 0:
            seed = hashlib.blake2b(
                f"tail:{trace_idx}:{turn.agent_id}:{turn.step}:{target}".encode(),
                digest_size=16,
            ).digest()
            rng = random.Random(int.from_bytes(seed, "little"))
            out.extend(self.vocab_lo + rng.randrange(self.vocab_span) for _ in range(rem))
        return out


class TransitionLearner:
    """Router-side CacheScout §3.2 4-level backoff sliding-window median learner."""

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

    def observe(self, role: str, step: int, action: str, ended: bool, gap: float) -> None:
        rec = (role, step, action, ended, max(self.min_gap, gap) if not ended else 0.0)
        if len(self._buf) >= self.window:
            orole, ostep, oact, oend, ogap = self._buf.popleft()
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


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


class SGLangClient:
    def __init__(self, base_url: str):
        parsed = urlparse(base_url.rstrip("/"))
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or 30000
        self.oob_counts = {"update": 0, "close": 0, "error": 0}
        self.oob_lat_ms: list[float] = []

    def _post_json_sync(self, path: str, payload: dict[str, Any], timeout: float = 10.0) -> int:
        body = json.dumps(payload).encode("utf-8")
        conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        try:
            conn.request("POST", path, body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            resp.read()
            return resp.status
        finally:
            conn.close()

    async def flush_cache(self) -> None:
        await asyncio.to_thread(self._post_json_sync, "/flush_cache", {}, 30.0)

    async def send_oob(self, path: str, payload: dict[str, Any], kind: str) -> None:
        t0 = time.perf_counter()
        try:
            status = await asyncio.to_thread(self._post_json_sync, path, payload, 10.0)
            if 200 <= status < 300:
                self.oob_counts[kind] += 1
                self.oob_lat_ms.append((time.perf_counter() - t0) * 1000.0)
            else:
                self.oob_counts["error"] += 1
        except Exception:
            self.oob_counts["error"] += 1

    async def generate_stream(
        self,
        prompt_ids: list[int],
        turn: TurnSpec,
        session_id: Optional[str],
        out_scale: float,
        max_model_len: int,
        max_out_tokens: int,
        timeout_sec: float = 600.0,
    ) -> dict[str, Any]:
        if len(prompt_ids) >= max_model_len:
            prompt_ids = prompt_ids[: max_model_len - 1]
        max_tokens = max(1, int(round(turn.out_tokens * out_scale)))
        if max_out_tokens > 0:
            max_tokens = min(max_tokens, max_out_tokens)
        max_tokens = min(max_tokens, max(1, max_model_len - len(prompt_ids)))

        payload: dict[str, Any] = {
            "input_ids": prompt_ids,
            "stream": True,
            "sampling_params": {
                "max_new_tokens": max_tokens,
                "temperature": 0.0,
                "ignore_eos": True,
            },
        }
        if session_id is not None:
            payload["session_id"] = session_id

        body = json.dumps(payload).encode("utf-8")
        req_bytes = (
            f"POST /generate HTTP/1.1\r\n"
            f"Host: {self.host}:{self.port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii") + body

        t_start = time.perf_counter()
        ttft: Optional[float] = None
        last_obj: dict[str, Any] = {}

        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(self.host, self.port), timeout=30.0
        )
        try:
            writer.write(req_bytes)
            await writer.drain()

            status_line = await asyncio.wait_for(reader.readline(), timeout=timeout_sec)
            if not status_line.startswith(b"HTTP/1.1 200") and not status_line.startswith(b"HTTP/1.0 200"):
                rest = await reader.read(1024)
                raise RuntimeError(f"HTTP error: {status_line!r} {rest!r}")

            is_chunked = False
            while True:
                hdr = await asyncio.wait_for(reader.readline(), timeout=30.0)
                if hdr in (b"\r\n", b"\n", b""):
                    break
                if b"transfer-encoding:" in hdr.lower() and b"chunked" in hdr.lower():
                    is_chunked = True

            buf = b""
            while True:
                if is_chunked:
                    size_line = await asyncio.wait_for(reader.readline(), timeout=timeout_sec)
                    if not size_line:
                        break
                    size_str = size_line.strip().split(b";", 1)[0]
                    if not size_str:
                        continue
                    chunk_len = int(size_str, 16)
                    if chunk_len == 0:
                        await reader.readline()
                        break
                    data = await asyncio.wait_for(reader.readexactly(chunk_len), timeout=timeout_sec)
                    await reader.readexactly(2)
                else:
                    data = await asyncio.wait_for(reader.read(8192), timeout=timeout_sec)
                    if not data:
                        break
                buf += data
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    line = line.strip()
                    if not line.startswith(b"data:"):
                        continue
                    val = line[5:].strip()
                    if not val or val == b"[DONE]":
                        continue
                    obj = json.loads(val.decode("utf-8"))
                    if ttft is None:
                        meta = obj.get("meta_info") or {}
                        if meta.get("completion_tokens", 0) >= 1 or obj.get("text"):
                            ttft = time.perf_counter() - t_start
                    last_obj = obj
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

        e2e = time.perf_counter() - t_start
        if ttft is None:
            ttft = e2e
        meta = last_obj.get("meta_info") or {}
        prompt_toks = int(meta.get("prompt_tokens") or len(prompt_ids))
        cached_toks = int(meta.get("cached_tokens") or 0)
        comp_toks = int(meta.get("completion_tokens") or max_tokens)
        return {
            "task_id": turn.task_id,
            "agent_id": turn.agent_id,
            "role": turn.role,
            "step": turn.step,
            "action": turn.action,
            "prompt_tokens": prompt_toks,
            "cached_tokens": cached_toks,
            "completion_tokens": comp_toks,
            "ttft": ttft,
            "e2e": e2e,
        }


async def main_async(args: argparse.Namespace) -> None:
    tasks = parse_traces(Path(args.traces), max_tasks=args.max_tasks)
    total_planned_reqs = sum(t.total_reqs for t in tasks)
    print(
        f"[sglang-replay] mode={args.mode} tasks={len(tasks)} reqs={total_planned_reqs} "
        f"rate={args.rate} max_active={args.max_active_tasks} max_tool_sleep={args.max_tool_sleep}s "
        f"max_model_len={args.max_model_len} max_out={args.max_out_tokens}",
        flush=True,
    )

    client = SGLangClient(args.url)
    await client.flush_cache()

    builder = PromptTokenBuilder()
    learner = TransitionLearner()
    learner_lock = asyncio.Lock()
    last_finish: dict[str, tuple[str, int, str, float]] = {}
    bg_tasks: list[asyncio.Task] = []

    results: list[dict[str, Any]] = []
    errors: list[str] = []
    t0 = time.perf_counter()
    progress = {"done_tasks": 0, "total_tasks": len(tasks)}

    async def _run_turn(trace_idx: int, turn: TurnSpec) -> bool:
        sid = f"{turn.task_id}:{turn.agent_id}"
        prompt_ids = builder.build(trace_idx, turn)

        arr_now = time.perf_counter()
        if args.mode == "oob_sum":
            async with learner_lock:
                prev = last_finish.get(sid)
                if prev is not None:
                    learner.observe(prev[0], prev[1], prev[2], ended=False, gap=max(0.05, arr_now - prev[3]))

        try:
            rec = await client.generate_stream(
                prompt_ids=prompt_ids,
                turn=turn,
                session_id=(sid if args.mode == "oob_sum" else None),
                out_scale=args.out_scale,
                max_model_len=args.max_model_len,
                max_out_tokens=args.max_out_tokens,
            )
            results.append(rec)
        except Exception as exc:
            errors.append(f"{sid}#{turn.step}: {exc}")
            return False

        fin_now = time.perf_counter()
        if args.mode == "oob_sum":
            async with learner_lock:
                last_finish[sid] = (turn.role, turn.step, turn.action, fin_now)
                pred_rate, _, pred_gap = learner.predict(turn.role, turn.step, turn.action)
                if turn.agent_ended:
                    learner.observe(turn.role, turn.step, turn.action, ended=True, gap=0.0)

            if turn.task_ended:
                bg_tasks.append(
                    asyncio.create_task(client.send_oob("/close_session", {"session_id": turn.task_id}, "close"))
                )
            elif turn.agent_ended:
                bg_tasks.append(
                    asyncio.create_task(client.send_oob("/close_session", {"session_id": sid}, "close"))
                )
            else:
                ttl_send = min(max(5.0 * pred_gap, 10.0), args.ttl_s) if args.adaptive_ttl else args.ttl_s
                bg_tasks.append(
                    asyncio.create_task(
                        client.send_oob(
                            "/update_session_priority",
                            {"session_id": sid, "priority": pred_rate, "ttl_s": ttl_send},
                            "update",
                        )
                    )
                )
        return True

    async def _run_subagent(trace_idx: int, sub: SubagentSpec) -> None:
        for idx, turn in enumerate(sub.turns):
            ok = await _run_turn(trace_idx, turn)
            if not ok:
                return
            if idx < len(sub.turns) - 1 and turn.tool_exec_sec > 0:
                wait = min(turn.tool_exec_sec * args.tool_scale, args.max_tool_sleep)
                if wait > 0:
                    await asyncio.sleep(wait)

    async def _run_task(task: TaskSpec, sem: Optional[asyncio.Semaphore]) -> None:
        async def _exec() -> None:
            for idx, step in enumerate(task.steps):
                ok = await _run_turn(task.trace_idx, step.turn)
                if not ok:
                    return
                if step.spawned:
                    await asyncio.gather(*(_run_subagent(task.trace_idx, sub) for sub in step.spawned))
                elif idx < len(task.steps) - 1 and step.turn.tool_exec_sec > 0:
                    wait = min(step.turn.tool_exec_sec * args.tool_scale, args.max_tool_sleep)
                    if wait > 0:
                        await asyncio.sleep(wait)
            progress["done_tasks"] += 1
            if progress["done_tasks"] % max(1, args.log_every_tasks) == 0 or progress["done_tasks"] == progress["total_tasks"]:
                tot_p = sum(r["prompt_tokens"] for r in results)
                tot_c = sum(r["cached_tokens"] for r in results)
                hr = 100.0 * tot_c / max(1, tot_p)
                print(
                    f"[sglang-replay] done={progress['done_tasks']}/{progress['total_tasks']} "
                    f"reqs={len(results)}/{total_planned_reqs} err={len(errors)} "
                    f"gpu_hit={hr:.2f}% elapsed={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

        if sem is not None:
            async with sem:
                await _exec()
        else:
            await _exec()

    async def _heartbeat() -> None:
        while True:
            await asyncio.sleep(60.0)
            tot_p = sum(r["prompt_tokens"] for r in results)
            tot_c = sum(r["cached_tokens"] for r in results)
            hr = 100.0 * tot_c / max(1, tot_p)
            print(
                f"[heartbeat] elapsed={time.perf_counter()-t0:.0f}s "
                f"done={progress['done_tasks']}/{len(tasks)} reqs={len(results)}/{total_planned_reqs} "
                f"err={len(errors)} gpu_hit={hr:.2f}% oob={client.oob_counts}",
                flush=True,
            )

    hb = asyncio.create_task(_heartbeat())
    coros: list[asyncio.Task] = []
    try:
        rng = random.Random(args.seed)
        sem = asyncio.Semaphore(args.max_active_tasks) if args.max_active_tasks > 0 else None
        for i, task in enumerate(tasks):
            if i > 0 and args.rate > 0:
                await asyncio.sleep(rng.expovariate(args.rate))
            coros.append(asyncio.create_task(_run_task(task, sem)))
        await asyncio.gather(*coros)
        if bg_tasks:
            await asyncio.gather(*bg_tasks, return_exceptions=True)
    finally:
        hb.cancel()

    wall_sec = time.perf_counter() - t0
    tot_p = sum(r["prompt_tokens"] for r in results)
    tot_c = sum(r["cached_tokens"] for r in results)
    tot_g = sum(r["completion_tokens"] for r in results)
    ttfts = sorted(r["ttft"] for r in results)
    e2es = sorted(r["e2e"] for r in results)

    summary = {
        "label": args.label or args.mode,
        "mode": args.mode,
        "tasks": len(tasks),
        "requests_ok": len(results),
        "requests_err": len(errors),
        "wall_sec": round(wall_sec, 2),
        "req_per_sec": round(len(results) / max(0.001, wall_sec), 3),
        "prompt_tokens": tot_p,
        "gen_tokens": tot_g,
        "gpu_hit_tokens": tot_c,
        "gpu_hit_rate": round(tot_c / max(1, tot_p), 4),
        "recomp_rate": round(1.0 - (tot_c / max(1, tot_p)), 4),
        "uncached_tokens_per_req": round((tot_p - tot_c) / max(1, len(results)), 1),
        "ttft_mean_s": round(sum(ttfts) / max(1, len(ttfts)), 4),
        "ttft_p50_s": round(percentile(ttfts, 50), 4),
        "ttft_p95_s": round(percentile(ttfts, 95), 4),
        "ttft_p99_s": round(percentile(ttfts, 99), 4),
        "e2e_mean_s": round(sum(e2es) / max(1, len(e2es)), 4),
        "e2e_p50_s": round(percentile(e2es, 50), 4),
        "e2e_p95_s": round(percentile(e2es, 95), 4),
        "oob_counts": client.oob_counts,
        "oob_p50_ms": round(statistics.median(client.oob_lat_ms), 2) if client.oob_lat_ms else 0.0,
    }
    print(json.dumps({"summary": summary}, indent=2), flush=True)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump({"summary": summary, "errors": errors[:20]}, f, indent=2)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:30000")
    p.add_argument("--traces", required=True)
    p.add_argument("--mode", choices=["lru", "state_cost", "oob_sum"], default="oob_sum")
    p.add_argument("--max-tasks", type=int, default=0)
    p.add_argument("--rate", type=float, default=0.015)
    p.add_argument("--max-active-tasks", type=int, default=14)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--tool-scale", type=float, default=1.0)
    p.add_argument("--max-tool-sleep", type=float, default=90.0)
    p.add_argument("--out-scale", type=float, default=1.0)
    p.add_argument("--max-out-tokens", type=int, default=512)
    p.add_argument("--max-model-len", type=int, default=262144)
    p.add_argument("--ttl-s", type=float, default=600.0)
    p.add_argument("--adaptive-ttl", action="store_true")
    p.add_argument("--log-every-tasks", type=int, default=5)
    p.add_argument("--label", type=str, default="")
    p.add_argument("--out-json", type=str, default="")
    args = p.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
