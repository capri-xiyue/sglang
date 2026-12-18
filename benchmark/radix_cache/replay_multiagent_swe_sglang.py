#!/usr/bin/env python3
"""Live 2xH100 SGLang benchmark for high-concurrency automated multi-subagent SWE orchestration.

Tests all four CacheScout mechanisms end-to-end on real SGLang GPU inference:
  1. Shared long repo prefix across parent orchestrator + 3-5 concurrent subagents
     (cross-session weight aggregation V(v) = sum w_s).
  2. Crisp fast-vs-slow tool return rate separation (read/edit 1.5-2.5s vs bash 4s
     vs pytest 16s vs orchestrator awaiting parallel subagent waves 20-45s).
  3. Immediate OOB `POST /close_session` zeroing of finished short-lived subagents
     (which LRU mistakenly keeps hottest while evicting waiting orchestrators / slow testers).
  4. Hybrid Full-Attention + Mamba/GDN checkpoint protection under simultaneous KV & state pressure.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any, Optional

# Reuse verified SGLangClient & TransitionLearner from replay_expb_sglang.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_expb_sglang import SGLangClient, TransitionLearner, TurnSpec


@dataclass
class MASubagent:
    agent_id: str
    role: str
    turns: list[tuple[TurnSpec, list[int]]]  # (spec, page_ids)


@dataclass
class MAWave:
    orch_turn: TurnSpec
    orch_pages: list[int]
    subagents: list[MASubagent] = field(default_factory=list)


@dataclass
class MATask:
    task_id: str
    waves: list[MAWave]
    total_reqs: int


class PageTokenMaterializer:
    """Maps unique integer page IDs to deterministic 64-token non-special token chunks."""

    def __init__(self, page_size: int = 64, vocab_lo: int = 1000, vocab_hi: int = 120000) -> None:
        self.page_size = page_size
        self.vocab_lo = vocab_lo
        self.vocab_span = vocab_hi - vocab_lo
        self._cache: dict[int, list[int]] = {}

    def page_tokens(self, page_id: int) -> list[int]:
        toks = self._cache.get(page_id)
        if toks is not None:
            return toks
        h = hashlib.blake2b(f"ma_swe_p_{page_id}".encode("ascii"), digest_size=32).digest()
        seed = int.from_bytes(h[:8], "little")
        toks = []
        x = seed
        for _ in range(self.page_size):
            x = (x * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
            toks.append(self.vocab_lo + ((x >> 16) % self.vocab_span))
        self._cache[page_id] = toks
        return toks

    def materialize(self, page_ids: list[int]) -> list[int]:
        out: list[int] = []
        for pid in page_ids:
            out.extend(self.page_tokens(pid))
        return out


def build_multiagent_swe_tasks(
    num_tasks: int = 48,
    page_size: int = 64,
    seed: int = 42,
    gap_scale: float = 1.0,
) -> list[MATask]:
    rng = random.Random(seed)
    next_pid = [1]

    def alloc_pages(n_tokens: int) -> list[int]:
        n_pages = max(1, (n_tokens + page_size - 1) // page_size)
        s = next_pid[0]
        next_pid[0] += n_pages
        return list(range(s, s + n_pages))

    # Layer 1: global shared system + tool definitions (2,048 tokens)
    layer1_pages = alloc_pages(2048)

    # (role, action, gap_mean_s, gap_std_s, turn_range)
    worker_profiles = [
        ("locator", "tool:read_file", 1.5, 0.30, (4, 6)),
        ("editor", "tool:edit_file", 2.5, 0.40, (3, 5)),
        ("reproducer", "tool:run_bash", 4.0, 0.70, (3, 5)),
        ("tester", "tool:run_pytest", 16.0, 3.00, (3, 4)),
    ]

    tasks: list[MATask] = []
    for t_idx in range(num_tasks):
        task_id = f"swe_ma_{t_idx:03d}"
        # Layer 2: per-task shared repo prefix (16K - 32K tokens)
        repo_tokens = rng.randint(16384, 32768)
        orch_pages = list(layer1_pages) + alloc_pages(repo_tokens)

        num_waves = rng.randint(3, 4)
        waves: list[MAWave] = []
        total_reqs = 0

        for w in range(1, num_waves + 1):
            orch_pages = orch_pages + alloc_pages(rng.randint(1024, 2048))
            is_last = w == num_waves
            n_workers = 0 if is_last else rng.randint(3, 5)
            # Ensure each wave usually mixes fast workers + at least one slow tester/reproducer
            chosen = []
            if n_workers > 0:
                chosen.append(worker_profiles[3])  # tester (slow)
                chosen.append(worker_profiles[0])  # locator (fast)
                for _ in range(n_workers - 2):
                    chosen.append(rng.choice(worker_profiles[:3]))
                rng.shuffle(chosen)

            spawn_action = (
                "finish"
                if is_last
                else "spawn:" + "+".join(sorted({p[0] for p in chosen}))
            )
            orch_turn = TurnSpec(
                task_id=task_id,
                agent_id="orchestrator",
                role="orchestrator",
                step=w,
                action=spawn_action,
                in_tokens=len(orch_pages) * page_size,
                out_tokens=64,
                tool_exec_sec=0.0,
                hash_ids=[],
                agent_ended=is_last,
                task_ended=is_last,
            )
            total_reqs += 1

            subagents: list[MASubagent] = []
            for s_idx, (w_role, w_action, g_mean, g_std, t_rng) in enumerate(chosen):
                aid = f"{w_role}_w{w}_{s_idx}"
                # Fork full shared orchestrator prefix (Layer1 + Layer2 + prior wave context) + role prompt
                w_pages = list(orch_pages) + alloc_pages(rng.randint(4096, 8192))
                n_turns = rng.randint(t_rng[0], t_rng[1])
                s_turns: list[tuple[TurnSpec, list[int]]] = []
                for step in range(1, n_turns + 1):
                    w_pages = w_pages + alloc_pages(rng.randint(1024, 2560))
                    ended = step == n_turns
                    gap = 0.0 if ended else max(0.3, rng.gauss(g_mean, g_std)) * gap_scale
                    s_turns.append(
                        (
                            TurnSpec(
                                task_id=task_id,
                                agent_id=aid,
                                role=w_role,
                                step=step,
                                action="return" if ended else w_action,
                                in_tokens=len(w_pages) * page_size,
                                out_tokens=64,
                                tool_exec_sec=gap,
                                hash_ids=[],
                                agent_ended=ended,
                                task_ended=False,
                            ),
                            list(w_pages),
                        )
                    )
                    total_reqs += 1
                subagents.append(MASubagent(agent_id=aid, role=w_role, turns=s_turns))

            waves.append(MAWave(orch_turn=orch_turn, orch_pages=list(orch_pages), subagents=subagents))

        tasks.append(MATask(task_id=task_id, waves=waves, total_reqs=total_reqs))
    return tasks


async def main_async(args: argparse.Namespace) -> None:
    tasks = build_multiagent_swe_tasks(
        num_tasks=args.num_tasks,
        page_size=64,
        seed=args.seed,
        gap_scale=args.gap_scale,
    )
    total_reqs = sum(t.total_reqs for t in tasks)
    total_in_tokens = sum(
        w.orch_turn.in_tokens + sum(tr.in_tokens for s in w.subagents for tr, _ in s.turns)
        for t in tasks
        for w in t.waves
    )
    print(
        f"[ma-swe-replay] mode={args.mode} tasks={len(tasks)} reqs={total_reqs} "
        f"planned_tokens={total_in_tokens/1e6:.1f}M max_active={args.max_active_tasks} "
        f"rate={args.rate} gap_scale={args.gap_scale} max_out={args.max_out_tokens}",
        flush=True,
    )

    client = SGLangClient(args.url)
    await client.flush_cache()

    mat = PageTokenMaterializer(page_size=64)
    learner = TransitionLearner()
    learner_lock = asyncio.Lock()
    last_finish: dict[str, tuple[str, int, str, float]] = {}
    bg_tasks: list[asyncio.Task] = []

    results: list[dict[str, Any]] = []
    errors: list[str] = []
    t0 = time.perf_counter()
    progress = {"done_tasks": 0}

    async def _run_turn(turn: TurnSpec, page_ids: list[int]) -> bool:
        sid = f"{turn.task_id}:{turn.agent_id}"
        prompt_ids = mat.materialize(page_ids)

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
                out_scale=1.0,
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
                ttl_send = min(max(5.0 * pred_gap, 15.0), args.ttl_s) if args.adaptive_ttl else args.ttl_s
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

    async def _run_subagent(sub: MASubagent, jitter_s: float) -> None:
        if jitter_s > 0:
            await asyncio.sleep(jitter_s)
        for turn, pages in sub.turns:
            ok = await _run_turn(turn, pages)
            if not ok:
                return
            if turn.tool_exec_sec > 0:
                await asyncio.sleep(turn.tool_exec_sec)

    async def _run_task(task: MATask, sem: asyncio.Semaphore) -> None:
        async with sem:
            for wave in task.waves:
                ok = await _run_turn(wave.orch_turn, wave.orch_pages)
                if not ok:
                    return
                if wave.subagents:
                    await asyncio.gather(
                        *(_run_subagent(sub, 0.05 * idx) for idx, sub in enumerate(wave.subagents))
                    )
            progress["done_tasks"] += 1
            if progress["done_tasks"] % 6 == 0 or progress["done_tasks"] == len(tasks):
                tot_p = sum(r["prompt_tokens"] for r in results)
                tot_c = sum(r["cached_tokens"] for r in results)
                hr = 100.0 * tot_c / max(1, tot_p)
                print(
                    f"[ma-swe-replay] done={progress['done_tasks']}/{len(tasks)} "
                    f"reqs={len(results)}/{total_reqs} err={len(errors)} "
                    f"gpu_hit={hr:.2f}% elapsed={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

    async def _heartbeat() -> None:
        while True:
            await asyncio.sleep(30.0)
            tot_p = sum(r["prompt_tokens"] for r in results)
            tot_c = sum(r["cached_tokens"] for r in results)
            hr = 100.0 * tot_c / max(1, tot_p)
            print(
                f"[heartbeat] elapsed={time.perf_counter()-t0:.0f}s "
                f"done={progress['done_tasks']}/{len(tasks)} reqs={len(results)}/{total_reqs} "
                f"err={len(errors)} gpu_hit={hr:.2f}% oob={client.oob_counts}",
                flush=True,
            )

    hb = asyncio.create_task(_heartbeat())
    coros: list[asyncio.Task] = []
    try:
        rng = random.Random(args.seed + 7)
        sem = asyncio.Semaphore(args.max_active_tasks)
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

    def pct(arr: list[float], p: float) -> float:
        if not arr:
            return 0.0
        idx = min(len(arr) - 1, max(0, int(math.ceil(p * len(arr))) - 1))
        return arr[idx]

    # Breakdown by role (orchestrator vs workers)
    by_role: dict[str, dict[str, float]] = {}
    for r in results:
        rl = r["role"]
        b = by_role.setdefault(rl, {"reqs": 0, "prompt": 0, "cached": 0})
        b["reqs"] += 1
        b["prompt"] += r["prompt_tokens"]
        b["cached"] += r["cached_tokens"]
    role_summary = {
        rl: {
            "reqs": int(b["reqs"]),
            "hit_rate": round(b["cached"] / max(1, b["prompt"]), 4),
        }
        for rl, b in sorted(by_role.items())
    }

    summary = {
        "label": args.label or args.mode,
        "mode": args.mode,
        "tasks": len(tasks),
        "requests_ok": len(results),
        "requests_err": len(errors),
        "wall_sec": round(wall_sec, 2),
        "req_per_sec": round(len(results) / max(1e-6, wall_sec), 3),
        "prompt_tok_per_sec": round(tot_p / max(1e-6, wall_sec), 1),
        "prompt_tokens": tot_p,
        "gen_tokens": tot_g,
        "gpu_hit_tokens": tot_c,
        "gpu_hit_rate": round(tot_c / max(1, tot_p), 4),
        "recomp_rate": round(1.0 - (tot_c / max(1, tot_p)), 4),
        "uncached_tokens_per_req": round((tot_p - tot_c) / max(1, len(results)), 1),
        "ttft_mean_s": round(statistics.mean(ttfts), 4) if ttfts else 0.0,
        "ttft_p50_s": round(pct(ttfts, 0.50), 4),
        "ttft_p95_s": round(pct(ttfts, 0.95), 4),
        "ttft_p99_s": round(pct(ttfts, 0.99), 4),
        "e2e_mean_s": round(statistics.mean(e2es), 4) if e2es else 0.0,
        "e2e_p50_s": round(pct(e2es, 0.50), 4),
        "e2e_p95_s": round(pct(e2es, 0.95), 4),
        "oob_counts": dict(client.oob_counts),
        "oob_p50_ms": round(pct(sorted(client.oob_lat_ms), 0.50), 2),
        "by_role": role_summary,
    }
    print(json.dumps({"summary": summary}, indent=2), flush=True)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps({"summary": summary, "errors": errors[:50]}, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:30000")
    p.add_argument("--mode", choices=["lru", "state_cost", "oob_sum"], required=True)
    p.add_argument("--num-tasks", type=int, default=48)
    p.add_argument("--max-active-tasks", type=int, default=24)
    p.add_argument("--rate", type=float, default=0.35)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gap-scale", type=float, default=0.5)
    p.add_argument("--max-out-tokens", type=int, default=64)
    p.add_argument("--max-model-len", type=int, default=262144)
    p.add_argument("--ttl-s", type=float, default=600.0)
    p.add_argument("--adaptive-ttl", action="store_true")
    p.add_argument("--label", default="")
    p.add_argument("--out-json", default="")
    args = p.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
