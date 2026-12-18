"""Unit tests for SGLang generic session_priority GPU eviction policy."""

from __future__ import annotations

import heapq
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import pytest


def _load_module_direct(mod_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


_REPO_ROOT = Path(__file__).resolve().parents[4]
_MEM_CACHE = _REPO_ROOT / "python" / "sglang" / "srt" / "mem_cache"

# Load evict_policy and session_priority directly without polluting sys.modules.
_evict_mod = _load_module_direct(
    "_test_evict_policy", _MEM_CACHE / "evict_policy.py"
)
_saved = {
    k: sys.modules.get(k)
    for k in (
        "sglang",
        "sglang.srt",
        "sglang.srt.mem_cache",
        "sglang.srt.mem_cache.evict_policy",
    )
}
try:
    for pkg_name in ("sglang", "sglang.srt", "sglang.srt.mem_cache"):
        if pkg_name not in sys.modules:
            sys.modules[pkg_name] = SimpleNamespace(__path__=[])  # type: ignore[assignment]
    sys.modules["sglang.srt.mem_cache.evict_policy"] = _evict_mod
    _sp_mod = _load_module_direct(
        "_test_session_priority", _MEM_CACHE / "session_priority.py"
    )
finally:
    for k, prev in _saved.items():
        if prev is None:
            sys.modules.pop(k, None)
        else:
            sys.modules[k] = prev

LRUStrategy = _evict_mod.LRUStrategy
SessionPriorityStrategy = _sp_mod.SessionPriorityStrategy
SessionPriorityTracker = _sp_mod.SessionPriorityTracker


class _FakeClock:
    def __init__(self, t: float = 100.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> float:
        self.t += dt
        return self.t


class _FakeNode:
    _next_id = 1

    def __init__(self, key: tuple[int, ...], parent: _FakeNode | None = None, ts: float = 0.0):
        self.id = _FakeNode._next_id
        _FakeNode._next_id += 1
        self.key = key
        self.parent = parent
        self.children: dict[int, _FakeNode] = {}
        self.last_access_time = ts
        self.evicted = False

    def __lt__(self, other: _FakeNode) -> bool:
        return self.id < other.id


class _MiniRadixTree:
    """Minimal exact RadixTree exercising split, insert, evict, and OOB priority hooks."""

    def __init__(self, strategy: SessionPriorityStrategy):
        self.strategy = strategy
        self.root = _FakeNode((), parent=None, ts=0.0)
        self.leaves: set[_FakeNode] = set()

    def _split(self, child: _FakeNode, split_len: int) -> _FakeNode:
        parent = child.parent
        assert parent is not None
        new_node = _FakeNode(child.key[:split_len], parent=parent, ts=child.last_access_time)
        child.key = child.key[split_len:]
        child.parent = new_node
        new_node.children[child.key[0]] = child
        parent.children[new_node.key[0]] = new_node
        self.strategy.on_node_split(new_node, child)
        return new_node

    def insert(self, tokens: tuple[int, ...], ts: float, session_id: str | None = None) -> _FakeNode:
        node = self.root
        rem = tokens
        while rem and rem[0] in node.children:
            child = node.children[rem[0]]
            k = 0
            lim = min(len(child.key), len(rem))
            while k < lim and child.key[k] == rem[k]:
                k += 1
            if k < len(child.key):
                child = self._split(child, k)
            child.last_access_time = ts
            node = child
            rem = rem[k:]
        if rem:
            if node in self.leaves:
                self.leaves.remove(node)
            leaf = _FakeNode(rem, parent=node, ts=ts)
            node.children[rem[0]] = leaf
            self.leaves.add(leaf)
            node = leaf
        if session_id is not None:
            self.strategy.on_request_finished(SimpleNamespace(session_id=session_id), node)
        return node

    def evict_one_leaf(self) -> _FakeNode:
        self.strategy.expire_stale_sessions()
        heap = [(self.strategy.get_priority(n), n) for n in self.leaves]
        heapq.heapify(heap)
        _, victim = heapq.heappop(heap)
        self.leaves.remove(victim)
        parent = victim.parent
        assert parent is not None
        parent.children.pop(victim.key[0], None)
        victim.evicted = True
        self.strategy.on_node_evicted(victim)
        if parent is not self.root and not parent.children:
            self.leaves.add(parent)
        return victim


def test_config_validation():
    with pytest.raises(ValueError, match="default_priority"):
        SessionPriorityStrategy(default_priority=-1.0)
    with pytest.raises(ValueError, match="default_ttl_s"):
        SessionPriorityStrategy(default_ttl_s=0.0)
    with pytest.raises(ValueError, match="aggregation"):
        SessionPriorityStrategy(aggregation="median")
    s = SessionPriorityStrategy(default_priority=1.0, default_ttl_s=120.0, aggregation="max")
    with pytest.raises(ValueError, match="priority"):
        s.update_session_priority("s1", float("nan"))
    with pytest.raises(ValueError, match="ttl_s"):
        s.update_session_priority("s1", 10.0, ttl_s=-5.0)


def test_oob_priority_reorders_gpu_eviction_immediately():
    clk = _FakeClock(100.0)
    strat = SessionPriorityStrategy(clock=clk)
    tree = _MiniRadixTree(strat)

    # Insert three independent branches (LRU order: fast -> medium -> slow)
    leaf_fast = tree.insert((1, 2, 3), ts=1.0, session_id="t1:fast")
    leaf_med = tree.insert((4, 5, 6), ts=2.0, session_id="t1:med")
    leaf_slow = tree.insert((7, 8, 9), ts=3.0, session_id="t1:slow")

    # Out-of-band priority assignment (opposite of LRU order!)
    assert strat.update_session_priority("t1:fast", 90.0, ttl_s=60.0)
    assert strat.update_session_priority("t1:med", 40.0, ttl_s=60.0)
    assert strat.update_session_priority("t1:slow", 10.0, ttl_s=60.0)

    # Now dynamically demote t1:fast to 0.0 out-of-band (e.g., tool stalled or finished)
    assert strat.update_session_priority("t1:fast", 0.0, ttl_s=60.0)

    # Eviction order must be: fast (0) -> slow (10) -> med (40)
    assert tree.evict_one_leaf() is leaf_fast
    assert tree.evict_one_leaf() is leaf_slow
    assert tree.evict_one_leaf() is leaf_med


@pytest.mark.parametrize("aggregation", ["sum", "max"])
def test_shared_prefix_isolation_and_zero_float_drift(aggregation: str):
    clk = _FakeClock(100.0)
    strat = SessionPriorityStrategy(aggregation=aggregation, clock=clk)
    tree = _MiniRadixTree(strat)

    # Both agents share prefix (1, 2)
    leaf_a = tree.insert((1, 2, 10, 11), ts=1.0, session_id="task1:agent_a")
    leaf_b = tree.insert((1, 2, 20, 21), ts=2.0, session_id="task1:agent_b")
    shared = leaf_a.parent
    assert shared is leaf_b.parent and shared is not tree.root

    # Repeat tricky binary-inexact floats to verify zero drift
    for _ in range(50):
        strat.update_session_priority("task1:agent_a", 0.1)
        strat.update_session_priority("task1:agent_b", 0.2)
        strat.update_session_priority("task1:agent_a", 0.3)
        strat.update_session_priority("task1:agent_a", 0.7)

    expected_shared = 0.7 + 0.2 if aggregation == "sum" else 0.7
    assert pytest.approx(strat.get_priority(shared)[0], abs=1e-9) == expected_shared

    # Release agent_a -> shared prefix MUST still retain agent_b's exact 0.2!
    assert strat.on_session_released("task1:agent_a") == 1
    assert pytest.approx(strat.get_priority(leaf_a)[0], abs=1e-9) == 0.0
    assert pytest.approx(strat.get_priority(shared)[0], abs=1e-9) == 0.2
    assert pytest.approx(strat.get_priority(leaf_b)[0], abs=1e-9) == 0.2

    # Release agent_b -> shared prefix snaps to exact 0.0 (zero float drift)
    assert strat.on_session_released("task1:agent_b") == 1
    assert strat.get_priority(shared)[0] == 0.0
    if aggregation == "sum":
        assert getattr(shared, "_sp_ref_count", 0) == 0


def test_sum_vs_max_shared_prefix_eviction_order():
    # Two slow agents (0.4 each) share prefix P -> sum=0.8, max=0.4.
    # One medium agent (0.6) has private branch Q -> sum=0.6, max=0.6.
    def _run(agg: str):
        tree = _MiniRadixTree(SessionPriorityStrategy(aggregation=agg))
        la1 = tree.insert((1, 2, 10), ts=1.0, session_id="s:a1")
        la2 = tree.insert((1, 2, 20), ts=2.0, session_id="s:a2")
        lq = tree.insert((9, 9, 9), ts=3.0, session_id="s:q")
        tree.strategy.update_session_priority("s:a1", 0.4)
        tree.strategy.update_session_priority("s:a2", 0.4)
        tree.strategy.update_session_priority("s:q", 0.6)
        # First evict private leaves of a1 and a2 (both 0.4 < 0.6)
        v1 = tree.evict_one_leaf()
        v2 = tree.evict_one_leaf()
        assert {v1, v2} == {la1, la2}
        # Now shared prefix (1, 2) is a leaf alongside lq!
        shared = lq.parent.children[1]
        v3 = tree.evict_one_leaf()
        return "shared" if v3 is shared else "q"

    # Under sum: shared=0.8 > q=0.6 -> evicts q first!
    assert _run("sum") == "q"
    # Under max: shared=0.4 < q=0.6 -> evicts shared first!
    assert _run("max") == "shared"


def test_pending_oob_priority_applied_when_checkpoint_arrives():
    clk = _FakeClock(50.0)
    strat = SessionPriorityStrategy(clock=clk)
    tree = _MiniRadixTree(strat)

    # OOB arrives slightly before checkpoint completes
    assert strat.update_session_priority("t:early", 75.0, ttl_s=120.0) is False
    leaf = tree.insert((10, 20, 30), ts=1.0, session_id="t:early")
    assert strat.get_priority(leaf)[0] == 75.0


def test_hierarchical_close_session_and_ttl_expiry():
    clk = _FakeClock(100.0)
    strat = SessionPriorityStrategy(clock=clk)
    tree = _MiniRadixTree(strat)

    l_main = tree.insert((1, 2, 3), ts=1.0, session_id="taskA:main")
    l_sub1 = tree.insert((1, 2, 4), ts=2.0, session_id="taskA:sub1")
    l_sub2 = tree.insert((1, 2, 5), ts=3.0, session_id="taskA:sub2")
    l_other = tree.insert((8, 9), ts=4.0, session_id="taskB:main")

    strat.update_session_priority("taskA:main", 50.0, ttl_s=30.0)
    strat.update_session_priority("taskA:sub1", 20.0, ttl_s=30.0)
    strat.update_session_priority("taskA:sub2", 15.0, ttl_s=30.0)
    strat.update_session_priority("taskB:main", 10.0, ttl_s=5.0)

    # Closing single subagent leaves main and sub2 untouched
    assert strat.on_session_released("taskA:sub1") == 1
    assert strat.get_priority(l_sub1)[0] == 0.0
    assert strat.get_priority(l_main)[0] == 50.0
    assert strat.get_priority(l_sub2)[0] == 15.0

    # Closing whole taskA releases main + sub2, leaves taskB untouched
    assert strat.on_session_released("taskA") == 2
    assert strat.get_priority(l_main)[0] == 0.0
    assert strat.get_priority(l_sub2)[0] == 0.0
    assert strat.get_priority(l_other)[0] == 10.0

    # Advance past taskB's 5s TTL -> lazily expired before eviction
    clk.advance(6.0)
    assert strat.expire_stale_sessions() == 1
    assert strat.get_priority(l_other)[0] == 0.0


def test_untagged_requests_fall_back_to_exact_lru():
    strat = SessionPriorityStrategy()
    tree = _MiniRadixTree(strat)

    n1 = tree.insert((1, 2), ts=10.0, session_id=None)
    n2 = tree.insert((3, 4), ts=5.0, session_id=None)
    n3 = tree.insert((5, 6), ts=20.0, session_id=None)

    assert tree.evict_one_leaf() is n2
    assert tree.evict_one_leaf() is n1
    assert tree.evict_one_leaf() is n3


def test_hybrid_mamba_checkpoint_aware_eviction_and_orphan_zeroing():
    """Verify CacheScout §3.3 hybrid behavior on Full + Mamba tree:
    1. Only each active session's deepest resident Mamba checkpoint gets state score.
    2. Older shallow checkpoints drop to state score 0.0 (evicted first).
    3. If a deepest Mamba checkpoint is evicted, the session recedes to the nearest
       shallower resident checkpoint and orphaned Full-KV suffix drops to 0.0.
    4. Node split inherits Full-KV score onto new_parent, keeping state score on child.
    """
    MAMBA = 2  # Mirrors ComponentType.MAMBA (IntEnum indexing list component_data)
    clk = _FakeClock(100.0)
    strat = SessionPriorityStrategy(aggregation="sum", clock=clk)
    strat.configure_state_component(MAMBA)

    def _make_hybrid_node(key, parent, ts, has_mamba=False):
        n = _FakeNode(key, parent=parent, ts=ts)
        # UnifiedTreeNode.component_data is a list indexed by ComponentType int id.
        n.component_data = [
            SimpleNamespace(value=1),
            SimpleNamespace(value=None),
            SimpleNamespace(value=(1 if has_mamba else None)),
        ]
        return n

    root = _make_hybrid_node((), None, 0.0, has_mamba=False)
    # Path: root -> c1 (mamba ckpt turn 1) -> c2 (mamba ckpt turn 2) -> tail (Full KV only)
    c1 = _make_hybrid_node((1, 2), root, 1.0, has_mamba=True)
    c2 = _make_hybrid_node((3, 4), c1, 2.0, has_mamba=True)
    tail = _make_hybrid_node((5, 6), c2, 3.0, has_mamba=False)

    # Turn 1 finishes at c1
    strat.on_request_finished(SimpleNamespace(session_id="t1:main"), c1)
    strat.update_session_priority("t1:main", 10.0, ttl_s=60.0)
    assert strat.get_state_priority(c1)[0] == 10.0
    assert strat.get_priority(c1)[0] == 10.0

    # Turn 2 finishes at tail (deepest Mamba ckpt is c2; tail has no Mamba state yet)
    strat.on_request_finished(SimpleNamespace(session_id="t1:main"), tail)
    # Old shallow checkpoint c1 MUST drop to state score 0.0 (evictable first!)
    assert strat.get_state_priority(c1)[0] == 0.0
    # Deepest checkpoint c2 gets state score 10.0
    assert strat.get_state_priority(c2)[0] == 10.0
    # Full KV path c2 -> c1 protected with 10.0, while orphaned suffix `tail` is 0.0!
    assert strat.get_priority(c1)[0] == 10.0
    assert strat.get_priority(c2)[0] == 10.0
    assert strat.get_priority(tail)[0] == 0.0

    # Split c2 -> new_parent + c2: Full score inherited, Mamba state score stays on c2!
    c2_prefix = _make_hybrid_node((3,), c1, 2.0, has_mamba=False)
    c2.parent = c2_prefix
    strat.on_node_split(c2_prefix, c2)
    assert strat.get_priority(c2_prefix)[0] == 10.0
    assert strat.get_state_priority(c2_prefix)[0] == 0.0
    assert strat.get_state_priority(c2)[0] == 10.0

    # Now evict c2's Mamba state under pressure -> session recedes to c1,
    # and orphaned Full KV nodes (c2 and c2_prefix) MUST drop to 0.0!
    c2.component_data[MAMBA].value = None
    strat.on_state_evicted(c2)
    assert strat.get_state_priority(c2)[0] == 0.0
    assert strat.get_state_priority(c1)[0] == 10.0
    assert strat.get_priority(c2)[0] == 0.0
    assert strat.get_priority(c2_prefix)[0] == 0.0
    assert strat.get_priority(c1)[0] == 10.0

    # Release session -> everything snaps to exact 0.0
    assert strat.on_session_released("t1:main") == 1
    assert strat.get_state_priority(c1)[0] == 0.0
    assert strat.get_priority(c1)[0] == 0.0

