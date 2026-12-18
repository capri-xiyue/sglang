"""Generic session-scoped weighted priority eviction for SGLang RadixCache.

This module implements an application-agnostic GPU KV-cache eviction policy
(`--radix-eviction-policy session_priority`) controlled out-of-band by an
external orchestrator or router (e.g. llm-d / cachescout) via:

  - ``POST /update_session_priority`` (set/update ``session_id`` priority & TTL)
  - ``POST /close_session``           (release ``session_id`` or ``task_id:`` group)

The engine has no knowledge of application roles, actions, or predictors. It
tracks each ``session_id`` -> latest cached RadixTree anchor and aggregates
weights along ``anchor -> root``:

  - ``aggregation="sum"`` (default, CacheScout-style):
        V(v) = sum_{s covering v} w_s
    Protected by per-node ``_sp_ref_count`` so floating-point score snaps to
    exact ``0.0`` when the last holder leaves (zero float drift), with O(1)
    node split and amortized O(1) leaf eviction.

  - ``aggregation="max"`` (vLLM #38514-style):
        V(v) = max_{s covering v} w_s

Hybrid (Full-Attention + Mamba/GDN) Checkpoint-Aware Mode:
  When attached to a ``UnifiedTreeCore`` containing a ``TREE_STATE`` component
  (e.g. ``Qwen/Qwen3.5-27B``), each active ``session_id`` protects ONLY:
    1. Its single deepest resident device state checkpoint ``ckpt`` (via
       ``_sp_mamba_score``), leaving all older/shallower intermediate
       checkpoints at score ``0.0`` so they are evicted first; and
    2. Full-Attention prefix nodes on ``ckpt -> root`` (via ``_sp_score``),
       leaving orphaned Full-Attention suffixes below ``ckpt`` at ``0.0``.
  If a protected state checkpoint is evicted under pressure, affected sessions
  automatically recede to the next shallower resident checkpoint and immediately
  zero out the newly orphaned Full-Attention suffix.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Callable, Optional

from sglang.srt.mem_cache.evict_policy import EvictionStrategy


@dataclass(slots=True)
class SessionRecord:
    session_id: str
    anchor: Any = None
    state_node: Any = None
    weight: float = 0.0
    expiry_ts: float = 0.0
    has_explicit_priority: bool = False


class SessionPriorityTracker:
    """Tracks per-session RadixTree anchors and aggregates Full & State priorities."""

    def __init__(
        self,
        *,
        default_priority: float = 0.0,
        default_ttl_s: float = 600.0,
        aggregation: str = "sum",
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if default_priority < 0.0 or not math.isfinite(default_priority):
            raise ValueError(
                f"default_priority must be a finite non-negative float, got {default_priority!r}"
            )
        if default_ttl_s <= 0.0 or not math.isfinite(default_ttl_s):
            raise ValueError(
                f"default_ttl_s must be a finite positive float, got {default_ttl_s!r}"
            )
        if aggregation not in ("sum", "max"):
            raise ValueError(
                f"aggregation must be 'sum' or 'max', got {aggregation!r}"
            )

        self.default_priority = float(default_priority)
        self.default_ttl_s = float(default_ttl_s)
        self.aggregation = aggregation
        self.clock = clock

        # Set by UnifiedTreeCore when a TREE_STATE component (Mamba/GDN) exists.
        self._state_component_type: Any = None

        self.sessions: dict[str, SessionRecord] = {}
        # Maps id(node) -> set of session_ids currently anchored at that node (Full KV).
        self._anchor_to_sessions: dict[int, set[str]] = {}
        # Maps id(node) -> set of session_ids whose deepest resident state is on that node.
        self._state_to_sessions: dict[int, set[str]] = {}

        # Lightweight counters for telemetry / debugging.
        self.updates_applied = 0
        self.updates_pending = 0
        self.releases = 0
        self.expirations = 0
        self.state_recessions = 0

    def configure_state_component(self, component_type: Any) -> None:
        self._state_component_type = component_type

    @property
    def is_hybrid(self) -> bool:
        return self._state_component_type is not None

    def reset(self) -> None:
        self.sessions.clear()
        self._anchor_to_sessions.clear()
        self._state_to_sessions.clear()

    # ------------------------------------------------------------------
    # State checkpoint & path helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_non_root(node: Any) -> bool:
        return node is not None and getattr(node, "parent", None) is not None

    def _has_device_state(self, node: Any) -> bool:
        if self._state_component_type is None or not self._is_non_root(node):
            return False
        cdata = getattr(node, "component_data", None)
        if cdata is None:
            return False
        if isinstance(cdata, dict):
            cd = cdata.get(self._state_component_type)
        else:
            idx = int(self._state_component_type)
            cd = cdata[idx] if 0 <= idx < len(cdata) else None
        return cd is not None and cd.value is not None

    def _find_deepest_state(self, start_node: Any) -> Any:
        cur = start_node
        while self._is_non_root(cur):
            if self._has_device_state(cur):
                return cur
            cur = cur.parent
        return None

    # ------------------------------------------------------------------
    # Full-Attention path score maintenance
    # ------------------------------------------------------------------

    def _add_path_weight(
        self,
        anchor: Any,
        session_id: str,
        weight: float,
        stop_at: Any = None,
    ) -> None:
        if weight <= 0.0 or not self._is_non_root(anchor):
            return
        cur = anchor
        if self.aggregation == "sum":
            while self._is_non_root(cur) and cur is not stop_at:
                cur._sp_score = getattr(cur, "_sp_score", 0.0) + weight
                cur._sp_ref_count = getattr(cur, "_sp_ref_count", 0) + 1
                cur = cur.parent
        else:
            while self._is_non_root(cur) and cur is not stop_at:
                holds = getattr(cur, "_sp_holds", None)
                if holds is None:
                    holds = {}
                    cur._sp_holds = holds
                holds[session_id] = weight
                cur._sp_score = max(holds.values())
                cur = cur.parent

    def _remove_path_weight(
        self,
        anchor: Any,
        session_id: str,
        weight: float,
        stop_at: Any = None,
    ) -> None:
        if weight <= 0.0 or not self._is_non_root(anchor):
            return
        cur = anchor
        if self.aggregation == "sum":
            while self._is_non_root(cur) and cur is not stop_at:
                ref = getattr(cur, "_sp_ref_count", 0) - 1
                if ref <= 0:
                    cur._sp_ref_count = 0
                    cur._sp_score = 0.0
                else:
                    cur._sp_ref_count = ref
                    score = getattr(cur, "_sp_score", 0.0) - weight
                    cur._sp_score = score if score > 0.0 else 0.0
                cur = cur.parent
        else:
            while self._is_non_root(cur) and cur is not stop_at:
                holds = getattr(cur, "_sp_holds", None)
                if holds is not None:
                    holds.pop(session_id, None)
                    cur._sp_score = max(holds.values()) if holds else 0.0
                else:
                    cur._sp_score = 0.0
                cur = cur.parent

    def _delta_path_weight(
        self, anchor: Any, session_id: str, old_weight: float, new_weight: float
    ) -> None:
        if not self._is_non_root(anchor):
            return
        if old_weight <= 0.0 and new_weight <= 0.0:
            return
        if old_weight <= 0.0:
            self._add_path_weight(anchor, session_id, new_weight)
            return
        if new_weight <= 0.0:
            self._remove_path_weight(anchor, session_id, old_weight)
            return

        cur = anchor
        if self.aggregation == "sum":
            delta = new_weight - old_weight
            if delta == 0.0:
                return
            while self._is_non_root(cur):
                score = getattr(cur, "_sp_score", 0.0) + delta
                cur._sp_score = score if score > 0.0 else 0.0
                cur = cur.parent
        else:
            while self._is_non_root(cur):
                holds = getattr(cur, "_sp_holds", None)
                if holds is None:
                    holds = {}
                    cur._sp_holds = holds
                holds[session_id] = new_weight
                cur._sp_score = max(holds.values())
                cur = cur.parent

    # ------------------------------------------------------------------
    # Single-node Mamba/GDN checkpoint score maintenance
    # ------------------------------------------------------------------

    def _add_state_weight(self, node: Any, session_id: str, weight: float) -> None:
        if weight <= 0.0 or not self._is_non_root(node):
            return
        if self.aggregation == "sum":
            node._sp_mamba_score = getattr(node, "_sp_mamba_score", 0.0) + weight
            node._sp_mamba_ref_count = getattr(node, "_sp_mamba_ref_count", 0) + 1
        else:
            holds = getattr(node, "_sp_mamba_holds", None)
            if holds is None:
                holds = {}
                node._sp_mamba_holds = holds
            holds[session_id] = weight
            node._sp_mamba_score = max(holds.values())

    def _remove_state_weight(self, node: Any, session_id: str, weight: float) -> None:
        if weight <= 0.0 or not self._is_non_root(node):
            return
        if self.aggregation == "sum":
            ref = getattr(node, "_sp_mamba_ref_count", 0) - 1
            if ref <= 0:
                node._sp_mamba_ref_count = 0
                node._sp_mamba_score = 0.0
            else:
                node._sp_mamba_ref_count = ref
                score = getattr(node, "_sp_mamba_score", 0.0) - weight
                node._sp_mamba_score = score if score > 0.0 else 0.0
        else:
            holds = getattr(node, "_sp_mamba_holds", None)
            if holds is not None:
                holds.pop(session_id, None)
                node._sp_mamba_score = max(holds.values()) if holds else 0.0
            else:
                node._sp_mamba_score = 0.0

    def _delta_state_weight(
        self, node: Any, session_id: str, old_weight: float, new_weight: float
    ) -> None:
        if not self._is_non_root(node):
            return
        if old_weight <= 0.0 and new_weight <= 0.0:
            return
        if old_weight <= 0.0:
            self._add_state_weight(node, session_id, new_weight)
            return
        if new_weight <= 0.0:
            self._remove_state_weight(node, session_id, old_weight)
            return

        if self.aggregation == "sum":
            delta = new_weight - old_weight
            if delta == 0.0:
                return
            score = getattr(node, "_sp_mamba_score", 0.0) + delta
            node._sp_mamba_score = score if score > 0.0 else 0.0
        else:
            holds = getattr(node, "_sp_mamba_holds", None)
            if holds is None:
                holds = {}
                node._sp_mamba_holds = holds
            holds[session_id] = new_weight
            node._sp_mamba_score = max(holds.values())

    # ------------------------------------------------------------------
    # Index helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _attach_index(index: dict[int, set[str]], node: Any, session_id: str) -> None:
        if node is None or getattr(node, "parent", None) is None:
            return
        nid = id(node)
        bucket = index.get(nid)
        if bucket is None:
            index[nid] = {session_id}
        else:
            bucket.add(session_id)

    @staticmethod
    def _detach_index(index: dict[int, set[str]], node: Any, session_id: str) -> None:
        if node is None:
            return
        nid = id(node)
        bucket = index.get(nid)
        if bucket is not None:
            bucket.discard(session_id)
            if not bucket:
                index.pop(nid, None)

    def _detach_record(self, rec: SessionRecord) -> None:
        sid = rec.session_id
        if rec.anchor is not None:
            if rec.weight > 0.0:
                self._remove_path_weight(rec.anchor, sid, rec.weight)
            self._detach_index(self._anchor_to_sessions, rec.anchor, sid)
            rec.anchor = None
        if rec.state_node is not None:
            if rec.weight > 0.0:
                self._remove_state_weight(rec.state_node, sid, rec.weight)
            self._detach_index(self._state_to_sessions, rec.state_node, sid)
            rec.state_node = None

    def _attach_record(self, rec: SessionRecord, anchor: Any, state_node: Any) -> None:
        sid = rec.session_id
        rec.anchor = anchor
        rec.state_node = state_node
        if anchor is not None:
            self._attach_index(self._anchor_to_sessions, anchor, sid)
            if rec.weight > 0.0:
                self._add_path_weight(anchor, sid, rec.weight)
        if state_node is not None:
            self._attach_index(self._state_to_sessions, state_node, sid)
            if rec.weight > 0.0:
                self._add_state_weight(state_node, sid, rec.weight)

    # ------------------------------------------------------------------
    # Request & Out-of-Band control lifecycle
    # ------------------------------------------------------------------

    def on_request_finished(
        self,
        session_id: Optional[str],
        leaf_node: Any,
        *,
        aborted: bool = False,
    ) -> None:
        """Anchor ``session_id`` to its latest reusable leaf / state checkpoint."""
        if not session_id or aborted or not self._is_non_root(leaf_node):
            return

        if self.is_hybrid:
            ckpt = self._find_deepest_state(leaf_node)
            # Protect Full KV only up to the deepest resident Mamba checkpoint;
            # fall back to leaf_node only if no state exists yet on this short prefix.
            new_anchor = ckpt if ckpt is not None else leaf_node
            new_state = ckpt
        else:
            new_anchor = leaf_node
            new_state = None

        now = self.clock()
        rec = self.sessions.get(session_id)
        if rec is None:
            rec = SessionRecord(
                session_id=session_id,
                weight=self.default_priority,
                expiry_ts=now + self.default_ttl_s,
                has_explicit_priority=False,
            )
            self.sessions[session_id] = rec
            self._attach_record(rec, new_anchor, new_state)
            return

        # Drop expired priority before re-anchoring.
        if rec.expiry_ts > 0.0 and now > rec.expiry_ts:
            self._detach_record(rec)
            rec.weight = self.default_priority
            rec.has_explicit_priority = False
            rec.expiry_ts = now + self.default_ttl_s

        if rec.anchor is new_anchor and rec.state_node is new_state:
            if rec.expiry_ts <= now:
                rec.expiry_ts = now + self.default_ttl_s
            return

        self._detach_record(rec)
        if not rec.has_explicit_priority:
            rec.weight = self.default_priority
            rec.expiry_ts = now + self.default_ttl_s
        elif rec.expiry_ts <= now:
            rec.expiry_ts = now + self.default_ttl_s

        self._attach_record(rec, new_anchor, new_state)

    def update_session_priority(
        self,
        session_id: str,
        priority: float,
        ttl_s: Optional[float] = None,
    ) -> bool:
        """Out-of-band update of ``session_id`` priority and TTL.

        Returns True if ``session_id`` is currently anchored in the tree and
        its nodes were updated immediately; False if stored as pending for when
        the request's checkpoint lands (or ignored if priority == 0).
        """
        if not session_id:
            return False
        if not math.isfinite(priority):
            raise ValueError(f"priority must be finite, got {priority!r}")
        new_weight = max(0.0, float(priority))
        ttl = self.default_ttl_s if ttl_s is None else float(ttl_s)
        if not math.isfinite(ttl) or ttl < 0.0:
            raise ValueError(f"ttl_s must be finite and >= 0, got {ttl_s!r}")

        now = self.clock()
        expiry_ts = now + ttl

        rec = self.sessions.get(session_id)
        if rec is None:
            if new_weight <= 0.0 or ttl <= 0.0:
                return False
            self.sessions[session_id] = SessionRecord(
                session_id=session_id,
                anchor=None,
                state_node=None,
                weight=new_weight,
                expiry_ts=expiry_ts,
                has_explicit_priority=True,
            )
            self.updates_pending += 1
            return False

        old_weight = rec.weight
        rec.weight = new_weight
        rec.expiry_ts = expiry_ts
        rec.has_explicit_priority = True

        applied = False
        if rec.anchor is not None and self._is_non_root(rec.anchor):
            self._delta_path_weight(rec.anchor, session_id, old_weight, new_weight)
            applied = True
        if rec.state_node is not None and self._is_non_root(rec.state_node):
            self._delta_state_weight(rec.state_node, session_id, old_weight, new_weight)
            applied = True

        if applied:
            self.updates_applied += 1
            return True

        if new_weight <= 0.0 or ttl <= 0.0:
            self.sessions.pop(session_id, None)
            return False
        self.updates_pending += 1
        return False

    def release_session(self, session_id: str) -> int:
        """Release ``session_id`` (and any ``session_id:*`` child sessions)."""
        if not session_id:
            return 0
        prefix = session_id if session_id.endswith(":") else f"{session_id}:"
        targets = [
            sid
            for sid in list(self.sessions.keys())
            if sid == session_id or sid.startswith(prefix)
        ]
        for sid in targets:
            rec = self.sessions.pop(sid, None)
            if rec is None:
                continue
            self._detach_record(rec)
            self.releases += 1
        return len(targets)

    def expire_stale_sessions(self, now: Optional[float] = None) -> int:
        """Lazily drop expired sessions before building an eviction heap."""
        if not self.sessions:
            return 0
        ts = self.clock() if now is None else now
        expired = [
            sid
            for sid, rec in self.sessions.items()
            if rec.expiry_ts > 0.0 and ts > rec.expiry_ts
        ]
        for sid in expired:
            rec = self.sessions.pop(sid, None)
            if rec is None:
                continue
            self._detach_record(rec)
            self.expirations += 1
        return len(expired)

    # ------------------------------------------------------------------
    # Tree structure hooks (O(1) split, amortized O(1) leaf & state eviction)
    # ------------------------------------------------------------------

    def on_node_split(self, new_parent: Any, child: Any) -> None:
        """Inherit Full-Attention path score onto ``new_parent`` in O(1).

        Mamba/GDN state stays strictly on ``child`` (SGLang ``TREE_STATE``
        invariant), so ``new_parent`` starts with zero state score.
        """
        if self.aggregation == "sum":
            new_parent._sp_score = getattr(child, "_sp_score", 0.0)
            new_parent._sp_ref_count = getattr(child, "_sp_ref_count", 0)
        else:
            holds = getattr(child, "_sp_holds", None)
            if holds:
                new_parent._sp_holds = dict(holds)
                new_parent._sp_score = getattr(child, "_sp_score", 0.0)
            else:
                new_parent._sp_holds = {}
                new_parent._sp_score = 0.0
        new_parent._sp_mamba_score = 0.0
        new_parent._sp_mamba_ref_count = 0

    def on_state_evicted(self, state_node: Any) -> None:
        """Called when a device Mamba/GDN state slot on ``state_node`` is evicted.

        Any session whose deepest state was on ``state_node`` recedes to the
        nearest shallower resident state checkpoint (if any), and immediately
        zeroes out the newly orphaned Full-Attention nodes between them.
        """
        nid = id(state_node)
        sids = self._state_to_sessions.pop(nid, None)
        if sids:
            parent = getattr(state_node, "parent", None)
            fallback = self._find_deepest_state(parent)
            for sid in list(sids):
                rec = self.sessions.get(sid)
                if rec is None or rec.state_node is not state_node:
                    continue
                self.state_recessions += 1
                if rec.weight > 0.0:
                    self._remove_state_weight(state_node, sid, rec.weight)
                # Zero orphaned Full-Attention suffix from old anchor up to fallback.
                if rec.anchor is not None:
                    if rec.weight > 0.0:
                        self._remove_path_weight(
                            rec.anchor, sid, rec.weight, stop_at=fallback
                        )
                    self._detach_index(self._anchor_to_sessions, rec.anchor, sid)
                if fallback is not None:
                    rec.anchor = fallback
                    rec.state_node = fallback
                    self._attach_index(self._anchor_to_sessions, fallback, sid)
                    self._attach_index(self._state_to_sessions, fallback, sid)
                    if rec.weight > 0.0:
                        self._add_state_weight(fallback, sid, rec.weight)
                else:
                    rec.anchor = None
                    rec.state_node = None
                    self.sessions.pop(sid, None)

        state_node._sp_mamba_score = 0.0
        state_node._sp_mamba_ref_count = 0
        if hasattr(state_node, "_sp_mamba_holds"):
            state_node._sp_mamba_holds = {}

    def on_node_evicted(self, leaf_node: Any) -> None:
        """Called when Full-Attention KV on ``leaf_node`` is evicted."""
        # If this leaf also held a tracked state checkpoint, handle state recession first.
        if id(leaf_node) in self._state_to_sessions:
            self.on_state_evicted(leaf_node)

        nid = id(leaf_node)
        sids = self._anchor_to_sessions.pop(nid, None)
        if sids:
            parent = getattr(leaf_node, "parent", None)
            if self.is_hybrid:
                fallback = self._find_deepest_state(parent)
                for sid in list(sids):
                    rec = self.sessions.get(sid)
                    if rec is None or rec.anchor is not leaf_node:
                        continue
                    if rec.weight > 0.0:
                        self._remove_path_weight(
                            parent, sid, rec.weight, stop_at=fallback
                        )
                    if fallback is not None:
                        rec.anchor = fallback
                        self._attach_index(self._anchor_to_sessions, fallback, sid)
                        if rec.state_node is not fallback:
                            if rec.state_node is not None:
                                if rec.weight > 0.0:
                                    self._remove_state_weight(
                                        rec.state_node, sid, rec.weight
                                    )
                                self._detach_index(
                                    self._state_to_sessions, rec.state_node, sid
                                )
                            rec.state_node = fallback
                            self._attach_index(
                                self._state_to_sessions, fallback, sid
                            )
                            if rec.weight > 0.0:
                                self._add_state_weight(fallback, sid, rec.weight)
                    else:
                        self.sessions.pop(sid, None)
            else:
                parent_valid = self._is_non_root(parent)
                for sid in list(sids):
                    rec = self.sessions.get(sid)
                    if rec is None or rec.anchor is not leaf_node:
                        continue
                    if parent_valid:
                        rec.anchor = parent
                        self._attach_index(self._anchor_to_sessions, parent, sid)
                    else:
                        self.sessions.pop(sid, None)

        # Clear score metadata on the evicted leaf.
        leaf_node._sp_score = 0.0
        leaf_node._sp_ref_count = 0
        if hasattr(leaf_node, "_sp_holds"):
            leaf_node._sp_holds = {}


class SessionPriorityStrategy(EvictionStrategy):
    """Evict GPU leaves & hybrid state checkpoints by ``(score, last_access_time)``."""

    def __init__(
        self,
        *,
        default_priority: float = 0.0,
        default_ttl_s: float = 600.0,
        aggregation: str = "sum",
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.tracker = SessionPriorityTracker(
            default_priority=default_priority,
            default_ttl_s=default_ttl_s,
            aggregation=aggregation,
            clock=clock,
        )

    def configure_state_component(self, component_type: Any) -> None:
        self.tracker.configure_state_component(component_type)

    def reset(self) -> None:
        self.tracker.reset()

    def on_request_finished(
        self, req: Any, leaf_node: Any, *, aborted: bool = False
    ) -> None:
        session_id = getattr(req, "session_id", None)
        self.tracker.on_request_finished(session_id, leaf_node, aborted=aborted)

    def update_session_priority(
        self,
        session_id: str,
        priority: float,
        ttl_s: Optional[float] = None,
    ) -> bool:
        return self.tracker.update_session_priority(session_id, priority, ttl_s)

    def on_session_released(self, session_id: str) -> int:
        return self.tracker.release_session(session_id)

    def expire_stale_sessions(self, now: Optional[float] = None) -> int:
        return self.tracker.expire_stale_sessions(now=now)

    def on_node_split(self, new_parent: Any, child: Any) -> None:
        self.tracker.on_node_split(new_parent, child)

    def on_node_evicted(self, leaf_node: Any) -> None:
        self.tracker.on_node_evicted(leaf_node)

    def on_state_evicted(self, state_node: Any) -> None:
        self.tracker.on_state_evicted(state_node)

    def get_priority(self, node: Any) -> tuple[float, float]:
        return (getattr(node, "_sp_score", 0.0), node.last_access_time)

    def get_state_priority(self, node: Any) -> tuple[float, float]:
        return (getattr(node, "_sp_mamba_score", 0.0), node.last_access_time)
