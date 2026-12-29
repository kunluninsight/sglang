"""Replay the same finite set of turns through independent closed-loop clients."""

from collections import deque
from itertools import islice


class SessionCohort:
    """FIFO admission for one event loop, with at most one live turn per session.

    The observed IDs define membership only. Session order comes from the input
    trace and completion order comes from the current run. Roots contain a
    session_id and an ordered list of requests with distinct rid values.
    """

    def __init__(self, roots, concurrency, ids, *, sessions):
        if not 0 < concurrency <= sessions:
            raise ValueError("Concurrency must be positive and fit the session pool")
        self.concurrency = concurrency
        self.admitted = frozenset(ids)
        if not self.admitted or len(self.admitted) != len(ids):
            raise ValueError("Expected distinct request IDs")
        self.remaining = iter(self._validate_prefix(roots, sessions))
        self.ready = deque((root, 0) for root in islice(self.remaining, sessions))
        self.busy = {}

    def _validate_prefix(self, roots, sessions):
        remaining = set(self.admitted)
        seen_sessions = set()
        prefix = []
        for root in roots:
            if not remaining:
                break
            calls = root["requests"]
            sid = root["session_id"]
            if sid in seen_sessions or not calls or calls[0]["rid"] not in remaining:
                raise ValueError("Expected a prefix of distinct sessions")
            seen_sessions.add(sid)
            prefix.append(root)
            cut = False
            for call in calls:
                rid = call["rid"]
                if rid not in self.admitted:
                    cut = True
                elif cut or rid not in remaining:
                    raise ValueError("Duplicate turn or gap in the session prefix")
                else:
                    remaining.remove(rid)
            if cut:
                sessions -= 1
                if not sessions and remaining:
                    raise ValueError("No complete session can admit the next root")
        if remaining:
            raise ValueError("Unknown request IDs")
        return prefix

    def take(self, now=None):
        """Return one ready request or None. Drain admitted turns past the cutoff."""
        if not self.ready or len(self.busy) >= self.concurrency:
            return None
        root, index = self.ready.popleft()
        request = root["requests"][index]
        self.busy[request["rid"]] = (root, index)
        call = {**request, "session_id": root["session_id"], "phase": "measure"}
        if "source_row" in root:
            call["source_row"] = root["source_row"]
        return call

    def finish(self, rid):
        """Release an in-flight slot after a successful final response."""
        root, index = self.busy.pop(rid)
        calls = root["requests"]
        if index + 1 == len(calls):
            replacement = next(self.remaining, None)
            if replacement is not None:
                self.ready.append((replacement, 0))
        elif calls[index + 1]["rid"] in self.admitted:
            self.ready.append((root, index + 1))
        # A session cut by the reference window cannot admit a replacement.
