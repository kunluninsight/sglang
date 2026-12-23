"""Fit speculative decoding acceptance profiles from collected schedule batches.

Pure functional core: selects among pooled, two-phase, and per-step prefix
histograms using BIC-penalized log-likelihood so small or stationary calibration
sets automatically fall back to simpler distributions without hand tuning.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Iterable, Sequence

# Numeric ForwardMode values matching train.py (DECODE=2, TARGET_VERIFY=5, DRAFT_EXTEND_V2=6).
_DECODE_MODES = frozenset({2, 5, 6})
_LEADER_RE = re.compile(r"(?:^TP0[.-]|-ADP\d+)")


@dataclass(frozen=True)
class DraftProfileFit:
    """Selected speculative acceptance profile ready for ``spec_correct_drafts_histogram``."""

    kind: str  # "pooled", "two_phase", or "per_step"
    config: list[int] | dict
    width: int
    num_requests: int
    num_steps: int
    bic: float
    log_likelihood: float
    pooled_bic: float

    def to_summary_dict(self) -> dict:
        return {
            "kind": self.kind,
            "width": self.width,
            "num_requests": self.num_requests,
            "num_steps": self.num_steps,
            "bic": self.bic,
            "pooled_bic": self.pooled_bic,
            "log_likelihood": self.log_likelihood,
            "spec_correct_drafts_histogram": self.config,
        }


def _histogram(values: Iterable[int], width: int) -> list[int]:
    counts = [0] * width
    for value in values:
        if 1 <= value <= width:
            counts[value - 1] += 1
    return counts


def _multinomial_log_likelihood(counts: Sequence[int]) -> float:
    total = sum(counts)
    if total <= 0:
        return 0.0
    return sum(n * math.log(n / total) for n in counts if n > 0)


def _bic(log_likelihood: float, df: int, n_samples: int) -> float:
    return -2.0 * log_likelihood + df * math.log(max(n_samples, 1))


def fit_draft_profile(
    sequences: Sequence[Sequence[int]],
    width: int,
    *,
    max_prefix_steps: int = 12,
    min_step_samples: int = 30,
) -> DraftProfileFit:
    """Select the lowest-BIC acceptance distribution across pooled, two-phase, and per-step."""
    if width < 2:
        raise ValueError(f"draft profile width must be >= 2; got {width}")
    if max_prefix_steps < 0:
        raise ValueError(f"max_prefix_steps must be >= 0; got {max_prefix_steps}")
    if min_step_samples <= 0:
        raise ValueError(f"min_step_samples must be > 0; got {min_step_samples}")

    nonempty = [
        [int(v) for v in seq if 1 <= int(v) <= width]
        for seq in sequences
        if seq
    ]
    nonempty = [seq for seq in nonempty if seq]
    if not nonempty:
        raise ValueError("fit_draft_profile requires at least one committed step")

    whole = _histogram((v for seq in nonempty for v in seq), width)
    total_steps = sum(whole)
    if total_steps <= 0:
        raise ValueError("fit_draft_profile requires at least one valid committed count")

    df_per_hist = width - 1
    pooled_ll = _multinomial_log_likelihood(whole)
    pooled_bic = _bic(pooled_ll, df_per_hist, total_steps)
    best = DraftProfileFit(
        kind="pooled",
        config=whole,
        width=width,
        num_requests=len(nonempty),
        num_steps=total_steps,
        bic=pooled_bic,
        log_likelihood=pooled_ll,
        pooled_bic=pooled_bic,
    )

    if max_prefix_steps == 0 or len(nonempty) < min_step_samples:
        return best

    # Precompute per-step histograms up to max_prefix_steps.
    step_hists: list[list[int]] = []
    for idx in range(max_prefix_steps):
        step_hists.append(
            _histogram((seq[idx] for seq in nonempty if len(seq) > idx), width)
        )

    cum_init = [0] * width
    per_step_ll = 0.0
    per_step_valid = True
    for k in range(1, max_prefix_steps + 1):
        step_hist = step_hists[k - 1]
        step_n = sum(step_hist)
        cum_init = [a + b for a, b in zip(cum_init, step_hist)]
        tail = [w - c for w, c in zip(whole, cum_init)]
        init_n = sum(cum_init)
        tail_n = sum(tail)
        if tail_n < min_step_samples:
            break

        tail_ll = _multinomial_log_likelihood(tail)

        # Candidate 1: two-phase (shared initial_histogram across steps 1..k).
        if init_n >= min_step_samples:
            two_ll = _multinomial_log_likelihood(cum_init) + tail_ll
            two_bic = _bic(two_ll, 2 * df_per_hist, total_steps)
            if two_bic < best.bic:
                best = DraftProfileFit(
                    kind="two_phase",
                    config={
                        "initial_steps": k,
                        "initial_histogram": list(cum_init),
                        "histogram": list(tail),
                    },
                    width=width,
                    num_requests=len(nonempty),
                    num_steps=total_steps,
                    bic=two_bic,
                    log_likelihood=two_ll,
                    pooled_bic=pooled_bic,
                )

        # Candidate 2: per-step initial_histograms (distinct histogram per step 1..k).
        if step_n < min_step_samples:
            per_step_valid = False
        if per_step_valid:
            per_step_ll += _multinomial_log_likelihood(step_hist)
            if k >= 2:
                ps_ll = per_step_ll + tail_ll
                ps_bic = _bic(ps_ll, (k + 1) * df_per_hist, total_steps)
                if ps_bic < best.bic:
                    best = DraftProfileFit(
                        kind="per_step",
                        config={
                            "initial_histograms": [list(h) for h in step_hists[:k]],
                            "histogram": list(tail),
                        },
                        width=width,
                        num_requests=len(nonempty),
                        num_steps=total_steps,
                        bic=ps_bic,
                        log_likelihood=ps_ll,
                        pooled_bic=pooled_bic,
                    )

    return best


def extract_committed_sequences(
    schedule_batch_paths: Iterable[Path],
    *,
    allowed_rids: set[str] | None = None,
) -> tuple[list[list[int]], int]:
    """Extract ordered per-request committed token counts from decode trace files."""
    # Per request: dict keyed by verify_ct (or synthetic index) -> (order_key, committed).
    per_req: dict[str, dict[int, tuple[tuple[int, int], int]]] = defaultdict(dict)
    width = 0
    row_seq = 0
    for path in sorted(schedule_batch_paths):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                row_seq += 1
                if row.get("forward_mode") not in _DECODE_MODES:
                    continue
                infos = row.get("request_infos") or ()
                if not infos:
                    continue
                counts = row.get("committed") or row.get("accept_lens")
                if not counts or len(counts) != len(infos):
                    continue
                verify_cts = row.get("verify_ct")
                step_id = int(row.get("step_id", row_seq))
                row_width = int(row.get("verify_width") or 0)
                if row_width > width:
                    width = row_width
                for idx, (info, committed) in enumerate(zip(infos, counts)):
                    rid = str(info["rid"])
                    if allowed_rids is not None and rid not in allowed_rids:
                        continue
                    c = int(committed)
                    if c <= 0:
                        continue
                    if c > width:
                        width = c
                    if verify_cts and idx < len(verify_cts) and int(verify_cts[idx]) > 0:
                        dedup_key = int(verify_cts[idx])
                        order_key = (dedup_key, step_id)
                    else:
                        dedup_key = len(per_req[rid]) + 1
                        order_key = (step_id, row_seq)
                    per_req[rid].setdefault(dedup_key, (order_key, c))

    sequences = [
        [c for _, c in sorted(steps.values(), key=lambda item: item[0])]
        for _, steps in sorted(per_req.items())
        if steps
    ]
    return sequences, width


def fit_draft_profile_from_root(
    data_root: Path | str | Sequence[Path | str],
    *,
    allowed_rids: set[str] | None = None,
    max_prefix_steps: int = 12,
    min_step_samples: int = 30,
) -> DraftProfileFit | None:
    """Discover leader decode schedule_batch traces under ``data_root`` and fit a profile."""
    roots = (
        [Path(data_root).expanduser()]
        if isinstance(data_root, (str, Path))
        else [Path(r).expanduser() for r in data_root]
    )
    all_files = sorted({p for r in roots for p in r.rglob("*.schedule_batch.jsonl")})
    candidates = [p for p in all_files if _LEADER_RE.search(p.name)] or all_files
    sequences, width = extract_committed_sequences(candidates, allowed_rids=allowed_rids)
    if not sequences or width < 2:
        return None
    return fit_draft_profile(
        sequences,
        width,
        max_prefix_steps=max_prefix_steps,
        min_step_samples=min_step_samples,
    )
