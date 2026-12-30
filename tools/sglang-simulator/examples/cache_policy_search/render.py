"""Render prefill cache overrides for a clean base configuration."""

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KEYS = {"host", "write", "evict", "threshold"}


def resolve(name, ancestors=()):
    if not re.fullmatch("[A-Z][A-Z0-9]*", name) or name in ancestors:
        raise ValueError(f"Invalid policy reference {name!r}")
    node = json.loads((ROOT / "policies" / f"{name}.json").read_text())
    parent = node["parent"]
    if (parent is None) != (name == "B0"):
        raise ValueError("Only B0 can be a root")
    base = resolve(parent, (*ancestors, name)) if parent else {}
    policy = base | node["changes"]
    if set(policy) != KEYS:
        raise ValueError("Unexpected cache settings")
    host, threshold = policy["host"], policy["threshold"]
    if type(host) is not int or not 120 <= host <= 256:
        raise ValueError("Host size must be 120 to 256 GiB per rank")
    if policy["write"] not in ("write_back", "write_through"):
        raise ValueError("Unknown write policy")
    if policy["evict"] not in ("lru", "lfu", "slru", "tlru"):
        raise ValueError("Unknown eviction policy")
    if type(threshold) is not int or not 0 <= threshold <= 262144:
        raise ValueError("Invalid threshold in tokens")
    if (policy["evict"] == "tlru") != bool(threshold):
        raise ValueError("Only T-LRU requires a positive threshold")
    return policy


def render(name, *, target):
    policy = resolve(name)
    if target not in ("gpu", "sim"):
        raise ValueError(target)
    host = policy["host"]
    # This example uses a 78/79 host capacity correction for two different KV layouts.
    options = {
        "hicache_size": round(host * 78 / 79) if target == "sim" else host,
        "hicache_write_policy": policy["write"],
    }
    if policy["evict"] != "lru" or target == "sim":
        options["radix_eviction_policy"] = policy["evict"]
    if policy["evict"] == "tlru":
        config = {"threshold": policy["threshold"], "next_prompt_estimate": 0}
        if target == "gpu":
            config = json.dumps(config, separators=(",", ":"))
        options["radix_eviction_policy_config"] = config
    if target == "gpu":
        return {key.replace("_", "-"): value for key, value in options.items()}
    return options


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy")
    parser.add_argument("target", choices=("gpu", "sim"))
    args = parser.parse_args()
    print(json.dumps(render(args.policy, target=args.target), indent=2))
