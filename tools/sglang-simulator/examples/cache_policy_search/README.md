# Prefill cache policy archive

These commits reconstruct the configuration history from recorded settings.
The original runs used generated launch configurations. The commit IDs identify
reviewable reproductions created after the runs. No engine source is patched.

Run `python render.py B0 gpu` or `python render.py B0 sim` from this directory.
Replace B0 with a policy stem from `policies/`. Apply each result to a clean
prefill baseline with hierarchical caching and unified radix support enabled.
The GPU adapter uses a JSON object with hyphenated keys. LRU uses the default.
The simulator adapter emits Python keyword arguments as JSON. Its host memory
conversion is specific to the two layouts in this example. Read back effective
token capacities before using this conversion elsewhere.

Policies inherit settings from one parent. A change replaces a field completely.
Host sizes are GiB per rank. Thresholds count tokens. A zero threshold removes
T-LRU settings for the other eviction policies. A branch can retain several
alternatives. Never apply the files in chronological order as cumulative patches.

Round records identify the exact revision associated with each attempt.
A repeated measurement shares an existing policy revision. A rejected launch
has no performance result. The intermediate GPU revision for the rejected
launch preserves the original string encoding for inspection. Use the corrected
branch tip to render nested objects for deployment.

The archive intentionally excludes private workloads, measurements, hardware
identifiers, platform access and process management. It will only print settings.
