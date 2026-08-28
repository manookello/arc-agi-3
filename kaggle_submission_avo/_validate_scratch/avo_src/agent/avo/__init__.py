"""AVO-style agent core: inspect context -> plan -> implement -> evaluate ->
diagnose -> repair.

The loop is domain- and model-agnostic. It talks to exactly two interfaces:
`EnvAdapter` (the external interface actions go through) and `Model` (the thing
that reasons). Swapping ARC-AGI-3 for another domain, or the Claude CLI for a
local vLLM server, should not require touching `loop.py`.
"""
