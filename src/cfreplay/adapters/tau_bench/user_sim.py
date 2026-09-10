"""Deterministic wrapper around tau-bench's LLM user simulator.

Prefix user turns are served from the recorded trajectory; suffix turns hit the live
simulator through the response cache so re-runs of the same replay are reproducible."""
