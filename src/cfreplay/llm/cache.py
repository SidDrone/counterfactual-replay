"""Content-addressed response cache (sqlite), keyed by hash(model, messages, tools, params, seed).

Makes replays reproducible and lets you re-run analysis without paying for calls twice."""
