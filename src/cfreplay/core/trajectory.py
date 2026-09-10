"""Step / Trajectory dataclasses + JSON (de)serialization.

A Step records: index, actor (agent|user|env), the action (tool call or message),
the observation returned, and an optional env-state fingerprint for prefix verification."""
