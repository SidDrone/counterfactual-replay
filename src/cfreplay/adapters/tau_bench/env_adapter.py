"""Wraps tau_bench's Env as a ReplayableEnv.

tau-bench keeps its database as in-memory dicts, so snapshot/restore is a deepcopy and
fingerprint() is a hash of the DB -- which also gives us cheap prefix verification."""
