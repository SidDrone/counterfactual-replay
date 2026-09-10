"""ReplayableEnv protocol: reset(task) / step(action) / fingerprint() / evaluate().

Any benchmark that implements this protocol can be replayed. snapshot()/restore() are
optional fast paths; the fallback is re-executing the recorded prefix from reset()."""
