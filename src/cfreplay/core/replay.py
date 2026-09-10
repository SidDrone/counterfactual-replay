"""SuffixReplayer: the heart of the project.

replay(trajectory, k, action_k):
  1. reset env to the trajectory's task
  2. force the recorded prefix steps[0:k] (agent actions + user messages taken from the log,
     env observations re-executed and checked against the record -> PrefixDivergenceError)
  3. inject action_k (corrected, or the original one for fidelity checks)
  4. roll out the suffix freshly with the live agent + user simulator
  5. evaluate() -> ReplayResult(outcome, reward, suffix trajectory, cost, metadata)"""
