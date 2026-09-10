"""Action types (ToolCall, AgentMessage, UserMessage) and canonicalization.

Canonical form (sorted JSON args, normalized strings) is what equality and hashing use,
so 'same action' is well-defined when checking whether a correction actually changed anything."""
