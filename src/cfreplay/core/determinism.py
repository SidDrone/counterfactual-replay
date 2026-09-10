"""Seeding, temperature control, and the forced-prefix mechanism.

Controls the sources of nondeterminism that break replay fidelity: sampling temperature,
user-simulator randomness, tool-call id generation, and dict ordering in observations."""
