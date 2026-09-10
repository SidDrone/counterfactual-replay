"""Per-step credit.

credit(k) = P(success | a_k -> a_k', resampled suffix) - P(success | a_k, resampled suffix)
The second term comes from identity replays, so credit is measured against replay noise, not 0."""
