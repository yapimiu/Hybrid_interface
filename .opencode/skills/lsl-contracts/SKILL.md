---
name: lsl-contracts
description: Preserve EEG LSL streams, timestamps, recording format and reconnect correctness.
---

# lsl-contracts

Use README, docs, app/viewer.py and app/recording.py as contract. Raw signal_array is latest `(samples, channels)`. Monotonic LSL timestamps must be preserved. Investigate stalled streams/reconnect using synthetic tests; do not require real hardware or install native LSL without approval.

Use a bounded scope, inspect actual implementation and report test evidence.
