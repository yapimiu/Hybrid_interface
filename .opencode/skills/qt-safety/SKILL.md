---
name: qt-safety
description: Avoid Qt GUI threading, lifecycle and signal/slot regressions.
---

# qt-safety

Check QObjects live on GUI thread; background acquisition communicates via signals. Ensure cleanup of timers, streams and workers on close or disconnect. Run UI tests headless if feasible; do not assume Mac GUI behavior based on Windows paths.

Use a bounded scope, inspect actual implementation and report test evidence.
