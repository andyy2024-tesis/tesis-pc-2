---
name: plan-dependencies
description: When the user orders steps ("after picking X, run Y"), Y uses the X winner; never fill the gap with a default
metadata:
  type: feedback
---

When the user's plan says a step comes after a choice ("after picking the best embedding type, we run..."), that step
uses the chosen option and waits for the choice. Don't start it early with a default option just because the user
didn't name one for that step.

**Why:** 2026-11-19 night: I queued V2 + embedding on the 100-recording pairs first, with the DDSP's own embedding "by
default". The user: "i clearly said that after picking the winner (the best embedding type) we run this".

**How to apply:** order queues by the plan's dependencies. When a choice decides later runs, write it to a file the
queue reads at launch time, so the user's ear can still override it. See [[talk-before-acting]].
