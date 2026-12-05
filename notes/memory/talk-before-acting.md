---
name: talk-before-acting
description: "When the user asks a question or says \"before you do anything\"/\"wait\", answer and stop; launch nothing, not even runs approved earlier"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 6701c18f-b230-4c31-983d-9e49a9f1bfec
  modified: 2026-11-20T03:51:35.016Z
---

When the user's message is a question about the plan ("shouldn't we...?", "what do you think?"), or says "before you do
anything" / "wait", reply with the answer only and wait for an explicit go. Do not start runs, write code or queue jobs
in that turn, even ones approved in an earlier message.

**Why:** 2026-11-19 night: the user asked whether to swap the 5x DDSP for vocoder embeddings; I answered and then
started V2 training and wrote the embedding code in the same turn. The user: "wait what the fuck are you doing? we need
to talk first". Also proposed V1 for a test when V2 was the agreed best ("it might be a waste of time").

**How to apply:** discussion turn = text only, end with the decision needed. Proposals should build on the agreed best
setup (currently V2), not on older baselines just because a control run exists. See [[overnight-autonomy]] (autonomy
applies only when the user is away and the plan is settled).
