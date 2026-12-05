---
name: audio-player-prefs
description: "How the user wants audio comparison players to behave (start from 0, no loop, one clip at a time)"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 6701c18f-b230-4c31-983d-9e49a9f1bfec
  modified: 2026-10-29T02:07:38.063Z
---

Audio comparison players: each clip starts from second 0 when clicked, never loops, only one plays at a time, and clicking a version plays only that version (no sequential "all versions in one file" media).

**Why:** the user was very annoyed by "continue from the same second" and auto-repeat on the listening page, and by sequential videos in the deck.

**How to apply:** default to plain play-from-start, no loop, in any listening page or deck clip. Never redraw play/pause icons every animation frame: it swallows clicks. See [[thesis-guitar-ddsp]].
