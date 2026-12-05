---
name: always-commit-push
description: Always commit and push after changes, in both the thesis doc repo and the code repo
metadata:
  type: feedback
---

After every round of changes, commit and push right away, in both repos:
- **Thesis document** (tesis-doc-2, remote andyy2024-tesis/tesis-doc-2). Never compile it; the user compiles elsewhere.
- **Code** (tesis, remote andyy2024-tesis/tesis-pc-2; private, for development), guitar-vst and listening-test-1 the same way. Weights and wav files are gitignored; new weights go to the Hub with scripts/weights.py upload ([[project-portability]]).
- On the university PC (until 2026-12-04) each repo pushed with its own deploy key (~/.ssh/tesis_deploy, tesis_doc_deploy, tesis_doc_1, guitar_vst); on another machine use the GitHub auth set up there.

**Why:** The user compiles and reviews on another PC that has texlive, so they can only see what has been pushed. On 2026-11-08 they extended the rule to the code repo.

**How to apply:** End each edit round with a commit and a push. Don't wait to be asked, and don't leave changes uncommitted. This replaces the old "never commit unless asked" default.
