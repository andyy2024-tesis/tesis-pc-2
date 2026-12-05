---
name: thesis-style
description: "Thesis writing rules from the user (2026-11-23) - impersonal voice, never \"el autor pidió\", real figures not placeholders, two-column 10pt article"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 6701c18f-b230-4c31-983d-9e49a9f1bfec
  modified: 2026-11-24T00:48:53.349Z
---

Write the thesis in impersonal voice ("se eligió ... porque ..."). Never narrate the user's decisions as requests
("la rigidez aprendida que pidió el autor", "el autor propuso", "el favorito del autor"): state each decision with
its reason; "preferido en la escucha" instead of "favorito". The single-listener fact (who also built the models)
appears only in methods and limitations.

Figures: generate them locally from the results (analysis/fig_thesis.py, analysis/fig_kad.py -> tesis-doc-2/figuras)
and put them in; never leave \pendiente figure placeholders. Look at a PNG render before committing.

Layout (changed 2026-11-26, advisor agreed): article class, 10pt, two columns, letter, 2 cm margins. Page 1
(title block, resumen, abstract) and the appendices (longtables) are one column. Former chapters are \section
(refer to them in feminine: "la \cref{cap:...}"). New tables: table if they fit a column (first column X when
labels are long), else table* with adjustbox max width; column figures at 3.35 in (C in fig_thesis.py), full-width
ones figure*. Display equations must fit ~8.4 cm (split with split/gather).

**Why:** the user is the author ("i am the autor why do you phrase it like that"); asked "why placeholders, just
generate them". **How to apply:** every new thesis paragraph and figure. See [[thesis-writing]].
