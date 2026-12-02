"""Results of the listening test with other listeners (site listening-test-1, answers in Neon).

Reads DATABASE_URL from ~/.config/tesis/neon.env (outside the repo), keeps the participants who rated at least one
excerpt, and writes only aggregates to analysis/results/listening_test.json:
  per version: mean realism (0-100) with a 95 % bootstrap interval over listeners, % that heard background hiss,
  % that heard odd noises, % of excerpts where it was the favourite;
  paired comparisons (per-listener mean realism, Wilcoxon signed-rank);
  listener profile counts.

    uv run python analysis/listening_test_results.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg
from scipy.stats import wilcoxon

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "analysis" / "results" / "listening_test.json"
PAIRS = [("v2_100", "final_v2"), ("final_v2", "final"), ("v2_100", "x5"), ("x5", "final"), ("final", "ddsp"),
         ("real", "v2_100"), ("real", "final_v2")]


def db_url():
    for line in (Path.home() / ".config" / "tesis" / "neon.env").read_text().splitlines():
        if line.startswith("DATABASE_URL="):
            return line.split("=", 1)[1].strip().strip("'\"")
    raise SystemExit("DATABASE_URL not found")


def main():
    with psycopg.connect(db_url()) as conn:
        r = pd.read_sql("select participante, extracto, version, preferida, realismo, ruido_fondo, ruidos_extranos "
                        "from respuestas", conn)
        p = pd.read_sql("select id, instrumento, anios, escucha from participantes", conn)
    r = r.drop_duplicates(["participante", "extracto", "version"], keep="last")
    p = p[p.id.isin(r.participante)]
    rng = np.random.default_rng(0)
    per = r.groupby(["participante", "version"]).realismo.mean().unstack()
    res = {"listeners": int(len(per)), "excerpt_ratings": int(r.groupby(["participante", "extracto"]).ngroups),
           "versions": {}, "pairs": [], "profile": {}}
    for v in per.columns:
        x = per[v].dropna().values
        boots = [rng.choice(x, len(x)).mean() for _ in range(5000)]
        g = r[r.version == v]
        res["versions"][v] = {"realismo": float(x.mean()), "ci": [float(np.percentile(boots, 2.5)),
                                                                   float(np.percentile(boots, 97.5))],
                              "soplido": 100 * float(g.ruido_fondo.mean()), "extranos": 100 * float(g.ruidos_extranos.mean()),
                              "preferida": 100 * float(g.preferida.mean()), "n": int(len(g))}
    for a, b in PAIRS:
        d = (per[a] - per[b]).dropna()
        res["pairs"].append({"a": a, "b": b, "diff": float(d.mean()), "wins": int((d > 0).sum()), "n": int(len(d)),
                             "p": float(wilcoxon(d).pvalue) if (d != 0).any() else 1.0})
    for c in ("instrumento", "anios", "escucha"):
        res["profile"][c] = {str(k): int(v) for k, v in p[c].fillna("—").value_counts().items()}
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
