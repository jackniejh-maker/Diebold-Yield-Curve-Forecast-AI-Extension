"""Export the candidate features of model_analytics/additional_feature_screen.ipynb.

Runs that notebook's own setup and feature cells (cells 2, 8 and 9) without modification of
their feature logic, using the cached files in data/external (no FRED download: `fred` is set to
None and REFRESH_EXTERNAL stays False). `oof` is replaced by a placeholder because only the
feature columns are needed. Writes, for MODEL_KIND = beta and yield:

    origin_features_<kind>.csv   one row per origin, every origin-level candidate
    row_features_<kind>.csv      (origin, k) candidates such as ar_move_*
    feature_groups_<kind>.json   the notebook's feature groups

Usage, from anywhere inside the repository:
    python other_models/alt_models/features/export_features.py beta
    python other_models/alt_models/features/export_features.py yield
"""

import json
import os
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
NOTEBOOK = ROOT / "model_analytics" / "additional_feature_screen.ipynb"

kind = sys.argv[1] if len(sys.argv) > 1 else "beta"
nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
cells = {i: "".join(c["source"]) for i, c in enumerate(nb["cells"])}
setup = "\n".join(l for l in cells[2].splitlines() if not l.strip().startswith("%pip") and "fredapi" not in l)
setup = setup.replace('MODEL_KIND = "beta"', f'MODEL_KIND = "{kind}"')
external = "\n".join("fred = None" if l.strip().startswith("fred =") else ("" if "fred_key" in l else l)
                     for l in cells[9].splitlines())

os.chdir(ROOT / "model_analytics")
g = {"display": print}
exec(setup, g)
d = g["data"]
g["oof"] = pd.DataFrame({"origin": d["origin"], "k": d["k"], "target_name": g["TARGETS"][0],
                         "target_date": d["target"], "residual": 0.0})
exec(cells[8], g)
exec(external, g)

grid, groups, row_level = g["origin_grid"], g["FEATURE_GROUPS"], g["ROW_LEVEL"]
origin_feats = [n for names in groups.values() for n in names if n not in row_level and n in grid.columns]
grid[origin_feats].rename_axis("origin").reset_index().to_csv(HERE / f"origin_features_{kind}.csv", index=False)
g["data"][["origin", "k"] + row_level].to_csv(HERE / f"row_features_{kind}.csv", index=False)
(HERE / f"feature_groups_{kind}.json").write_text(json.dumps(groups, indent=1))
print(kind, {k: len(v) for k, v in groups.items()})
