"""Backfill summary.json fields that older retrieval runs did not record:
the prior ranges ("priors") and the maximum log-likelihood and parameter
count ("ln_like_max", "n_params", used for BIC). Login node is fine: it only
unpickles result.pkl, no likelihood calls.

    platon-python write_priors.py ~/scratch/platon
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

for pkl in sorted(Path(sys.argv[1]).expanduser().glob("*/*/result.pkl")):
    summ = pkl.parent / "summary.json"
    if not summ.exists():
        continue
    d = json.loads(summ.read_text())
    if all(k in d for k in ("priors", "ln_like_max", "n_params")):
        continue
    r = pickle.load(open(pkl, "rb"))
    names = r.fit_info.fit_param_names
    d.setdefault("priors", {n: [float(r.fit_info.all_params[n].low_lim),
                                float(r.fit_info.all_params[n].high_lim)]
                            for n in names})
    d["ln_like_max"] = float(np.max(r.logl))
    d["n_params"] = len(names)
    summ.write_text(json.dumps(d, indent=2))
    print("backfilled ->", summ)
