"""
Swap evaluation with exact uniform C3/C4 sampling (protocol v3.2, post-E1 correction).

Identical to pipeline.swap_eval (v3.1) except that C3 and C4 derangements come from
exact_swaps.ExactDerangementSampler instead of controls.sample_mcmc. The random stream is used in the
same order as before: C1 (exact, rejection), C2 (exact, rejection), then C3, then C4. Hence for the same
rng seed, C1 and C2 draws are identical to the original run, which lets the corrected E0 verify an
identical reconstruction. dC_k = mean over the B derangements of (IBS_k - IBS_C0) (v3.1 formula).
"""
import math

import numpy as np

from . import controls as C
from .exact_swaps import ExactDerangementSampler
from .metrics import ibs
from .pipeline import predict_surv


def swap_eval_exact(pre, cox, df_te, emb_te, t_te, d_te, G, cfg, rng):
    grid = np.asarray(cfg["time_grid"], float)
    d_te_df = df_te.reset_index(drop=True)
    S = C.fixed_subset(C.compat(d_te_df, cfg["c4_rule"]))
    out = {"S_n": len(S), "S_events": int(d_te[S].sum()),
           "S_events_le_tau": int(((d_te[S] == 1) & (t_te[S] <= cfg["tau"])).sum())}
    if len(S) < 4:
        return out
    dS = d_te_df.iloc[S].reset_index(drop=True)
    eS, tS, dSv = emb_te[S], t_te[S], d_te[S]
    s0, _ = predict_surv(pre, cox, dS, eS, grid)
    out["IBS_C0"] = ibs(s0, tS, dSv, grid, G)
    B = cfg["swap_B"]
    blocks = [np.flatnonzero(dS["tss_code"].values == v) for v in dS["tss_code"].unique()]
    c3 = "C3_sex" if cfg["c4_rule"] == "C4_sex" else "C3"
    perms = {"C1": C.sample_C1(len(S), B, rng), "C2": C.sample_C2(blocks, len(S), B, rng)}
    for k, rule in [("C3", c3), ("C4", cfg["c4_rule"])]:
        smp = ExactDerangementSampler(dS, rule)
        perms[k] = smp.sample_many(B, rng)
        inf = smp.info()
        out[f"{k}_log10_admissible"] = math.log10(inf["admissible_count"])
        out[f"{k}_components"] = inf["n_components"]
        out[f"{k}_dp_states"] = inf["dp_states"]
        out[f"{k}_valid"] = bool(all(C.check_derangement(p, smp.A) for p in perms[k]))
    for k, P in perms.items():
        vals = []
        for p in P:
            sp, _ = predict_surv(pre, cox, dS, eS[p], grid)
            vals.append(ibs(sp, tS, dSv, grid, G))
        out[f"IBS_{k}"] = float(np.mean(vals))
        out[f"dC_{k}"] = float(np.mean(np.asarray(vals) - out["IBS_C0"]))
        out[f"{k}_distinct"] = len({tuple(p) for p in P})
    return out
