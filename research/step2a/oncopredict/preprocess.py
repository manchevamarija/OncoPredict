"""
Fold-specific preprocessing. Every parameter is estimated from the training rows passed to fit().

Blocks
  clin : age (standardised), sex (MALE=1), stage II/III/IV (ref I), grade G3/G4 (ref G1-2)
  tss  : one-hot TSS; levels with < min_n training patients pooled into 'other'; the largest training
         level is the reference (dropped). Unseen test levels map to 'other' (or the reference if no
         'other' level exists).
  img  : per-dimension standardisation, then PCA with k components (k=None: no PCA, 768-d).
"""
import numpy as np
from sklearn.decomposition import PCA

STAGES = ["II", "III", "IV"]
GRADES = ["G3", "G4"]


class Preprocessor:
    def __init__(self, blocks, k=None, min_tss=10, random_state=0):
        self.blocks = list(blocks)
        self.k = k
        self.min_tss = min_tss
        self.random_state = random_state

    def fit(self, df, emb):
        if "clin" in self.blocks:
            self.age_mu_ = float(df["age"].mean())
            self.age_sd_ = float(df["age"].std(ddof=0)) or 1.0
        if "tss" in self.blocks:
            vc = df["tss_code"].value_counts()
            keep = vc[vc >= self.min_tss].index.tolist()
            pooled = [x for x in vc.index if x not in keep]
            levels = keep + (["other"] if pooled else [])
            counts = {lv: (vc[lv] if lv != "other" else vc[pooled].sum()) for lv in levels}
            self.tss_ref_ = max(counts, key=lambda lv: (counts[lv], str(lv)))
            self.tss_levels_ = [lv for lv in levels if lv != self.tss_ref_]
            self.tss_keep_ = set(keep)
            self.tss_has_other_ = bool(pooled)
        if "img" in self.blocks:
            E = np.asarray(emb, float)
            self.emb_mu_ = E.mean(0)
            sd = E.std(0)
            self.emb_sd_ = np.where(sd > 0, sd, 1.0)
            Z = (E - self.emb_mu_) / self.emb_sd_
            if self.k is not None:
                self.pca_ = PCA(n_components=self.k, svd_solver="full", random_state=self.random_state).fit(Z)
        return self

    def _map_tss(self, codes):
        out = []
        for c in codes:
            if c in self.tss_keep_:
                out.append(c)
            elif self.tss_has_other_:
                out.append("other")
            else:
                out.append(self.tss_ref_)
        return np.array(out, dtype=object)

    def transform(self, df, emb, k=None):
        """k (optional, <= fitted k): keep only the first k principal components. With the full SVD
        solver the first k components of a k_max fit equal those of a k-component fit."""
        X, lab = self._transform(df, emb)
        if k is not None and "img" in self.blocks and self.k is not None and k < self.k:
            img = np.flatnonzero(lab == "img")
            keep = np.r_[np.flatnonzero(lab != "img"), img[:k]]
            X, lab = X[:, keep], lab[keep]
        return X, lab

    def _transform(self, df, emb):
        parts, labels = [], []
        if "clin" in self.blocks:
            age = ((df["age"].to_numpy(float) - self.age_mu_) / self.age_sd_)[:, None]
            sex = (df["sex"].to_numpy() == "MALE").astype(float)[:, None]
            st = np.column_stack([(df["stage_group"].to_numpy() == s).astype(float) for s in STAGES])
            gr = np.column_stack([(df["grade_model"].to_numpy() == g).astype(float) for g in GRADES])
            X = np.hstack([age, sex, st, gr])
            parts.append(X); labels += ["clin"] * X.shape[1]
        if "tss" in self.blocks and self.tss_levels_:
            m = self._map_tss(df["tss_code"].to_numpy())
            X = np.column_stack([(m == lv).astype(float) for lv in self.tss_levels_])
            parts.append(X); labels += ["tss"] * X.shape[1]
        if "img" in self.blocks:
            Z = (np.asarray(emb, float) - self.emb_mu_) / self.emb_sd_
            X = self.pca_.transform(Z) if self.k is not None else Z
            parts.append(X); labels += ["img"] * X.shape[1]
        return np.hstack(parts), np.array(labels)
