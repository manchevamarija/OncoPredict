"""
E4 feature-block ablation (protocol v2 B1 H3 / B10 E4: "without grade / without stage / without both",
M1' vs M3'). The frozen preprocess.py and pipeline.py are not edited: an ablated Preprocessor subclass drops
the named columns of the clinical block after the frozen transform, and the E4 runner points
pipeline.Preprocessor at it inside its own process only (see use_ablation). With no dropped block the
subclass is identical to the frozen Preprocessor (tested).

Clinical block order in preprocess.Preprocessor._transform: age, sex, stage II, stage III, stage IV, G3, G4.
"""
import numpy as np

from . import pipeline as P
from .preprocess import Preprocessor

CLIN_COLS = ["age", "sex", "stage_II", "stage_III", "stage_IV", "grade_G3", "grade_G4"]
BLOCKS = {"stage": ["stage_II", "stage_III", "stage_IV"], "grade": ["grade_G3", "grade_G4"]}
ABLATIONS = {"no_grade": ("grade",), "no_stage": ("stage",), "no_stage_grade": ("stage", "grade"), "full": ()}


def make_preprocessor(drop):
    drop_cols = [c for b in drop for c in BLOCKS[b]]
    keep_clin = np.array([c not in drop_cols for c in CLIN_COLS])

    class AblatedPreprocessor(Preprocessor):
        dropped = tuple(drop)

        def _transform(self, df, emb):
            X, lab = super()._transform(df, emb)
            if "clin" not in self.blocks or not drop_cols:
                return X, lab
            clin = np.flatnonzero(lab == "clin")
            assert len(clin) == len(CLIN_COLS)
            keep = np.ones(len(lab), bool)
            keep[clin[~keep_clin]] = False
            return X[:, keep], lab[keep]

    return AblatedPreprocessor


class use_ablation:
    """Context manager: pipeline uses the ablated preprocessor inside the block, the frozen one after it."""

    def __init__(self, name):
        self.cls = make_preprocessor(ABLATIONS[name])

    def __enter__(self):
        self._orig = P.Preprocessor
        P.Preprocessor = self.cls
        return self.cls

    def __exit__(self, *exc):
        P.Preprocessor = self._orig
        return False
