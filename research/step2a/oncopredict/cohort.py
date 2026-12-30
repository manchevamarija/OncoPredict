"""Load the frozen Step 0 KIRC cohort (manifest) and its patient-level TITAN embeddings."""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def load_cohort(manifest_csv, trace_parquet):
    m = pd.read_csv(manifest_csv, index_col=0, dtype={"tss_code": str})
    f = m[m["included"]].copy()
    tab = pq.read_table(trace_parquet)
    meta = tab.drop_columns(["coords", "embeddings"]).to_pandas()
    vecs = tab.column("embeddings").to_pylist()
    meta["emb"] = [np.asarray(v[0], np.float32) for v in vecs]
    sid = meta["slide_id"].str.split(".").str[0]
    meta["patient"] = sid.str[:12]
    meta = meta[(sid.str[13:15] == "01") & sid.str.contains("-DX")]
    emb = meta.groupby("patient")["emb"].apply(lambda s: np.mean(np.stack(s.values), 0))
    E = np.stack(emb.reindex(f.index).values)
    return f, E


def landmark(df, t, d, L):
    """Landmark at L days: keep patients still event-free and uncensored at L; restart the clock at L."""
    keep = np.asarray(t, float) > L
    return df[keep], np.asarray(t, float)[keep] - L, np.asarray(d, int)[keep], keep
