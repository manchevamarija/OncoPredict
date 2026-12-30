#!/usr/bin/env python3
"""
OncoPredict AI - Step 0: rebuild the input folder used by step0_audit.py from the original sources.

NOTE: this script was NOT run in the chat that produced Step 0 (that chat had no network access to
huggingface.co, api.gdc.cancer.gov or www.cbioportal.org from code). There the same files were fetched
in a browser and their SHA-256 recorded in manifest.json. Running this script on a machine with internet
should reproduce byte-identical files: it checks each against the expected SHA-256 below and stops on
any mismatch.

Usage:  python fetch_inputs.py --out inputs_step0
        python step0_audit.py --inputs inputs_step0 --out step0_tables
"""
import argparse
import hashlib
import json
import os
import urllib.parse
import urllib.request

TRACE_SHA = "956c631f932bf8901f43d31e43c7130a02b4b954"
HF = f"https://huggingface.co/datasets/IUCompPath/TRACE/resolve/{TRACE_SHA}/"
FILES = {  # name -> (url, sha256)
    "TCGA-CDR-SupplementalTableS1.xlsx": (
        "https://api.gdc.cancer.gov/data/1b5f413e-a8d1-4d10-92eb-7c4ae739ed81",
        "ea594c0fbb6731477c7ac511fab449ca9c38b0d42d269591ed9f5c4090e75a5a"),
    "trace/data/TCGA-LUAD/titan/20x/part-00000.parquet": (
        HF + "data/TCGA-LUAD/titan/20x/part-00000.parquet",
        "4266dfd7017fa9ff9759119f72f13514f105d50831f002191eb4d30c00ebfe87"),
    "trace/data/TCGA-BRCA/titan/20x/part-00000.parquet": (
        HF + "data/TCGA-BRCA/titan/20x/part-00000.parquet",
        "058640e4701496dc375cdbeebf0a5ffd670bc71301d19a8645bfb7c4c611aea1"),
    "trace/data/TCGA-KIRC/titan/20x/part-00000.parquet": (
        HF + "data/TCGA-KIRC/titan/20x/part-00000.parquet",
        "583abb0a393fd037e3ad160918020cc7292dc86beb334ba0b340c3efec19832d"),
    "trace/data/TCGA-HNSC/titan/20x/part-00000.parquet": (
        HF + "data/TCGA-HNSC/titan/20x/part-00000.parquet",
        "fe64b9b9ed00f36cffd747358efd9418ebeb8b12bb78ceb365343b8db0d0c852"),
    "trace/data/TCGA-BLCA/titan/20x/part-00000.parquet": (
        HF + "data/TCGA-BLCA/titan/20x/part-00000.parquet",
        "43035d4fa2be2300396da4e0afeb5923cfeffef2181d26c01e087e42f163425b"),
    "trace/data/TCGA-COAD/titan/20x/part-00000.parquet": (
        HF + "data/TCGA-COAD/titan/20x/part-00000.parquet",
        "c8851126036fc1eed5eb0e7c4e7f48581efce831bd653c5ff8c57148846878c1"),
}
CBIO_STUDIES = ["luad", "brca", "kirc", "hnsc", "blca", "coadread"]


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "oncopredict-step0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    man = {"trace_commit": TRACE_SHA, "files": []}
    for name, (url, sha) in FILES.items():
        data = get(url)
        h = hashlib.sha256(data).hexdigest()
        if h != sha:
            raise SystemExit(f"SHA-256 mismatch for {name}: {h}")
        path = os.path.join(a.out, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "wb").write(data)
        man["files"].append({"name": name, "url": url, "status": 200, "bytes": len(data), "sha256": h})
        print("ok", name)
    json.dump(man, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)

    # cBioPortal clinical data (public REST API). Values can change between cBioPortal releases,
    # so these JSON files are not checksum-pinned; keep the copies you analysed.
    os.makedirs(os.path.join(a.out, "cbio"), exist_ok=True)
    studies = [f"{s}_tcga_pan_can_atlas_2018" for s in CBIO_STUDIES]
    jobs = [(s, lvl) for s in studies for lvl in ("PATIENT", "SAMPLE")]
    jobs += [(f"{s}_tcga", "PATIENT") for s in CBIO_STUDIES]
    for sid, lvl in jobs:
        q = urllib.parse.urlencode({"clinicalDataType": lvl, "projection": "SUMMARY",
                                    "pageSize": 10000000, "pageNumber": 0})
        rows = json.loads(get(f"https://www.cbioportal.org/api/studies/{sid}/clinical-data?{q}"))
        json.dump(rows, open(os.path.join(a.out, "cbio", f"{sid}_{lvl}.json"), "w"))
        print("ok cbio", sid, lvl, len(rows))

    # GDC denominators used in step0_audit.GDC_DX (diagnostic slides per project)
    for p in ["LUAD", "BRCA", "KIRC", "HNSC", "BLCA", "COAD"]:
        filt = {"op": "and", "content": [
            {"op": "in", "content": {"field": "cases.project.project_id", "value": [f"TCGA-{p}"]}},
            {"op": "in", "content": {"field": "data_type", "value": ["Slide Image"]}},
            {"op": "in", "content": {"field": "experimental_strategy", "value": ["Diagnostic Slide"]}}]}
        q = urllib.parse.urlencode({"size": 5000, "fields": "file_id,cases.submitter_id",
                                    "filters": json.dumps(filt)})
        hits = json.loads(get(f"https://api.gdc.cancer.gov/files?{q}"))["data"]["hits"]
        print("GDC DX", p, "slides", len(hits), "cases", len({h["cases"][0]["submitter_id"] for h in hits}))


if __name__ == "__main__":
    main()
