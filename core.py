from pathlib import Path
import csv
import importlib
import importlib.util
import subprocess
import sys
from getpass import getpass
from unittest.mock import patch

_REV = "dac6773d9961cfc75503440676ff157a2c6e8d2e"
_REPO = "MahmoodLab/TITAN"
_MANIFEST = "CPTAC_TUMOR_SLIDE_MANIFEST.csv"
_BACKUP = "oncopredict_2b_20261220_143130"
_BASE = Path("/content/drive/MyDrive/OncoPredict_Backups")
_LOCAL = Path("/content/oncopredict_2b")

from pathlib import Path
import csv, json, os, re, time, hashlib, tempfile, sys
import numpy as np

SCHEMA = "STEP2B-20x-512-hsv20-245-close5-f50-v1"
FIELDS = ["PatientID","SeriesInstanceUID","crdc_series_uuid","instanceCount"]

def check(ok, message):
    if not ok:
        raise ValueError(message)

def vector(a):
    a = np.asarray(a)
    check(a.shape in [(1,768),(768,)] and a.dtype.kind == "f" and
          np.isfinite(a).all() and np.linalg.norm(a)>0, "Invalid TITAN vector")
    return a.reshape(1,768).astype(np.float32)

def _load():
    import torch
    import transformers
    import huggingface_hub as hub
    from transformers import AutoModel, PreTrainedModel, PreTrainedTokenizerFast
    from contextlib import ExitStack
    print("Transformers", transformers.__version__, "| PyTorch", torch.__version__)
    token = hub.get_token() or getpass("Hugging Face READ token for TITAN (hidden): ").strip()
    if not token:
        raise RuntimeError("TITAN requires an authorized Hugging Face account.")
    # TITAN's nested tokenizer and CONCH downloads otherwise default to main.
    get_file = hub.hf_hub_download
    get_tokenizer = PreTrainedTokenizerFast.from_pretrained

    def pin(fn):
        def wrapped(*args, **kwargs):
            name = args[0] if args else kwargs.get("repo_id", kwargs.get("pretrained_model_name_or_path"))
            if name == _REPO:
                kwargs.update(revision=_REV, token=token)
            return fn(*args, **kwargs)
        return wrapped

    with ExitStack() as scope:
        if transformers.__version__.startswith("5.") and not hasattr(PreTrainedModel, "all_tied_weights_keys"):
            scope.enter_context(patch.object(PreTrainedModel,"all_tied_weights_keys",{},create=True))
        scope.enter_context(patch.object(PreTrainedTokenizerFast,"from_pretrained",staticmethod(pin(get_tokenizer))))
        titan = AutoModel.from_pretrained(_REPO, revision=_REV, code_revision=_REV,
                                          trust_remote_code=True, token=token).eval().cpu()
        with patch.object(hub,"hf_hub_download",pin(get_file)):
            encoder, transform = titan.return_conch()
        encoder = encoder.eval().cpu()
    return titan, encoder, transform

def grid(rgb,W,H):
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    mask=((hsv[:,:,1]>20)&(hsv[:,:,2]<245)).astype(np.uint8)
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    h,w=mask.shape
    xy=[]
    for y in range(0,H-511,512):
        y0=int(y/H*h)
        y1=max(y0+1,int((y+512)/H*h))
        for x in range(0,W-511,512):
            x0=int(x/W*w)
            x1=max(x0+1,int((x+512)/W*w))
            if mask[y0:y1,x0:x1].mean()>=0.50:
                xy.append((x,y))
    check(len(xy)>0,"No tissue patches")
    return np.array(xy,dtype=np.int64)

def inspect_files(tmp,row):
    high,thumb=[],[]
    seen=set()
    for p in sorted(tmp.glob("*.dcm")):
        ds=pydicom.dcmread(p,stop_before_pixels=True)
        check(str(ds.PatientID)==row["PatientID"] and str(ds.SeriesInstanceUID)==row["SeriesInstanceUID"]
              and ds.Modality=="SM" and str(ds.SeriesDescription).strip().lower()=="he tumor",
              "Wrong patient, series or tissue description")
        check(ds.SOPInstanceUID not in seen,"Repeated SOP UID")
        seen.add(ds.SOPInstanceUID)
        kind=list(ds.ImageType)[2:4]
        if kind==["VOLUME","NONE"]:
            high.append((p,ds))
        if kind and kind[0]=="THUMBNAIL":
            thumb.append(p)
    check(len(seen)==int(row["instanceCount"]) and len(high)==len(thumb)==1,"Ambiguous WSI or thumbnail")
    p,d=high[0]
    W,H=int(d.TotalPixelMatrixColumns),int(d.TotalPixelMatrixRows)
    tw,th=int(d.Columns),int(d.Rows)
    check(getattr(d,"DimensionOrganizationType","")=="TILED_FULL" and
          int(d.NumberOfFrames)==((W+tw-1)//tw)*((H+th-1)//th) and
          int(d.SamplesPerPixel)==3 and int(d.BitsAllocated)==8,"Unexpected geometry or channels")
    # Fixed 512 px only at approximately 20x. Flag other scales for separate review.
    mpp=np.asarray(d.SharedFunctionalGroupsSequence[0].PixelMeasuresSequence[0].PixelSpacing,float)*1000
    check(mpp.shape==(2,) and np.all((mpp>=0.45)&(mpp<=0.55)) and abs(mpp[0]-mpp[1])<0.005,
          "Review pixel spacing (um) "+str(mpp))
    im=pydicom.dcmread(thumb[0]).pixel_array
    if im.ndim==4 and im.shape[0]==1:
        im=im[0]
    check(im.ndim==3 and im.shape[-1]==3 and im.dtype==np.uint8,"Bad thumbnail")
    check(abs((im.shape[1]/im.shape[0])/(W/H)-1)<0.02,"Thumbnail aspect mismatch")
    xy=grid(im,W,H)
    return p,xy,dict(W=W,H=H,tw=tw,th=th,mpp=mpp.tolist(),n=len(xy),sop=str(d.SOPInstanceUID))

def patches(path,xy,info):
    # One pass in native frame order. Retain at most one patch row and overlapping tiles.
    from itertools import groupby
    tw,th=info["tw"],info["th"]
    nx=(info["W"]+tw-1)//tw
    cache={}
    frames=iter_pixels(str(path))
    stream=enumerate(frames)
    cursor=-1
    try:
        for y,group in groupby(xy,key=lambda a:int(a[1])):
            xs=[int(t[0]) for t in group]
            low,high=y//th,(y+511)//th
            cache={k:v for k,v in cache.items() if k//nx>=low}
            until=(high+1)*nx-1
            while cursor<until:
                item=next(stream,None)
                check(item is not None,"Truncated tile stream")
                cursor,tile=item
                if cursor//nx>=low:
                    check(tile.shape==(th,tw,3) and tile.dtype==np.uint8,"Unexpected DICOM tile")
                    cache[cursor]=tile
            for x in xs:
                img=np.empty((512,512,3),np.uint8)
                for ty in range(low,high+1):
                    for tx in range(x//tw,(x+511)//tw+1):
                        left,top=tx*tw,ty*th
                        x0,x1=max(left,x),min(x+512,left+tw)
                        y0,y1=max(top,y),min(y+512,top+th)
                        img[y0-y:y1-y,x0-x:x1-x]=cache[ty*nx+tx][y0-top:y1-top,x0-left:x1-left]
                yield img
    finally:
        frames.close()

from itertools import islice

def compare(a,b):
    a,b=[np.asarray(t,dtype=np.float64).reshape(-1,768) for t in (a,b)]
    check(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),"Invalid comparison")
    na,nb=np.linalg.norm(a,axis=1),np.linalg.norm(b,axis=1)
    check(min(na.min(),nb.min())>0,"Zero output")
    return {"min_cos":float(((a*b).sum(1)/(na*nb)).min()),
            "max_rel_l2":float((np.linalg.norm(a-b,axis=1)/nb).max()),
            "max_abs":float(np.abs(a-b).max())}

def encode(images):
    x=torch.stack([transform(Image.fromarray(im)) for im in images])
    check(tuple(x.shape[1:])==(3,448,448),"Unexpected CONCH transform")
    with torch.inference_mode():
        a=conch(x.to(device)).float().cpu().numpy()
    check(a.shape==(len(images),768) and np.isfinite(a).all() and
          np.all(np.linalg.norm(a,axis=1)>0),"Invalid CONCH features")
    return a

def aggregate(feat,xy):
    check(feat.shape==(len(xy),768) and len(np.unique(xy,axis=0))==len(xy),"Invalid grid")
    with torch.inference_mode():
        v=titan.encode_slide_from_patch_features(torch.from_numpy(feat).float()[None].to(device),
                torch.from_numpy(xy).long()[None].to(device),512)
        return vector(v.float().cpu().numpy())

