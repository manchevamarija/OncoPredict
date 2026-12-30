import io, tempfile, webbrowser, os, gc, threading
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
import numpy as np
os.environ['USE_TF']='0'
host='127.0.0.1:8765'
base=Path(__file__).resolve().parent

def extract(folder):
    import core as m, torch, pydicom, cv2
    from PIL import Image
    from pydicom.pixels import iter_pixels
    m.torch,m.pydicom,m.cv2,m.Image,m.iter_pixels=torch,pydicom,cv2,Image,iter_pixels
    svs=list(folder.glob('*.svs'))
    if svs:
        import openslide
        slide=openslide.OpenSlide(str(svs[0]))
        try:
            W,H=slide.dimensions
            mx=slide.properties.get('openslide.mpp-x')
            my=slide.properties.get('openslide.mpp-y')
            m.check(mx is not None and my is not None, 'SVS missing microns-per-pixel metadata')
            mpp=np.array([float(mx),float(my)])
            m.check(np.isfinite(mpp).all() and np.all((mpp>=.20)&(mpp<=.55)) and abs(mpp[0]-mpp[1])<.005,
                    'SVS spacing outside supported range or anisotropic: '+str(mpp))
            # All TITAN coordinates are on a virtual 20x (~0.5 um/px) canvas.
            # Native 40x images are read at the corresponding physical scale.
            target_mpp=0.5
            W20=int(round(W*mpp[0]/target_mpp))
            H20=int(round(H*mpp[1]/target_mpp))
            m.check(W20>=512 and H20>=512, 'SVS too small at 20x')
            thumb=np.asarray(slide.get_thumbnail((2048,2048)).convert('RGB'))
            xy=m.grid(thumb,W20,H20)
            print('SVS native',W,H,'mpp',mpp,'20x canvas',W20,H20,flush=True)
        finally:
            slide.close()
        path,info=svs[0],dict(W=W20,H=H20,format='svs',mpp=mpp.tolist(),target_mpp=target_mpp,n=len(xy))
    else:
        files=list(folder.glob('*.dcm'))
        ds=pydicom.dcmread(files[0],stop_before_pixels=True)
        row=dict(PatientID=str(ds.PatientID),SeriesInstanceUID=str(ds.SeriesInstanceUID),instanceCount=len(files))
        path,xy,info=m.inspect_files(folder,row)
    m.check(len(xy)<=12000,'Too many patches')
    print('Selected patches',len(xy),flush=True)
    if not hasattr(m,'transform'):
        print('Loading TITAN and CONCH. Check the terminal for a token prompt.',flush=True)
        m.titan,m.conch,m.transform=m._load()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    def run(model,fn):
        try:
            m.device=device
            model.to(device)
            return fn()
        except torch.cuda.OutOfMemoryError:
            print('GPU memory full. Retrying stage on CPU.')
        finally:
            model.cpu()
            gc.collect()
            if torch.cuda.is_available():torch.cuda.empty_cache()
        m.device='cpu'
        return fn()
    def features():
        out=np.empty((len(xy),768),np.float32)
        for i,im in enumerate(svs_patches(path,xy,info) if info.get("format")=="svs" else m.patches(path,xy,info)):
            out[i]=m.encode([im])[0]
            if i%32==0 or i+1==len(xy):print('CONCH',i+1,'/',len(xy),flush=True)
        return out
    f=run(m.conch,features)
    print('TITAN',flush=True)
    v=run(m.titan,lambda:m.aggregate(f,xy))
    buf=io.BytesIO()
    np.save(buf,v,allow_pickle=False)
    return buf.getvalue()

def svs_patches(path,xy,info):
    import openslide
    from PIL import Image
    slide=openslide.OpenSlide(str(path))
    try:
        mx,my=info['mpp']
        target=info['target_mpp']
        sx,sy=target/mx,target/my
        native_w,native_h=slide.dimensions
        for x,y in xy:
            # OpenSlide read_region coordinates are ALWAYS level-0 coordinates.
            left=int(round(int(x)*sx))
            top=int(round(int(y)*sy))
            width=int(round(512*sx))
            height=int(round(512*sy))
            if left+width>native_w or top+height>native_h:
                raise ValueError('SVS patch exceeds native slide dimensions')
            level=slide.get_best_level_for_downsample((sx+sy)/2)
            down=float(slide.level_downsamples[level])
            rw=max(1,int(round(width/down)))
            rh=max(1,int(round(height/down)))
            im=slide.read_region((left,top),level,(rw,rh)).convert('RGB')
            if im.size!=(512,512):
                im=im.resize((512,512),Image.Resampling.BILINEAR)
            yield np.asarray(im)
    finally:
        slide.close()

class Handler(BaseHTTPRequestHandler):
    def reply(self,data,code=200,mime='text/plain; charset=utf-8'):
        self.send_response(code)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Frame-Options','DENY')
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        if self.path!='/' or self.headers.get('Host')!=host:return self.reply(b'Missing',404)
        self.reply((base/'index.html').read_bytes(),200,'text/html; charset=utf-8')
    def do_POST(self):
        if self.path!='/extract' or self.headers.get('Host')!=host or self.headers.get('Origin')!='http://'+host:return self.reply(b'Forbidden',403)
        try:
            sizes=list(map(int,self.headers['X-Sizes'].split(',')))
            kind=self.headers.get('X-Format','dicom')
            if kind not in ('dicom','svs'):raise ValueError('Unsupported format')
            if not 1<=len(sizes)<=(1 if kind=='svs' else 128) or min(sizes)<1 or sum(sizes)>4*1024**3 or sum(sizes)!=int(self.headers['Content-Length']):raise ValueError('Size limit 4 GiB')
            with tempfile.TemporaryDirectory() as d:
                for i,n in enumerate(sizes):
                    with (Path(d)/f"{i}.{'svs' if kind=='svs' else 'dcm'}").open('wb') as f:
                        while n:
                            chunk=self.rfile.read(min(n,1048576))
                            if not chunk:raise EOFError()
                            f.write(chunk)
                            n-=len(chunk)
                data=extract(Path(d))
        except Exception as e:
            print(type(e).__name__,str(e)[:250],flush=True)
            return self.reply((type(e).__name__+' · Провери ја серијата и пораката во терминалот.').encode(),422)
        self.reply(data,200,'application/octet-stream')

if __name__=='__main__':
    import torch
    device='cpu'
    try:
        if torch.cuda.is_available() and os.getenv('ONCO_CPU')!='1':
            a=torch.ones((64,64),device='cuda')
            if (a@a)[0,0].item()==64:
                device='cuda'
                print(torch.cuda.get_device_name(),torch.version.cuda)
            del a
    except RuntimeError as e:print(e)
    with HTTPServer(('127.0.0.1',8765),Handler) as server:
        print('Device:',device,'http://'+host)
        threading.Timer(1,webbrowser.open,args=['http://'+host]).start()
        server.serve_forever()
