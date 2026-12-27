"""Fit the surrogate again from the archived simulations.

python3 unpack.py first, and compile surrogate/predict. Then:
OPENBLAS_NUM_THREADS=1 python3 fit.py     writes refit/
"""
import argparse,hashlib,json,struct,subprocess,time,tempfile
import numpy as np
from pathlib import Path

def dump(p,data):
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')

def hashfile(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def decibels(sp):
    return np.array([20*np.log10(np.maximum(1e-4,np.hypot(sp[a+'_re'],sp[a+'_im']))) for a in ['s11','s21']])

def data(exe,rows,runs):
    buf=bytearray();y=[]
    for r in rows:
        d=runs/r['id']
        for key in ('spec','layout','sparams'):
            raw=(d/(key+'.json')).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==r[key], (r['id'],key)
            if key=='sparams': y.append(decibels(json.loads(raw)).ravel())
            else: buf.extend((b'[' if key=='spec' else b',')+raw.replace(b'\n',b' '))
        buf.extend(b']\n')
    out=subprocess.run([str(exe),'--features'],input=buf,capture_output=True,check=True).stdout
    x=np.frombuffer(out,dtype='<f8').reshape(len(rows),80)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    return x,np.array(y)

def rbf(x,c,fine=False):
    d=np.maximum(0,(x*x).sum(1)[:,None]+(c*c).sum(1)[None,:]-2*x@c.T)
    return (.62*np.exp(-.8*d)+.38*np.exp(-.045*d)) if fine else np.exp(-.48*d)

def dictionary(x,n):
    # Seed the centers with k-means++ on modal features. No labels or evaluation rows here.
    rng=np.random.default_rng(43871)
    ix=[rng.integers(len(x))]; w=np.full(len(x),np.inf)
    while len(ix)<n:
        w=np.minimum(w,((x-x[ix[-1]])**2).sum(1))
        ix.append(rng.choice(len(x),p=w/w.sum()))
    return x[ix]

def model(x,y,c,fx,fy):
    a=rbf(x,c); mean=a.mean(0); a-=mean
    w=np.linalg.solve(a.T@a+.035*np.eye(len(c)),a.T@(y-y.mean(0)))
    bias=y.mean(0)-mean@w
    cw=(bias,c,w)
    residual=fy-coarse(cw,fx)
    # Learn the cross-mesh correction around each full-mesh center. No seed keys.
    offset=residual.mean(0)
    fw=np.linalg.solve(rbf(fx,fx,True)+.0003*np.eye(len(fx)),residual-offset)
    return cw,(offset,fx,fw)

def coarse(cw,x):
    b,c,w=cw; vals=(b+rbf(x,c)@w).reshape(-1,101)
    return np.array([np.interp(np.arange(801)/8,np.arange(101),r) for r in vals]).reshape(len(x),-1)

def export(path,m):
    with path.open('wb') as out:
        out.write(struct.pack('<III',0x52465331,len(m[0][1]),len(m[1][1])))
        for b,c,w in m:
            out.write(b.astype('<f4').tobytes())
            out.write(np.column_stack([c,w]).astype('<f4').tobytes())
    return (path.stat().st_size-12)//4

def score(exe,path,runs,rows,truth,repeat=1):
    err=[];dur=[]
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)/'sp.json'
        for r,t in zip(rows,truth):
            d=runs/r['id']
            for _ in range(repeat):
                start=time.monotonic_ns()
                subprocess.run([str(exe),str(d/'spec.json'),str(d/'layout.json'),str(tmp),str(path)],check=True)
                dur.append((time.monotonic_ns()-start)*1e-6)
            pred=json.loads(tmp.read_bytes())
            ref=json.loads((d/'sparams.json').read_bytes())
            assert np.allclose(pred['f_hz'],ref['f_hz'],atol=.001,rtol=1e-14)
            dif=np.abs(decibels(pred).ravel()-t)
            err.append(float(dif.max()))
    return dict(medianDb=float(np.median(err)),p95Db=float(np.percentile(err,95)),byId=dict(zip([r['id'] for r in rows],err))),dur

def buckets(rows):
    # Screens were scored on the same geometry as fixed reruns. Prefer the fixed label.
    fine={};val=[];small=[]
    for r in sorted(rows,key=lambda t:t['id']):
        if r['split']=='train': small.append(r)
        elif r['split']=='val': val.append(r)
        elif r['split'] in ('dev-screen','dev','cal'): fine[r['layoutCells']]=r
    held={r['layoutCells'] for r in val}
    assert not held.intersection(r['layoutCells'] for r in small+list(fine.values()))
    return small,list(fine.values()),val

def plateau(points):
    imp=[1-b['medianDb']/a['medianDb'] for a,b in zip(points,points[1:])]
    return dict(relativeMedianImprovements=imp,belowTenPercent=[i+1 for i,x in enumerate(imp) if x<.1],
                convention='Indices are zero-based endpoints of intervals with less than 10% improvement including regressions. No extrapolation.')

def train(root,runs,out):
    exe=root/'surrogate/predict';out.mkdir(exist_ok=True,parents=True)
    rows=[json.loads(l) for l in (root/'data/index.jsonl').read_text().splitlines()]
    rows=[r for r in rows if r['split']!='adversarial']
    assert len(set(r['id'] for r in rows))==len(rows)<=10000
    small,fine,val=buckets(rows)
    print(len(rows),'calls;',len(small),'coarse,',len(fine),'calibration,',len(val),'validation')
    x,y=data(exe,small,runs); fx,fy=data(exe,fine,runs); vx,vy=data(exe,val,runs)
    print('max response',y.max(), 'minimum',y.min(),flush=True)
    sizes=[32,128,512]
    counts=[1000,2000,5000,10000]
    assert len(val)==10 and len(rows)==10000
    assert all(r['index']==i for i,r in enumerate(small))
    # Count all simulator calls, including validation and screening as a fixed charge.
    overhead=len(rows)-len(small)
    data_points=[];params=[]; cp=out/'weights.bin';exact=[]
    for budget in counts:
        if budget<counts[-1]:
            mfit=budget-len(fine)
            basis=dictionary(x[:mfit],sizes[-1])
            par=export(cp,model(x[:mfit],y[:mfit],basis,fx,fy))
            sc,_=score(exe,cp,runs,val,vy)
            exact.append(dict(fitted=budget,sims=mfit+overhead,parameters=par,**sc))
        n=budget-overhead
        centers=dictionary(x[:n],sizes[-1])
        for k in (sizes if budget==counts[-1] else sizes[-1:]):
            m=model(x[:n],y[:n],centers[:k],fx,fy)
            par=export(cp,m)
            scores,latency=score(exe,cp,runs,val,vy,5 if k==sizes[-1] else 1)
            point=dict(sims=budget,fitted=n+len(fine),parameters=par,coarseCenters=k,weightsSha256=hashfile(cp),**scores)
            print(point,flush=True)
            if k==sizes[-1]:data_points.append(point)
            if budget==counts[-1]:params.append(point)
    coarse_only=np.abs(np.clip(coarse(m[0],vx),-80,1)-vy).max(1)
    dev,dt=score(exe,cp,runs,fine,fy)
    dump(out/'by_simulations.json',dict(points=data_points,supplementaryExactFitCounts=exact,
        countDefinition='sims includes fixed screens and validation calls. fitted counts distinct labels used by the regression.',**plateau(data_points)))
    dump(out/'by_size.json',dict(points=params,**plateau(params)))
    dump(out/'diagnostic.json',dict(trainFull=[r['id'] for r in fine],heldOut=[r['id'] for r in val],
        trainError=dev,coarseOnlyBandMax=coarse_only.tolist(),nativeMs=latency,medianNativeMs=float(np.median(latency))))
    return data_points

if __name__=='__main__':
    here=Path(__file__).resolve().parent
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=here/'refit')
    train(here,here/'runs',ap.parse_args().out)
