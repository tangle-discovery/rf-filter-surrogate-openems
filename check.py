"""Recompute the results from the archived simulations and the shipped weights.

python3 unpack.py first, and compile surrogate/predict. Then: python3 check.py
"""
import json,statistics,subprocess,tempfile
from pathlib import Path
import numpy as np
from unpack import ROOT,digest,read_index

RUNS=ROOT/'runs'
def load(p):return json.loads(Path(p).read_bytes())
def db(sp):return np.array([20*np.log10(np.maximum(1e-4,np.hypot(sp[k+'_re'],sp[k+'_im']))) for k in ('s11','s21')])

def raster(run):
    # Metal cells column by column, so that equal shapes drawn with other rectangles count as equal.
    s=load(RUNS/run/'spec.json');nx,ny=[round(s['board'][k]/.15) for k in ('L_mm','W_mm')];cols=[0]*nx
    for r in load(RUNS/run/'layout.json')['rects']:
        x,y,z,w=(round(v/.15) for v in r)
        for i in range(x,z):cols[i]|=(1<<w)-(1<<y)
    return digest(str((ny,cols)).encode())

def predict(run,tmp):
    subprocess.run([ROOT/'surrogate/predict',RUNS/run/'spec.json',RUNS/run/'layout.json',tmp,ROOT/'surrogate/weights.bin'],check=True)
    return load(tmp)

def margins(spec,sp):
    # Return loss, insertion loss, stopband rejection; in dB, below zero means the limit is missed.
    f=np.array(sp['f_hz']);a,b=[np.hypot(sp[k+'_re'],sp[k+'_im']) for k in ('s11','s21')];m=spec['limits'];p=m['passband']
    band=lambda x:(f>=x['f1_hz']-1e-3)&(f<=x['f2_hz']+1e-3)
    loss=lambda x:-20*np.log10(np.maximum(1e-12,x))
    out=[loss(a[band(p)]).min()-p['rl_min_db'],p['il_max_db']-loss(b[band(p)]).max()]
    out+=[loss(b[band(s)]).min()-s['rej_min_db'] for s in m['stopbands']]
    return [float(v) for v in out]+[float(m['passivity_max']-max(a*a+b*b))]

def main():
    rows=read_index();kind={r['id']:r['structure'] for r in rows}
    held=sorted(r['id'] for r in rows if r['split']=='val');shapes={raster(i) for i in held}
    assert len(held)==len(shapes)==10
    assert not any(raster(r['id']) in shapes for r in rows if r['split'] not in ('val','adversarial'))
    print('ten held-out layouts, none of them among the other',sum(r['split'] not in ('val','adversarial') for r in rows),'simulations')
    full=[r['id'] for r in rows if r['split'] in ('dev','cal')]
    point=load(ROOT/'results/by_simulations.json')['points'][-1];assert point['weightsSha256']==digest((ROOT/'surrogate/weights.bin').read_bytes())
    table=[]
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)/'out.json'
        for i in held:
            true=db(load(RUNS/i/'sparams.json'));e=np.abs(db(predict(i,tmp))-true)
            # Simple comparison: the average full-mesh spectrum of the same filter type.
            mean=np.mean([db(load(RUNS/j/'sparams.json')) for j in full if kind[j]==kind[i]],axis=0);b=np.abs(mean-true)
            assert abs(e.max()-point['byId'][i])<1e-6
            table.append((e.max(),np.median(e),b.max(),np.median(b)))
            print(f"{i} {kind[i]:8} worst error {e.max():6.2f} dB in {'S11' if e[0].max()>e[1].max() else 'S21'}, typical {np.median(e):5.2f} dB; average spectrum: worst {b.max():6.2f}, typical {np.median(b):5.2f}")
        m=np.median(table,axis=0);print(f'median of ten: surrogate worst {m[0]:.2f}, typical {m[1]:.2f}; average spectrum worst {m[2]:.2f}, typical {m[3]:.2f}')
        print('surrogate typical error is lower on',sum(t[1]<t[3] for t in table),'of ten')
        for d in load(ROOT/'results/false_passes.json'):
            spec=load(RUNS/d['id']/'spec.json');p=margins(spec,predict(d['id'],tmp));a=margins(spec,load(RUNS/d['id']/'sparams.json'))
            assert min(p)>=0>min(a) and np.allclose(p,d['predictedMargins'],atol=1e-6) and np.allclose(a,d['actualMargins'],atol=1e-6)
            print(f"{d['id']}: predicted to meet every limit; the solver finds {spec['limits']['passband']['il_max_db']-a[1]:.2f} dB insertion loss where {spec['limits']['passband']['il_max_db']} is allowed")
    print('CHECKED')

if __name__=='__main__':main()
