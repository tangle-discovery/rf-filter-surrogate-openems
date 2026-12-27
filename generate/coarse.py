"""Draw and simulate the coarse training filters. See DATA.md for the setup.

python3 generate/coarse.py --check        draw all 9,969 again and compare with data/index.jsonl; no solver
python3 generate/coarse.py 0 9969 1       simulate them into sims/; needs openEMS
"""
import sys,random,time,json,functools,shutil,hashlib
import numpy as np
from engine import ROOT, gen, sim, reference, STORE, save, record, geometry

@functools.lru_cache(None)
def template(b,k,n,r,q):
    sub=(gen.BPF_SUBSTRATES if b else gen.LPF_SUBSTRATES)[k]
    j=dict(kind='bandpass' if b else 'lowpass',order=n,ripple_db=r,substrate=sub,feed_stub_cells=10,min_width_mm=.3)
    if b:
        j.update(fbw=q,f0_hz=6.e9)
    else:
        j.update(fc_hz=6.e9,z_low=q,z_high=reference.ms_line(.3,sub['h_mm'],sub['er'])[0])
    ref=getattr(reference,j['kind'])(j,.15)
    return j,ref

def sample(i):
    rng=random.Random(f'modes-v1-{i}')
    b=i%2
    c=rng.choice
    if b:
        j0,ref=template(b,c(range(4)),c([3,3,4]),c([.1,.25,.5]),c([.065,.075,.08,.085,.09,.095,.10,.11,.12]))
    else:
        j0,ref=template(b,c(range(3)),c([5,7,7,9]),c([.05,.1,.2]),c([18.,22.,25.]))
    sub=j0['substrate']
    fq=rng.uniform(*sub['f0_ghz' if b else 'fc_ghz'])
    j=j0.copy(); j['f0_hz' if b else 'fc_hz']=fq*1e9
    g=.15; y=0; stub=c([10,17,23]); x=stub
    w=ref['W50']; rects=[(0,-((w+1)//2),x,w//2)]
    jitter=c([0,0,0,1,2,3])
    for a in ref['secs']:
        l=max(3,round(a['l']*6/fq/g)+rng.randint(-jitter,jitter))
        wd=max(2,a['W']+rng.randint(-1,1)*(jitter>1 and a['W']>2))
        rects.append((x,y-(wd+1)//2,x+l,y+wd//2))
        if b:
            y+=wd+max(2,a['S']+rng.randint(-1,1)*(jitter>0))
            rects.append((x,y-(wd+1)//2,x+l,y+wd//2))
        x+=l
    rects.append((x,y-(w+1)//2,x+stub,y+w//2))
    dy=rng.randint(4,14)-min(t[1] for t in rects)
    rects=[(a,v+dy,b_,z+dy) for a,v,b_,z in rects]
    placed=dict(nx=x+stub,ny=max(t[3] for t in rects)+rng.randint(4,14),p1=rects[0][1::2],p2=rects[-1][1::2])
    s=gen.build_spec(100,'custom',j,placed); del s['seed'];s['id']=f'coarse-{i}'
    s['sim'].update(n_freq=101,feed_mm=15.0,feed_shift_mm=9.,meas_before_board_mm=3.,sub_cells=1,air_mm=4.5,
                    threads=1,max_timesteps=2050 if b else 1250,end_criteria=0.,mesh_policy='compact1')
    return s,geometry(rects)

def subdiv(seq,m):
    coords=sorted(set(seq)); points=[coords[0]]
    for x in coords[1:]:
        d=x-points[-1]; n=max(1,round(d/m))
        points.extend([points[-1]+k*d/n for k in range(1,n+1)])
    return np.round(points,6)

def mesh(spec,layout):
    rects=layout['rects']; s=spec['sim']; L,W=spec['board'].values(); h=spec['substrate']['h_mm']
    x=subdiv([v for r in rects for v in r[::2]],1.1)
    feeds=np.arange(1,21)*.75
    # Preserve the gaps. Cluster small steps on neighbouring conductors to avoid an extreme CFL penalty.
    edges=sorted(set(round(v/.15) for r in rects for v in r[1::2]))
    keep=[]
    for e in edges:
        if not keep or e>=keep[-1]+2: keep.append(e)
    y=subdiv([-3.]+[.15*e for e in keep]+[W+3.],1.3)
    return dict(x=np.round(np.r_[-feeds[::-1],x,L+feeds],6),y=y,z=np.array([0,h,h+1,h+2.5,h+4.5]))

def run(i):
    p=STORE/f'c{i:05}'
    if (p/'record.json').exists(): return
    spec,layout=sample(i)
    p.mkdir(parents=True,exist_ok=True)
    save(p/'layout.json',layout);save(p/'spec.json',spec)
    lay=sim.load_layout(spec,p)
    old=sim.mesh_lines
    sim.mesh_lines=lambda s:mesh(s,layout)
    t=time.monotonic()
    try: sp=sim.simulate(spec,lay,p,threads=1)
    finally: sim.mesh_lines=old
    wall=time.monotonic()-t
    save(p/'sparams.json',sp)
    record(p,'train',spec['kind'],wall,dict(index=i,fidelity='compact1'))
    shutil.rmtree(p/'openems')
    if i<10 or i%100==0:
        print('bench',i,round(wall,4),sp['stats'],max(sim.db(sp['s21_re'],sp['s21_im'])),flush=True)

def check():
    rows=[r for r in map(json.loads,(ROOT/'data/index.jsonl').read_text().splitlines()) if r['split']=='train']
    for r in rows:
        for key,data in zip(('spec','layout'),sample(r['index'])):
            assert hashlib.sha256(json.dumps(data,separators=(',',':')).encode()).hexdigest()==r[key],(r['id'],key)
    print('drew',len(rows),'filters again; all specs and layouts are equal')

if __name__=='__main__':
    if sys.argv[1:]==['--check']:check();sys.exit()
    start,stop,step=map(int,sys.argv[1:4])
    for i in range(start,stop,step): run(i)
