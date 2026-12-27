"""Full-mesh simulations with the Hardware Bench RF code. Needs openEMS; see DATA.md.

python3 generate/engine.py dev 4 102 103 101 100
"""
import hashlib, json, math, sys, time
from pathlib import Path
from hwbench.rf import generate as gen, grade, sim, reference

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT/'sims'
LEDGER = STORE/'index.jsonl'

def sha(data):
    return hashlib.sha256(data).hexdigest()

def save(path, data):
    path.write_text(json.dumps(data, separators=(',', ':'), allow_nan=False))

def cells(layout):
    return sha(json.dumps(sorted([[round(v/.15) for v in r] for r in layout['rects']]), separators=(',', ':')).encode())

def record(p, split, kind, wall, meta):
    layout = json.loads((p/'layout.json').read_bytes())
    row = {k:sha((p/(k+'.json')).read_bytes()) for k in ('spec','layout','sparams')}
    row.update(id=p.name, layoutCells=cells(layout), wallS=wall, split=split, structure=kind, **meta)
    LEDGER.parent.mkdir(exist_ok=True,parents=True)
    with LEDGER.open('ab', buffering=0) as f:
        f.write((json.dumps(row,separators=(',',':'))+'\n').encode())
    save(p/'record.json', row)

def job(seed, attempt):
    t=gen.tier_for(seed)
    j=gen.sample(seed,attempt,t)
    ref=getattr(reference,j['kind'])(j,.15)
    p=reference.place(ref,gen.TIER[t]['margin'],gen.TIER[t]['extra'])
    return j,gen.build_spec(seed,t,j,p),p

def full(name,spec,layout,split,**meta):
    p=STORE/name
    if not (p/'record.json').exists():
        p.mkdir(parents=True)
        save(p/'layout.json',layout)
        sim.load_layout(spec,p)
        start=time.monotonic()
        sp=grade.run_sim(spec,p,p)
        wall=time.monotonic()-start
        (p/'sim/sparams.json').rename(p/'sparams.json')
        record(p,split,spec['kind'],wall,meta)
        print(name,wall,sp['stats'],flush=True)
        save(p/'stats.json',sp['stats'])
    else:
        assert json.loads((p/'spec.json').read_text())==spec and json.loads((p/'layout.json').read_text())==layout
    sp=json.loads((p/'sparams.json').read_bytes())
    sp['stats']=json.loads((p/'stats.json').read_bytes())
    return sp

def geometry(rects):
    return {'rects':[[round(.15*v,6) for v in r] for r in rects]}

def run(seed,split,threads):
    for a in range(5):
        j,spec,p=job(seed,a)
        spec['sim']['threads']=threads
        name=f'g{seed}_{a}'
        layout=geometry(p['rects'])
        try:
            sp=full(name,spec,layout,split+'-screen',seed=seed,attempt=a)
        except sim.LayoutError as e:
            print(name,e,flush=True)
            continue
        pre,why=gen.derive_limits(spec,j,sp,spec['tier'])
        if pre is None:
            print(name,why,flush=True)
            continue
        steps=sp['stats']['timesteps']
        spec['sim'].update(end_criteria=0.,max_timesteps=500*math.ceil(steps*1.5/500),reference_decay_timesteps=steps)
        sp=full(name+'f',spec,layout,split,seed=seed,attempt=a)
        final,why=gen.derive_limits(spec,j,sp,spec['tier'])
        if final is not None and grade.grade(final,STORE/(name+'f'),STORE/(name+'f')/'check',sparams=sp)['pass']:
            save(STORE/(name+'f')/'target.json',final)
            print('accepted',name,why,flush=True)
            return
        print('rejected',name,why,flush=True)

if __name__=='__main__':
    for num in sys.argv[3:]: run(int(num),sys.argv[1],int(sys.argv[2]))
