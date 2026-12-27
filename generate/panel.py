"""The ten held-out layouts and eight more for calibration, at full mesh. Needs openEMS.

The number of time steps is fixed in advance; no layout is dropped for missing its limits.
"""
from engine import full,job,geometry,STORE,gen,save

VALID=[105,108,109,111,113,114,115,116,117,106]
CAL=[120,121,123,126,129,133,139,132]

def panel(seed):
    kind='val' if seed in VALID else 'cal'
    j,s,p=job(seed,0)
    s['sim'].update(threads=1,max_timesteps=18000 if j['kind']=='lowpass' else 30000,end_criteria=0.0)
    name=kind+str(seed)
    sp=full(name,s,geometry(p['rects']),kind,seed=seed,attempt=0)
    final,info=gen.derive_limits(s,j,sp,s['tier'])
    if final is not None: save(STORE/name/'target.json',final)

if __name__=='__main__':
    import sys
    for seed in (list(map(int,sys.argv[1:])) or VALID+CAL):panel(seed)
