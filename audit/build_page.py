"""Build the published page: plants appear under code names only, with rounded tonnes.
Usage: build_page.py AUDITED.pkl FINDINGS.pkl TEMPLATE OUT.html [TIER.pkl ...]  (the code-to-name key goes to audit/private/, never committed)"""
import json, os, random, sys
import numpy as np, pandas as pd
r = pd.read_pickle(sys.argv[1]); here = os.path.dirname(os.path.abspath(__file__))
m = pd.read_pickle(sys.argv[2])  # gaps in AR4 warming potentials for every year, as in EPA's bulk file
kf = here + '/private/key.csv'
key = pd.read_csv(kf) if os.path.exists(kf) else pd.DataFrame(columns=['code', 'facility_id', 'facility_name'])
new = [f for f in sorted(m.facility_id.unique()) if f not in set(key.facility_id)]
random.Random(8).shuffle(new)
names = m.sort_values('yr').drop_duplicates('facility_id', keep='last').set_index('facility_id').facility_name
key = pd.concat([key, pd.DataFrame({'code': [f'P{len(key)+i+1:03d}' for i in range(len(new))], 'facility_id': new,
                                    'facility_name': [names[f] for f in new]})], ignore_index=True)
key.to_csv(kf, index=False); code = key.set_index('facility_id').code
def nice(v): return 0 if abs(v) < 1 else int(float(f'{v:.2g}'))
P = []
for f, g in m.groupby('facility_id'):
    top = g.assign(a=g.gap25.abs()).groupby('cause').a.sum().idxmax(); ys = sorted(g.yr.astype(int).unique())
    P.append(dict(code=code[f], cause=top, fuel=g.fuel_type.fillna('not given').mode()[0], y=[ys[0], ys[-1]], ny=len(ys), n=len(g), gap=nice(g.gap25.sum()),
                  other=int((g.cause != top).sum())))
P.sort(key=lambda p: -abs(p['gap']))


T = pd.concat([x.loc[x.status != 'not testable', ['facility_id']] for x in [r] + [pd.read_pickle(f) for f in sys.argv[5:]]])
total = len(r) + sum(len(pd.read_pickle(f)) for f in sys.argv[5:]); alt = r[r.status == 'permitted alternate']
D = dict(plants=P, tested=len(T), total=total, bad=len(m), over=nice(-m.gap25.clip(upper=0).sum()), under=nice(m.gap25.clip(lower=0).sum()),
         dbl=int((m.cause == 'full heat entered twice, once per fuel').sum()), dblf=int(m[m.cause == 'full heat entered twice, once per fuel'].facility_id.nunique()), dblt=nice(-m[m.cause == 'full heat entered twice, once per fuel'].gap25.sum()),
         causes=[[c, len(g), int(g.facility_id.nunique()), nice(g.gap25.sum())] for c, g in m.groupby('cause')], query=int((r.status == 'query').sum()),
         alt=len(alt), altf=int(alt.facility_id.nunique()), altt=nice((alt.hi * .01 * 25 / 1000).sum()), fac=int(T.facility_id.nunique()),
         big=sum(abs(p['gap']) >= 1000 for p in P))
print({k: v for k, v in D.items() if k not in ('plants', 'hist')}, len(P))
s = json.dumps(D, separators=(',', ':'), default=int).replace('<', '\\u003c')
open(sys.argv[4], 'w').write(open(sys.argv[3]).read().replace('/*DATA*/null', s))
