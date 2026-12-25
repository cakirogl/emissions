"""Build the published page: plants appear under code names only, with rounded tonnes.
Usage: build_page.py AUDITED.pkl TEMPLATE OUT.html  (the code-to-name key goes to audit/private/, never committed)"""
import json, os, random, sys
import numpy as np, pandas as pd
r = pd.read_pickle(sys.argv[1]); here = os.path.dirname(os.path.abspath(__file__))
# one yardstick for every year: AR4 warming potentials, as in EPA's bulk file
r['gap25'] = (r.exp4 - r.ch4) / r.g4 * 25 + (r.expn - r.n2o) / r.gn * 298
m = r[r.status == 'mismatch'].copy()
kf = here + '/private/key.csv'
key = pd.read_csv(kf) if os.path.exists(kf) else pd.DataFrame(columns=['code', 'facility_id', 'facility_name'])
new = [f for f in sorted(m.facility_id.unique()) if f not in set(key.facility_id)]
random.Random(8).shuffle(new)
names = r.sort_values('yr').drop_duplicates('facility_id', keep='last').set_index('facility_id').facility_name
key = pd.concat([key, pd.DataFrame({'code': [f'P{len(key)+i+1:03d}' for i in range(len(new))], 'facility_id': new,
                                    'facility_name': [names[f] for f in new]})], ignore_index=True)
key.to_csv(kf, index=False); code = key.set_index('facility_id').code
def nice(v): return 0 if v == 0 else int(float(f'{v:.2g}'))
P = []
for f, g in m.groupby('facility_id'):
    top = g.assign(a=g.gap25.abs()).groupby('cause').a.sum().idxmax(); ys = sorted(g.yr.astype(int).unique())
    P.append(dict(code=code[f], cause=top, fuel=g.fuel_type.mode()[0], y=[ys[0], ys[-1]], ny=len(ys), n=len(g), gap=nice(g.gap25.sum()),
                  other=int((g.cause != top).sum())))
P.sort(key=lambda p: -abs(p['gap']))
coal = r[(r.exp4 / r.g4 * 1000 / r.hi).round(4).isin([.011, .001]) & (r.expn / r.gn * 1000 / r.hi).round(4).eq(.0016) & (r.hi > 1000) & (r.ch4 > 5)]
h, e = np.histogram(np.log10(coal.f4), bins=np.linspace(-3.6, -1.4, 67))
T = r[r.status != 'not testable']; alt = r[r.status == 'permitted alternate']
D = dict(plants=P, hist=[[round(float(a), 4), int(b)] for a, b in zip(e, h)], tested=len(T), total=len(r), bad=len(m),
         alt=len(alt), altf=int(alt.facility_id.nunique()), altt=nice((alt.hi * .01 * 25 / 1000).sum()), fac=int(T.facility_id.nunique()),
         big=sum(abs(p['gap']) >= 1000 for p in P), coal=len(coal))
print({k: v for k, v in D.items() if k not in ('plants', 'hist')}, len(P))
s = json.dumps(D, separators=(',', ':'), default=int).replace('<', '\\u003c')
open(sys.argv[3], 'w').write(open(sys.argv[2]).read().replace('/*DATA*/null', s))
