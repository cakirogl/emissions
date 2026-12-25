"""Download the two populated Subpart AA tables from Envirofacts; held-out facilities are dropped before anything is saved."""
import json, sys, urllib.request, time
import pandas as pd
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); import engine
out = sys.argv[1]
for t in ('AA_FOSSIL_FUEL_INFORMATION', 'AA_SPENT_LIQUOR_INFORMATION'):
    base = f'https://data.epa.gov/efservice/{t}'
    get = lambda u: json.load(urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'Mozilla/5.0'}), timeout=110))
    n = get(base + '/COUNT/JSON')[0]['TOTALQUERYRESULTS']; rows = []
    for i in range(0, n, 1000):
        for k in range(4):
            try: r = get(f'{base}/ROWS/{i}:{i+999}/JSON'); break
            except Exception as e: print(t, i, e); time.sleep(3)
        else: raise SystemExit('failed')
        rows += [x for x in r if '--open-holdout' in sys.argv or not engine.held_out(x['facility_id'])]
    d = pd.DataFrame(rows); print(t, 'published', n, 'kept', len(d), 'duplicates', d.duplicated().sum())
    d.astype(object).where(d.notna()).to_pickle(f'{out}/{t}.pkl')
