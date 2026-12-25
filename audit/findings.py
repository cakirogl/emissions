"""Merge every check into one findings table (one row per discrepancy). Usage: findings.py ENGINE.pkl HEATCHECK.pkl OUT.pkl [TIER.pkl ...]"""
import sys, pandas as pd
C = ['facility_id', 'facility_name', 'yr', 'unit_name', 'fuel_type', 'cause', 'gap25', 'confidence', 'src']
# which number is wrong cannot be told from these, so they are questions and are not listed
UNSURE = ('common ratio', 'all fit another fuel', 'another unit', 'CO2 does not', 'CO2 reported', 'fuel input and all')
GROUPS = (('entered twice', 'full heat entered twice, once per fuel'), ('missing or far', 'heat input missing or far too low'),
          ('GWP', 'warming potential multiplied or divided twice'), ('CO2e value', 'warming potential multiplied or divided twice'),
          ('warming potential', 'warming potential multiplied or divided twice'), ('zero', 'gas reported as zero'),
          ('decimal slip', 'decimal slip'), ('0.010', 'factor from the 2009 draft rule'), ('proposed rule', 'factor from the 2009 draft rule'),
          ('another fuel', "another fuel's factor used"), ('swapped', 'gases or columns mixed up'), ('column', 'gases or columns mixed up'),
          ('with the methane factor', 'gases or columns mixed up'))
def one(c): return next((g for k, g in GROUPS if k in c), 'no simple cause found')
def group(c):
    g = {one(x) for x in c.split(';')}
    return g.pop() if len(g) == 1 else 'each gas wrong in its own way'
r = pd.read_pickle(sys.argv[1]); h = pd.read_pickle(sys.argv[2]).assign(src='D')
m = r[r.status == 'mismatch'].assign(confidence='direct')
m['gap25'] = (m.exp4 - m.ch4) / m.g4 * 25 + (m.expn - m.n2o) / m.gn * 298
P = [m[C], h.loc[h.confidence == 'direct', C]]
for f in sys.argv[4:]:
    t = pd.read_pickle(f); t = t[(t.status == 'mismatch') & (t.gap25.abs() >= 1)]; P.append(t.loc[~t.cause.map(lambda c: any(k in c for k in UNSURE)), C])
f = pd.concat(P, ignore_index=True); f['unit_name'] = f.unit_name.astype(str).str.strip()
f = f.sort_values('gap25', key=abs, ascending=False)
f = f[~f.duplicated(['facility_id', 'yr', 'unit_name', 'fuel_type'])]   # one record is never counted twice
f['detail'] = f.cause; f['cause'] = f.detail.map(group); f.to_pickle(sys.argv[3]); print(f.groupby('cause').agg(n=('yr', 'size'), plants=('facility_id', 'nunique'), gap=('gap25', 'sum')).round(), len(f), f.facility_id.nunique())
