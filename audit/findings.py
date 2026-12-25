"""Merge every check into one findings table (one row per discrepancy). Usage: findings.py ENGINE.pkl HEATCHECK.pkl OUT.pkl [TIER.pkl ...]"""
import sys, numpy as np, pandas as pd
C = ['facility_id', 'facility_name', 'yr', 'unit_name', 'fuel_type', 'cause', 'gap25', 'confidence', 'src']
# which number is wrong cannot be told from these, so they are questions and are not listed
UNSURE = ('common ratio', 'all fit another fuel', 'another unit', 'CO2 does not', 'CO2 reported', 'fuel input and all', 'unclear', 'Table AA-2', 'mass column fits the fuel')
GROUPS = (('entered twice', 'full heat entered twice, once per fuel'), ('missing or far', 'heat input missing or far too low'),
          ('far too high', 'heat input far too high'),
          ('GWP', 'warming potential multiplied or divided twice'), ('too high against', 'heat input far too high'), ('too low against', 'heat input missing or far too low'),
          ('converted with the warming', 'warming potential multiplied or divided twice'), ('10 times', 'decimal slip'), ('ten times', 'decimal slip'), ('line of another', 'gases or columns mixed up'), ('lines swapped', 'gases or columns mixed up'),
          ('CO2e value', 'warming potential multiplied or divided twice'),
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
key = lambda x: list(zip(x.facility_id, x.yr, x.unit_name.astype(str).str.strip()))
m = m[~pd.Series(key(m), index=m.index).isin(set(key(h)))]   # the heat check already covers the whole unit
P = [m[C + ['exp4', 'expn']], h.loc[h.confidence == 'direct', C]]
FLOOR = 5   # t CO2e: smaller gaps cannot be told from rounding
def no_factor(t):
    """Fuels for which Table C-2 named no factor in that year, so any value or none is allowed."""
    s = t.fuel_type.astype(str).str.lower(); y = pd.to_numeric(t.yr)
    return s.str.contains('petroleum coke|propane gas|plastics') & (y <= 2016) | s.str.contains('fuel gas') & (y <= 2013)
def rounded_away(t):
    """Gas masses that differ from the rule by no more than the facility's own rounding that year."""
    dec = lambda v: 0 if v != v or v % 1 == 0 else len(f'{float(v):.6f}'.split('.')[1].rstrip('0'))
    d = t[['ch4_mass', 'n2o_mass']].apply(pd.to_numeric, errors='coerce').map(dec).max(axis=1).groupby([t.facility_id, t.yr]).transform('max')
    half = .55 * 10.0 ** -d; ok = pd.Series(True, index=t.index)
    for m, e, g in (('ch4_mass', 'exp4', 'gwp4'), ('n2o_mass', 'expn', 'gwpn')):
        x = pd.to_numeric(t[e], errors='coerce') / t[g]; r = pd.to_numeric(t[m], errors='coerce')
        ok &= ((x - r).abs() <= np.maximum(half, .05 * x))
    return ok
for f in sys.argv[4:]:
    t = pd.read_pickle(f)
    if 'ch4_mass' in t: t = t[~rounded_away(t)]
    if 'ch4_mass' in t:   # lime kilns: Table AA-2 gives .0027 for methane and nothing for nitrous oxide
        t = t[~((pd.to_numeric(t.ch4_mass) * 1e3 / t.hi).between(.0026, .0028) & (pd.to_numeric(t.n2o_mass) == 0))]
    t = t[t.status == 'mismatch']; P.append(t.loc[~t.cause.map(lambda c: any(k in c for k in UNSURE)), C + ['exp4', 'expn']])
f = pd.concat(P, ignore_index=True); f['unit_name'] = f.unit_name.astype(str).str.strip()
f = f[(f.gap25.abs() >= FLOOR) & ~no_factor(f)]
f = f[~((f.gap25.abs() < .05 * (f.exp4 + f.expn)) & (f.gap25.abs() < 100))]   # small next to the record's own total
f = f.sort_values('gap25', key=abs, ascending=False)
f = f[~f.duplicated(['facility_id', 'yr', 'unit_name', 'fuel_type'])]   # one record is never counted twice
f['detail'] = f.cause; f['cause'] = f.detail.map(group); f.to_pickle(sys.argv[3]); print(f.groupby('cause').agg(n=('yr', 'size'), plants=('facility_id', 'nunique'), gap=('gap25', 'sum')).round(), len(f), f.facility_id.nunique())
