"""Find power-plant units whose heat input itself is wrong, using the CO2 measured for the same unit.
The gases can agree perfectly with a wrong heat input, so engine.py cannot see these.

 double : two or more fuels in a unit carry the same heat, and CO2 fits that heat counted once (unit and plant level)
 short  : CO2 is far more than the heat can give, at unit and plant level; the expected gases come from the
          unit's own normal years (an estimate, so confidence is 'indirect')
Usage: heatcheck.py DATA_DIR AUDITED.pkl OUT.pkl [--open-holdout]
"""
import sys
import numpy as np, pandas as pd
from engine import held_out

def co2_factor(f):
    s = str(f).lower()
    for keys, v in ((('subbit',), 97.2), (('lignite',), 97.7), (('anthrac',), 103.7), (('bitum', 'electric power'), 93.5),
                    (('petroleum coke',), 102.4), (('natural gas (',), 53.06), (('fuel gas',), 59.0), (('wood',), 93.8),
                    (('residual',), 75.1)):
        if any(k in s for k in keys): return v
    return 74.0

def main(d, audited, out, hold):
    r = pd.read_pickle(audited); r = r[r.src == 'D'].copy(); r['u'] = r.unit_name.astype(str).str.strip()
    c = pd.read_pickle(d + '/D_CONFIGURATION_LEVEL_INFO.pkl')
    c = c.assign(facility_id=pd.to_numeric(c.facility_id), yr=pd.to_numeric(c.reporting_year), u=c.unit_name.astype(str).str.strip(),
                 co2=pd.to_numeric(c.part_75_co2_emissions_mtons, errors='coerce'))
    if not hold: c = c[~c.facility_id.map(held_out)]
    co2 = c.groupby(['facility_id', 'yr', 'u']).co2.sum()
    r['e'] = r.hi * r.fuel_type.map(co2_factor) / 1000
    r['g25'] = r.ch4 / r.g4 * 25 + r.n2o / r.gn * 298
    U = []
    for k, g in r.groupby(['facility_id', 'yr', 'u']):
        C = co2.get(k, np.nan); h = g[g.hi > 1000]; dbl = len(h) > 1 and h.hi.max() / h.hi.min() < 1.001
        keep = h.loc[(np.log(C / h.e)).abs().idxmin()] if dbl and C > 0 else None
        U.append(k + (g.facility_name.iloc[0], C, g.e.sum(), g.g25.sum(), g.sort_values('hi').fuel_type.iloc[-1],
                      keep.e if keep is not None else np.nan, keep.g25 if keep is not None else np.nan, len(g)))
    u = pd.DataFrame(U, columns=['facility_id', 'yr', 'unit_name', 'facility_name', 'co2', 'e', 'g25', 'fuel_type', 'e1', 'g1', 'n'])
    p = u.groupby(['facility_id', 'yr'])[['co2', 'e']].sum(); u['plant'] = (p.co2 / p.e.replace(0, np.nan)).reindex(
        pd.MultiIndex.from_frame(u[['facility_id', 'yr']])).values
    u['ratio'] = u.co2 / u.e.replace(0, np.nan)
    dbl = u.e1.notna() & (u.co2 / u.e1).between(.85, 1.15) & (u.ratio < .8) & (u.plant < .9)
    ok = u.ratio.between(.85, 1.15) & (u.co2 > 5000)
    base = u[ok].assign(b=u.g25 / u.co2).groupby(['facility_id', 'unit_name']).b.agg(['median', 'size', 'min', 'max'])
    b = base.reindex(pd.MultiIndex.from_frame(u[['facility_id', 'unit_name']])); u['norm'] = b['median'].values
    steady = (b['size'].values >= 2) & (b['max'].values / b['min'].values < 1.3)
    short = (u.co2 > 5000) & ((u.ratio > 1.3) | (u.e == 0)) & ((u.plant > 1.2) | u.plant.isna()) & steady
    u['gap25'] = np.where(dbl, u.g1 - u.g25, np.where(short, u.co2 * u.norm - u.g25, np.nan))
    u['cause'] = np.where(dbl, 'full heat entered twice, once per fuel', np.where(short, 'heat input missing or far too low', ''))
    u['confidence'] = np.where(dbl, 'direct', 'indirect')
    f = u[(dbl | short) & (u.gap25.abs() >= 1)]
    f.to_pickle(out)
    print(f.groupby('cause').agg(n=('yr', 'size'), plants=('facility_id', 'nunique'), gap=('gap25', 'sum'), big=('gap25', lambda s: (s.abs() > 1000).sum())).round())
    print('heat well above CO2, unexplained:', int(((u.ratio < .75) & (u.plant < .8) & ~dbl & (u.co2 > 5000)).sum()))
    return u, f

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3], '--open-holdout' in sys.argv)
