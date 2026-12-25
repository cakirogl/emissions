"""Find power-plant units whose heat input itself is wrong, using the CO2 measured for the same unit.
The gases can agree perfectly with a wrong heat input, so engine.py cannot see these.

 double : two or more fuels in a unit carry the same heat, and CO2 fits that heat counted once (unit and plant level)
 monitor: EPA's hourly monitors (CEMS) give the same CO2 for the unit, which proves it is the same unit, but a heat
          input more than 25% away from the reported one, and the unit's own CO2 rules the reported heat out
Usage: heatcheck.py DATA_DIR AUDITED.pkl OUT.pkl CEMS_UNIT_YEAR.csv.gz [--open-holdout]
"""
import re, sys
import numpy as np, pandas as pd
from engine import held_out

def co2_factor(f):
    s = str(f).lower()
    for keys, v in ((('subbit',), 97.2), (('lignite',), 97.7), (('anthrac',), 103.7), (('bitum', 'electric power'), 93.5),
                    (('petroleum coke',), 102.4), (('natural gas (',), 53.06), (('fuel gas',), 59.0), (('wood',), 93.8),
                    (('residual',), 75.1)):
        if any(k in s for k in keys): return v
    return 74.0

norm_name = lambda x: re.sub(r'^0+(?=.)', '', re.sub(r'[^A-Z0-9]', '', str(x).upper()))

def match_cems(u, c, cems):
    """CEMS heat for each unit-year, matched inside the plant code by CO2 (and by name when CO2 is within 1%)."""
    m = pd.read_csv(cems, dtype={'emissions_unit_id_epa': str}); m['co2'] *= .90718474; m['nm'] = m.emissions_unit_id_epa.map(norm_name)
    pc = c.assign(p=pd.to_numeric(c.plant_code, errors='coerce')).dropna(subset=['p']).groupby('facility_id').p.agg(lambda s: sorted(set(s)))
    idx = {k: g for k, g in m[m.co2 > 0].groupby(['plant_id_epa', 'year'])}
    out = []
    for x in u.itertuples():
        g = [idx[(p, x.yr)] for p in pc.get(x.facility_id, []) if (p, x.yr) in idx]
        if not g or not x.co2 > 1000: out.append(np.nan); continue
        g = pd.concat(g); dv = (g.co2 / x.co2 - 1).abs()
        hit = g[(dv < .01) & (g.nm == norm_name(x.unit_name))]
        if len(hit) != 1: hit = g[dv < 1e-4]
        out.append(hit.h.iloc[0] if len(hit) == 1 else np.nan)
    return out

def main(d, audited, out, cems, hold):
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
    base = base[(base['size'] >= 2) & (base['max'] / base['min'].replace(0, np.nan) < 1.3)]
    u['hi'] = r.groupby(['facility_id', 'yr', 'u']).hi.sum().reindex(pd.MultiIndex.from_frame(u[['facility_id', 'yr', 'unit_name']])).values
    u['cems'] = match_cems(u, c, cems); u['kf'] = u.co2 / u.cems * 1000
    nk = u[ok & u.cems.gt(0)].groupby(['facility_id', 'unit_name']).kf.median()
    ix = pd.MultiIndex.from_frame(u[['facility_id', 'unit_name']])
    u['norm'] = base['median'].reindex(ix).values; u['nk'] = nk.reindex(ix).values
    # expected gases: the unit's own normal years if it burned the same kind of fuel, else scale its rows to the monitored heat
    same = (u.kf / u.nk - 1).abs() < .05
    scale = u.ratio.notna() & (u.co2 / (u.e * u.cems / u.hi)).between(.9, 1.1)
    u['exp'] = np.where(same & u.norm.notna(), u.co2 * u.norm, np.where(scale, u.g25 * u.cems / u.hi, np.nan))
    # 25%: smaller gaps are often heat taken from fuel records instead of monitors, a difference in method
    off = (u.hi.fillna(0) / u.cems - 1).abs() > .25
    bad = off & u.kf.between(48, 112) & ~u.ratio.between(.9, 1.1) & (u.co2 > 1000) & ~dbl
    listed = bad & u.exp.notna() & ((u.exp - u.g25).abs() > .10 * u.exp)   # the expected gases are an estimate, so allow 10%
    u['gap25'] = np.where(dbl, u.g1 - u.g25, np.where(listed, u.exp - u.g25, np.nan))
    u['cause'] = np.where(dbl, 'full heat entered twice, once per fuel', np.where(listed, np.where(u.exp > u.g25, 'heat input missing or far too low', 'heat input far too high'), ''))
    u['confidence'] = 'direct'
    print('heat off but gases right, or no basis for tons:', int((bad & ~listed).sum()), '| units matched to CEMS:', int(u.cems.notna().sum()), 'of', len(u))
    chk = u[dbl & u.cems.notna()]; print('double-heat units with CEMS:', len(chk), 'ratio to CEMS median', round(float((chk.hi / chk.cems).median()), 4))
    f = u[(dbl | listed) & (u.gap25.abs() >= 1)]
    f.to_pickle(out)
    print(f.groupby('cause').agg(n=('yr', 'size'), plants=('facility_id', 'nunique'), gap=('gap25', 'sum'), big=('gap25', lambda s: (s.abs() > 1000).sum())).round())
    return u, f

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], '--open-holdout' in sys.argv)
