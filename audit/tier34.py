"""Recompute GHGRP fuel records that the heat-input engine cannot reach.

Covers  C-Tier3 (carbon balance), C-Tier4 (CEMS), D records with no heat input,
        AA-fossil (fossil fuel in pulp mill recovery units and lime kilns), AA-liquor (spent liquor).
Heat comes from, in this order:
  1 published annual heat input (Tier 4)                       direct
  2 published fuel quantity x published measured HHV (Tier 3)  direct
  3 reported CO2 / Table C-1 (or AA-1) CO2 factor              indirect
  4 the two gases against each other plus the unit's CEMS CO2  indirect
Usage: tier34.py DATA_DIR [OUT.pkl] [AA_DIR]     (AA_DIR holds the output of fetch_aa.py)
"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import engine
from engine import COAL, COAL_ENERGY, GAS, OIL, FGAS, MSW, WOOD, BIOGAS, BIOLIQ, BFG, COG, NAMED, rule, held_out

num = lambda s: pd.to_numeric(s, errors='coerce')

def co2_band(fuel):
    """(Table C-1 CO2 factor, lowest, highest plausible), kg CO2/mmBtu. Bands are wide on purpose:
    they were set from Tier 3 records whose two gases agree with each other."""
    f = str(fuel).lower()
    w = lambda c, a=.8, b=1.25: (c, c * a, c * b)
    for k, v in (('blast furnace', (274.32, 150, 340)), ('coke oven', (46.85, 18, 62)), ('petroleum coke', w(102.41)),
                 ('anthracite', w(103.69, .75, 1.35)), ('subbitum', w(97.17, .7, 1.4)), ('bitum', w(93.28, .75, 1.35)),
                 ('lignite', w(97.72, .7, 1.4)), ('coal coke', w(113.67)), ('commercial', w(94.27, .75, 1.35)),
                 ('industrial', w(94.67, .75, 1.35)), ('electric power', w(95.52, .7, 1.4)), ('natural gas (', w(53.06)),
                 ('fuel gas', (59, 10, 200)), ('propane', w(62.87)), ('lpg', w(61.71)), ('ethane', w(59.6)),
                 ('ethylene', w(65.96)), ('propylene', w(67.77)), ('butan', w(64.77)), ('isobut', w(64.94)), ('butylene', w(68.72)),
                 ('no. 1', w(73.25)), ('no. 2', w(73.96)), ('no. 4', w(75.04)), ('no. 5', w(72.93)), ('no. 6', w(75.1)),
                 ('used oil', w(74)), ('kerosene', w(73.7)), ('naphtha', w(68.02)), ('natural gasoline', w(66.88)),
                 ('gasoline', w(70.22)), ('lubricant', w(74.27)), ('asphalt', w(75.36)), ('other oil', w(76.22)), ('crude', w(74.54)),
                 ('municipal', (90.7, 60, 130)), ('tires', (85.97, 68, 125)), ('plastic', (75, 55, 100)),
                 ('agricultural', (118.17, 75, 145)), ('peat', (111.84, 80, 140)), ('solid byproducts', (105.51, 60, 150)),
                 ('wood', (93.8, 60, 130)), ('landfill', (52.07, 40, 140)), ('biogas', (52.07, 40, 140)), ('other biomass gas', (52.07, 40, 140)),
                 ('ethanol', w(68.44)), ('biodiesel', w(73.84)), ('rendered', w(71.06)), ('vegetable', w(81.55))):
        if k in f: return v
    return w(113.67, .75, 1.35) if f == 'coke' else None

def load(d, aa):
    keep = ['src', 'facility_id', 'facility_name', 'yr', 'unit_name', 'unit_type', 'fuel_type', 'fuel_type_other', 'fuel_type_blend',
            'hi', 'hi_basis', 'ch4', 'n2o', 'co2', 'co2_calc', 'unit_co2', 'unit_zero', 'fac_short', 'hours', 'u123', 'fac_co2', 'n2o_mass']
    c = pd.read_pickle(d + '/C_FUEL_LEVEL_INFORMATION.pkl').reset_index(drop=True).rename(columns={'reporting_year': 'yr'})
    t3 = c[c.tier3_ch4_emissions_co2e.notna()].copy(); t3['src'] = 'C-Tier3'
    v = {k: num(t3[k]) for k in t3.columns if k.startswith('tier3_') and 'uom' not in k and 'date' not in k}
    s, l, g = (v[f'tier3_eq_{e}_fuel_qty'] for e in ('c3', 'c4', 'c5'))
    hi = (s * v['tier3_eq_c8_hhv_sol']).fillna(l * v['tier3_eq_c8_hhv_liq']).fillna(g * v['tier3_eq_c8_hhv_gas'])
    t3['hi'] = hi.where(hi > 0); t3['hi_basis'] = np.where(hi > 0, 'fuel x measured HHV', '')
    x = (44 / 12 * .91 * s * v['tier3_eq_c3_carbon_content']).fillna(44 / 12e3 * l * v['tier3_eq_c4_carbon_content'])
    x = x.fillna(44 / 12e3 * g * v['tier3_eq_c5_carbon_content'] * v['tier3_c5_mol_weight'] / num(t3.t3molarvolumeconstantvalue))
    t3['co2_calc'] = x.where(x > 0); t3['ch4'] = t3.tier3_ch4_emissions_co2e; t3['n2o'] = t3.tier3_n2o_emissions_co2e
    t3['co2'] = t3.tier3_co2_combustion_emissions; t3['n2o_mass'] = t3.tier3_n2o_combustion_emissions
    t4 = c[c.tier4_ch4_emissions_co2e.notna()].copy(); t4['src'] = 'C-Tier4'
    h = num(t4.annual_heat_input); t4['hi'] = h.where(h > 0); t4['hi_basis'] = np.where(h > 0, 'published heat input', '')
    t4['ch4'] = t4.tier4_ch4_emissions_co2e; t4['n2o'] = t4.tier4_n2o_emissions_co2e
    k = ['facility_id', 'unit_name', 'yr']
    def unit(table, col):
        q = pd.read_pickle(f'{d}/{table}.pkl').rename(columns={'reporting_year': 'yr'}); q['unit_co2'] = num(q[col])
        return q[q.unit_co2.notna()].groupby(k, as_index=False).unit_co2.sum()
    t4 = t4.merge(unit('C_CONFIGURATION_LEVEL_INFO', 'tier_4_total_co2_emissions'), how='left', on=k)
    # context: operating hours of the CEMS unit, unit CO2 by Tiers 1-3, and all combustion CO2 of the facility
    q = pd.read_pickle(d + '/C_CONFIGURATION_LEVEL_INFO.pkl').rename(columns={'reporting_year': 'yr'})
    q['hours'] = num(q.tier_4_operating_hours); q['u123'] = num(q.tier_1_2_3_fossil_co2_emission).fillna(0) + num(q.tier123_biogenic_co2_emissions).fillna(0)
    q['u4'] = num(q.tier_4_total_co2_emissions).fillna(0); q = q.groupby(k, as_index=False)[['hours', 'u123', 'u4']].sum()
    t4 = t4.merge(q[k + ['hours']], how='left', on=k); t3 = t3.merge(q[k + ['u123']], how='left', on=k)
    c['f'] = sum(num(c[f'tier{i}_co2_combustion_emissions']).fillna(0) for i in (1, 2, 3))
    tot = c.groupby(['facility_id', 'yr']).f.sum().add(q.groupby(['facility_id', 'yr']).u4.sum(), fill_value=0).rename('fac_co2').reset_index()
    t4 = t4.merge(tot, how='left', on=['facility_id', 'yr']); t3 = t3.merge(tot, how='left', on=['facility_id', 'yr'])
    D = pd.read_pickle(d + '/D_FUEL_LEVEL_INFORMATION.pkl').rename(columns={'reporting_year': 'yr', 'ch4_emissions_co2e': 'ch4', 'n2o_emissions_co2e': 'n2o'})
    D = D[~(num(D.total_annual_heat_input) > 0)].copy(); D['src'] = 'D'; D['hi_basis'] = ''
    D = D.merge(unit('D_CONFIGURATION_LEVEL_INFO', 'part_75_co2_emissions_mtons'), how='left', on=k)
    A = pd.read_pickle(d + '/D_FUEL_LEVEL_INFORMATION.pkl').rename(columns={'reporting_year': 'yr'})
    A['g'] = num(A.ch4_emissions_co2e).fillna(0) + num(A.n2o_emissions_co2e).fillna(0) + num(A.total_annual_heat_input).fillna(0)
    D = D.merge((A.groupby(k).g.sum() == 0).rename('unit_zero').reset_index(), how='left', on=k)
    # facility short of heat: its published heat cannot account for the CO2 of its Part 75 units (guards against stack/unit naming)
    A['c'] = num(A.total_annual_heat_input).fillna(0) * [b[0] if (b := co2_band(f)) else 60 for f in A.fuel_type] / 1e3
    U = unit('D_CONFIGURATION_LEVEL_INFO', 'part_75_co2_emissions_mtons').groupby(['facility_id', 'yr']).unit_co2.sum()
    I = A.groupby(['facility_id', 'yr']).c.sum()
    D = D.merge((I.reindex(U.index).fillna(0) < .9 * U).rename('fac_short').reset_index(), how='left', on=['facility_id', 'yr'])
    a = pd.read_pickle(aa + '/AA_FOSSIL_FUEL_INFORMATION.pkl').rename(columns={'reporting_year': 'yr'}); a['src'] = 'AA-fossil'; a['hi_basis'] = ''
    pick = lambda q: num(a[f'tier_1_{q}']).fillna(num(a[f'tier_2_{q}'])).fillna(num(a[f'tier_3_{q}']))
    a['ch4'], a['n2o'], a['co2'] = pick('ch4_emissions_co2e'), pick('n2o_emissions_co2e'), pick('co2_emissions')
    b = pd.read_pickle(aa + '/AA_SPENT_LIQUOR_INFORMATION.pkl').rename(columns={'reporting_year': 'yr'})
    a = a.merge(b[k + ['unit_type']].drop_duplicates(k), how='left', on=k)
    b['src'] = 'AA-liquor'; b['hi_basis'] = ''; sar = b.yr <= 2012
    b['ch4'] = num(b.spent_liquor_ch4_emissions) * np.where(sar, 21, 25); b['n2o'] = num(b.spent_liquor_n2o_emissions) * np.where(sar, 310, 298)
    b['co2'] = num(b.spent_liquor_co2_emissions); b['fuel_type'] = 'Spent pulping liquor'
    r = pd.concat([q.reindex(columns=keep) for q in (t3, t4, D, a, b)], ignore_index=True)
    for q in ('hi', 'ch4', 'n2o', 'co2', 'co2_calc', 'unit_co2', 'yr', 'facility_id', 'hours', 'u123', 'fac_co2', 'n2o_mass'): r[q] = num(r[q])
    return r

def accepted(x):
    """Accepted (CH4, N2O) factor sets, and the CO2 band, for one record."""
    if x.src == 'AA-liquor':
        if x.unit_type != 'Chemical Recovery Furnace': return None, None   # sulfite/semichemical CO2 is a carbon balance; kilns carry no liquor gases
        old, new = (.03, .005), (.0019, .00042)
        return ([new, old] if x.yr <= 2013 else [new]), (94.1, 92, 96.5)
    R, band = rule(x.fuel_type), co2_band(x.fuel_type)
    if R and R[0] is WOOD and MSW in R and x.yr <= 2012: R = [MSW] + [F for F in R if F is not MSW]    # Table C-2 before the 2013 amendments
    if x.src == 'AA-fossil' and R:
        if band: band = (band[0], band[0] * .9, band[0] * 1.1)              # Tier 1/2 CO2 uses the default factor itself
        if 'Kiln' in str(x.unit_type):
            f = str(x.fuel_type).lower(); K = (.0027, 0)
            listed = any(q in f for q in ('natural gas (', 'residual', 'distillate')) or ('petroleum coke' in f and x.yr >= 2014)
            cal = .0001 if 'natural' in f else .0003 if 'residual' in f else .0004     # Table AA-2 calciner values; the table does not say kiln or calciner
            R = [K, (.0027, cal)] if listed else [K, (R[0][0], 0), R[0]]
    return R, band

def slack(e): return max(1., .05 * e)      # same tolerance as engine.py: 5% or 1 t CO2e

def test_direct(x, R):
    best = min(R, key=lambda F: abs(x.ch4 - x.hi * F[0] * x.g4 / 1e3) + abs(x.n2o - x.hi * F[1] * x.gn / 1e3))
    e4, en = x.hi * best[0] * x.g4 / 1e3, x.hi * best[1] * x.gn / 1e3
    b4, bn = abs(x.ch4 - e4) > slack(e4), abs(x.n2o - en) > slack(en)
    if not (b4 or bn): return ('alt' if best is COAL_ENERGY else 'ok'), e4, en, ''
    q4, qn = x.ch4 / e4, x.n2o / en
    near = lambda v, t: t > 0 and abs(v / t - 1) < .03
    f4, fn = x.ch4 / x.g4 * 1e3 / x.hi, x.n2o / x.gn * 1e3 / x.hi
    hit4 = [n for n, F in NAMED.items() if near(f4, F[0])]; hitn = [n for n, F in NAMED.items() if near(fn, F[1])]
    both = [n for n in hit4 if n in hitn]
    if x.hi_basis == 'fuel x measured HHV' and .85 < q4 < 1.18 and abs(q4 / qn - 1) < .05: return 'ok', e4, en, ''   # HHV is an annual mean
    if x.ch4 == 0 and x.n2o == 0: c = 'both gases reported as zero'
    elif b4 and not bn and x.ch4 == 0: c = 'methane reported as zero'
    elif bn and not b4 and x.n2o == 0: c = 'nitrous oxide reported as zero'
    elif both: c = f'factors of another fuel: {both[0]}'
    elif b4 and not bn and hit4: c = f'methane factor of another fuel: {hit4[0]}'
    elif bn and not b4 and hitn: c = f'nitrous oxide factor of another fuel: {hitn[0]}'
    elif near(q4, .1) and near(qn, .1): c = 'both gases ten times too low (decimal slip)'
    elif near(q4, 10) and near(qn, 10): c = 'both gases ten times too high (decimal slip)'
    elif abs(q4 / qn - 1) < .05 or (min(e4, en) < 20 and .8 < q4 / qn < 1.25):
        # published HHV is an annual average of samples; Eq. C-8 may be run by sampling period
        if x.hi_basis == 'fuel x measured HHV' and .85 < q4 < 1.18: return 'ok', e4, en, ''
        if 'Calciner' in str(x.unit_type): return 'not testable', nan, nan, 'calciner: heat basis of the gases not published'
        c = 'heat input and gases disagree by one common ratio'
    else: c = 'no simple cause found'
    return 'mismatch', e4, en, c

POOL = {k: NAMED[k] for k in ('GAS', 'OIL/FUEL GAS', 'COAL', 'MSW/TIRES/SOLID BIOMASS', 'WOOD', 'BLAST FURNACE GAS')}
nan = np.nan
near = lambda a, b, t=.03: a == a and b == b and b > 0 and abs(a / b - 1) < t

def grain(mass, steps):
    """Coarsest rounding step the published mass is a multiple of; early reports were often rounded to 0.1 or 1 t."""
    for r in steps:
        if abs(mass / r - round(mass / r)) * r < 6e-4 + .003 * (r < .1): return r
    return 0.

def test_indirect(x, R, band):
    """No heat published; this fuel has its own reported CO2."""
    gas = lambda h, F: (h * F[0] * x.g4 / 1e3, h * F[1] * x.gn / 1e3)
    m4, mn = x.ch4 / x.g4, x.n2o / x.gn; c0 = band[0]; ho = x.co2 * 1e3 / c0
    s4 = lambda e: slack(e) + grain(m4, (1, .1)) / 2 * x.g4; sn = lambda e: slack(e) + grain(mn, (1, .1, .01)) / 2 * x.gn
    NT = lambda c: ('not testable', nan, nan, c, nan)
    whole = abs(x.co2 - round(x.co2)) < 1e-6
    fuzzy = any(k in str(x.fuel_type).lower() for k in ('fuel gas', 'blast furnace', 'coke oven'))
    kiln = x.src == 'AA-fossil' and 'Kiln' in str(x.unit_type)
    if x.ch4 == 0 and x.n2o == 0:
        if x.yr <= 2013 and no_factor(x): return NT('zero gases; no clear Table C-2 factor in that year')
        e = gas(ho, R[0])
        if e[0] <= 2 and e[1] <= 2: return 'ok', *e, '', ho
        if whole and e[0] < .55 * x.g4 and e[1] < .55 * x.gn: return NT('gases may be rounded to whole tonnes')
        return 'mismatch', *e, 'both gases reported as zero', ho
    if x.n2o > 2 and near(x.n2o / x.g4, x.n2o_mass) and not near(mn, x.n2o_mass, .5):
        return 'mismatch', x.ch4, x.n2o_mass * x.gn, 'nitrous oxide mass converted with the warming potential of methane', m4 * 1e3 / R[0][0]
    imp = lambda F: (m4 * 1e3 / F[0] if F[0] else nan, mn * 1e3 / F[1] if F[1] else nan)
    def fits(F):
        for h in sorted((h for h in imp(F) if h == h), reverse=True):
            e = gas(h, F)
            if abs(x.ch4 - e[0]) <= s4(e[0]) and abs(x.n2o - e[1]) <= sn(e[1]): return h
    ef = lambda h: x.co2 * 1e3 / h if h else nan
    pos = lambda h, m=1.: band[1] / m <= ef(h) <= band[2] * m
    fit = None
    for F in R:
        h = fits(F); e = gas(ho, F)
        if h is None and not (abs(e[0] - x.ch4) <= 2 and abs(e[1] - x.n2o) <= 2): continue
        if (h and pos(h)) or (abs(e[0] - x.ch4) <= 2 and abs(e[1] - x.n2o) <= 2): return ('alt' if F is COAL_ENERGY else 'ok'), *(gas(h, F) if h else e), '', h or ho
        fit = fit or (F, h)
    f0 = R[0]
    if kiln:
        C = rule(x.fuel_type)[0]
        for F in (C, (C[0], 0)):
            h = fits(F)
            if h and pos(h): return 'mismatch', *gas(h, f0), 'Table C-2 factors used where Table AA-2 applies', h
    if x.n2o > 20 and x.ch4 > 2 and not kiln and not (grain(m4, (1, .1)) and grain(mn, (1, .1))) and not any(near(*imp(F), .1) for F in R):
        # methane computed with the nitrous oxide factor and the other way round
        for F in dict.fromkeys(R + [GAS, OIL]):
            h, k = mn * 1e3 / F[0], m4 * 1e3 / F[1] if F[1] else nan
            if near(k, h) and (45 <= ef(h) <= 75 if fuzzy and f0 is not BFG else pos(h)): return 'mismatch', *gas(h, f0), 'methane and nitrous oxide factors swapped' + ('' if F is f0 else ' (natural gas factors)' if F is GAS else ' (fuel gas/oil factors)'), h
    if x.n2o > 2 and x.ch4 > .8 and grain(mn, (1, .1)) * x.gn < x.n2o / 3:
        # both gases follow one other fuel and CO2 agrees; small values carry more rounding
        tol = .03 if x.ch4 > 5 else .08; gasf = f0 is GAS
        best = [(abs(np.log(ef(imp(F)[1]) / c0)), n, F) for n, F in POOL.items() if F not in R and not near(F[0], f0[0], .1) and near(*imp(F), tol)
                and (.88 * c0 < ef(imp(F)[1]) < 1.13 * c0 if gasf else pos(imp(F)[1]))]
        if best:
            _, n, F = min(best, key=lambda t: t[0]); h = imp(F)[1]
            if str(x.fuel_type).lower() == 'coke' and n.startswith('OIL'): return NT('fuel "Coke" with petroleum factors: may be petroleum coke')
            return 'mismatch', *gas(h, f0), f'factors of another fuel: {n}', h
    i4, i_n = imp(f0); a4, an = bool(i4 and i4 == i4 and pos(i4)), bool(i_n and i_n == i_n and pos(i_n))
    if fit:
        F, h = fit; ty = str(x.unit_type)
        if 'Calciner' in ty: return NT('calciner: part of the fuel carbon leaves in the product')
        if pos(h, 1.5): return NT('CO2 and gases differ by less than the uncertainty of the CO2-based heat')
        side = x.side(h)
        if grain(m4, (1, .1)) and grain(mn, (1, .1)) and max(sum(gas(ho, F)), x.ch4 + x.n2o) < 200: return NT('CO2 and gases disagree but the gases are coarsely rounded')
        if side == 'gas':
            ho = x.co2 * 1e3 / x.typical
            if abs(sum(gas(ho, F)) - x.ch4 - x.n2o) < 20: return NT('CO2 and gases disagree but the amount is small')
            k = h / ho; t = next((t for t in (10, 100, 1000) if near(max(k, 1 / k), t, .3)), None)
            w = 'high' if k > 1 else 'low'
            c = f'both gases about {t} times too {w} (unit or decimal slip)' if t else f'both gases too {w} against CO2 and other years'
            return 'mismatch', *gas(ho, F), c, ho
        if side == 'co2': return 'mismatch', nan, nan, 'reported CO2 out of line with both gases and with other years', (h, x.typical)
        if fuzzy or any(k in str(x.unit_name).lower() for k in ('waste gas', 'off gas', 'process gas')): return NT('CO2 per unit of heat unusual; fuel gas composition not published')
        if ty.startswith('K') and any(k in str(x.fuel_type).lower() for k in ('byproduct', 'agricult', 'used oil', 'tires', 'wood')): return NT('kiln alternative fuel: CO2 may be split between fossil and biogenic lines')
        if max(sum(gas(ho, F)), x.ch4 + x.n2o) < 20: return NT('CO2 and gases disagree but the amount is small')
        return 'mismatch', nan, nan, 'CO2 and both gases disagree; which side is wrong is unclear', nan
    if x.ch4 == 0 and an and gas(i_n, f0)[0] > max(3, s4(0)): return 'mismatch', *gas(i_n, f0), 'methane reported as zero', i_n
    if x.n2o == 0 and a4 and gas(i4, f0)[1] > (.55 * x.gn if whole else 3): return 'mismatch', *gas(i4, f0), 'nitrous oxide reported as zero', i4
    # one gas agrees with CO2, the other is off by more than a factor of 2 from it
    if i4 and i_n and i4 == i4 and i_n == i_n:
        q = i4 / i_n; e = gas(i_n, f0) if an else gas(i4, f0)
        if an and not a4 and not .5 < q < 2 and abs(x.ch4 - e[0]) > s4(e[0]):
            c = next((f'methane factor of another fuel: {n}' for n, A in POOL.items() if near(m4 * 1e3 / A[0], i_n)), None)
            c = c or ('methane ten times too high (decimal slip)' if near(q, 10) else 'methane does not fit nitrous oxide and CO2')
            return 'mismatch', *e, c, i_n
        if a4 and not an and not .5 < q < 2 and abs(x.n2o - e[1]) > sn(e[1]):
            c = next((f'nitrous oxide factor of another fuel: {n}' for n, A in POOL.items() if near(mn * 1e3 / A[1], i4)), None)
            return 'mismatch', *e, c or 'nitrous oxide does not fit methane and CO2', i4
        if fuzzy: return NT('the two gases imply different heat inputs; difference small or cannot be attributed')
        e = gas(ho, f0)
        for g, i, j in (('methane', i4, i_n), ('nitrous oxide', i_n, i4)):
            if pos(j, 1.5) and not .2 < i / j < 5: return 'mismatch', *e, f'{g} does not fit the other gas and CO2', ho
    return NT('the two gases imply different heat inputs; difference small or cannot be attributed')

def test_unit(x, R, band):
    """No heat published, CO2 only for the whole unit (CEMS or Part 75)."""
    gas = lambda h, F: (h * F[0] * x.g4 / 1e3, h * F[1] * x.gn / 1e3)
    m4, mn = x.ch4 / x.g4, x.n2o / x.gn
    s4 = lambda e: slack(e) + grain(m4, (1, .1)) / 2 * x.g4; sn = lambda e: slack(e) + grain(mn, (1, .1, .01)) / 2 * x.gn
    NT = lambda c: ('not testable', nan, nan, c, nan)
    if x.ch4 == 0 and x.n2o == 0: return NT('gases zero, no heat input' if x.unit_co2 > 0 else 'all values zero')
    imp = lambda F: (m4 * 1e3 / F[0], mn * 1e3 / F[1])
    for F in R:
        for h in imp(F):
            e = gas(h, F)
            if abs(x.ch4 - e[0]) <= s4(e[0]) and abs(x.n2o - e[1]) <= sn(e[1]):
                if F is COAL_ENERGY and x.n2o > 3: return 'alt', *e, '', h
                if .6 < x.bal < 1.5: return 'ok', *e, '', h
                return NT('the two gases agree; no heat input or usable CO2 to test their size')
    if x.ch4 + x.n2o < 5: return NT('too small to test without heat input')
    f0 = R[0]; i4, i_n = imp(f0); room = x.unit_co2 - (x.unit_imp - x.imp_co2)      # CO2 left for this fuel
    if band and x.unit_co2 > 0:
        # the CO2e value entered as if it were a mass: GWP applied twice
        for F in R:
            a, b = i4 / x.g4, i_n / x.gn
            if F is f0 and near(a, b, .05) and i_n * band[0] / 1e3 > 5 * x.unit_co2 and a * band[0] / 1e3 < 1.6 * x.unit_co2: return 'mismatch', x.ch4 / x.g4, x.n2o / x.gn, 'warming potential applied twice', a
        if room > 0 and .65 < i4 * band[0] / 1e3 / room < 1.5 and .65 < i_n * band[0] / 1e3 / room < 1.5: return NT('the two gases imply different heat inputs; difference small or cannot be attributed')
    if x.ch4 > 2 and x.n2o > 2 and grain(mn, (1, .1)) * x.gn < x.n2o / 3:
        hit = [(abs(np.log(imp(F)[0] / imp(F)[1])), n, F) for n, F in POOL.items() if F not in R and near(*imp(F))]
        if hit:
            _, n, F = min(hit, key=lambda t: t[0]); h = imp(F)[1]
            if h * band[0] / 1e3 < 1.4 * x.unit_co2: return 'mismatch', *gas(h, f0), f'factors of another fuel: {n}', h
    if room > .3 * x.unit_co2 and band:
        k4, kn = i4 * band[0] / 1e3 / room, i_n * band[0] / 1e3 / room; g4, gn = .65 < k4 < 1.5, .65 < kn < 1.5
        if gn and not g4 and not .5 < i4 / i_n < 2:
            e = gas(i_n, f0); c = 'methane reported as zero' if x.ch4 == 0 else 'methane does not fit nitrous oxide and unit CO2'
            if abs(x.ch4 - e[0]) > s4(e[0]): return 'mismatch', *e, c, i_n
        # with nitrous oxide wrong the other fuels' share must still be small
        if g4 and not gn and not (i_n and .5 < i4 / i_n < 2) and (x.unit_imp - x.imp_co2) < .3 * x.unit_co2:
            e = gas(i4, f0); c = 'nitrous oxide reported as zero' if x.n2o == 0 else 'nitrous oxide does not fit methane and unit CO2'
            if abs(x.n2o - e[1]) > sn(e[1]): return 'mismatch', *e, c, i4
    if band and x.unit_co2 > 500:
        top = x.unit_co2 * 1e3 / band[1]; e = gas(top, f0)                 # most heat the unit's CO2 allows
        for g, i, v, t in (('methane', i4, x.ch4, e[0]), ('nitrous oxide', i_n, x.n2o, e[1])):
            if i > 3 * top and v - t > 20: return 'mismatch', min(x.ch4, e[0]), min(x.n2o, e[1]), f'{g} higher than unit CO2 allows', top
    return NT('the two gases imply different heat inputs; difference small or cannot be attributed')

def swapped(r):
    """Two fuels of one CEMS unit whose gases sit on each other's line."""
    r = r.copy()
    for i in r.index[(r.src == 'C-Tier4') & r.cause.str.startswith('factors of another fuel') & (r.imp_co2 > 0)]:
        x = r.loc[i]; F = NAMED[x.cause.split(': ')[1]]
        g = r[(r.src == x.src) & (r.facility_id == x.facility_id) & (r.unit_name == x.unit_name) & (r.yr == x.yr) & (r.index != i)]
        j = [k for k in g.index if (rule(g.fuel_type[k]) or [0])[0] == F and g.imp_co2[k] < .05 * x.unit_co2]
        if len(j) != 1 or not .6 < x.n2o / x.gn / F[1] * co2_band(g.fuel_type[j[0]])[0] / x.unit_co2 < 1.5: continue
        y = r.loc[j[0]]; c = 'gases entered on the line of another fuel of the same unit'
        r.loc[i, ['exp4', 'expn', 'cause']] = [y.ch4, y.n2o, c]
        r.loc[j[0], ['status', 'exp4', 'expn', 'cause', 'confidence']] = ['mismatch', x.ch4, x.n2o, c, x.confidence]
    return r

COMBUSTION = ('MWC', 'CFB', 'OB (', 'S (', 'PCWD', 'PCT', 'PCO', 'OFB', 'BFB', 'PCWW', 'PFB', 'CCCT', 'SCCT', 'IGCC')

def unit_pass(r):
    """Size check: all fuels of a CEMS unit together against its measured CO2."""
    k = ['src', 'facility_id', 'unit_name']; r = r.copy()
    t = r[(r.src == 'C-Tier4') & (r.unit_co2 > 0)]
    u = t.drop_duplicates(k + ['yr']).copy(); u['q'] = u.unit_imp / u.unit_co2
    lone = lambda s: np.array([np.median(np.delete(s, i)) if len(s) > 2 else nan for i in range(len(s))])
    u = u.sort_values(k + ['yr'])
    for c, n in (('unit_co2', 'mu'), ('unit_imp', 'mi'), ('q', 'mq')): u[n] = u.groupby(k)[c].transform(lambda s: lone(s.to_numpy(float)))
    u = u.set_index(k + ['yr'])
    for key, g in t.groupby(k + ['yr']):
        z = u.loc[key]; q = z.q
        if not q == q or 1 / 3 < q < 3 or g.cause.str.contains('line of another').any(): continue
        off = lambda a, b: b == b and b > 0 and not 1 / 3 < a / b < 3
        usual = .6 < z.mq < 1.5
        if z.unit_co2 < 500 or off(z.unit_co2, z.mu) and not q < .05: continue
        if (g.cause == 'warming potential applied twice').any(): continue
        F = {i: rule(f) for i, f in g.fuel_type.items()}; B = {i: co2_band(f) for i, f in g.fuel_type.items()}
        if any(v is None for v in F.values()): continue
        solid = [i for i in F if F[i][0] not in (GAS, OIL, FGAS)]; missing = ''
        if q > 3:
            if not (usual or q > 20): continue
            i = g.imp_co2.idxmax()
        else:
            if not (usual or str(g.unit_type.iloc[0]).startswith(COMBUSTION)): continue
            other = t[(t.facility_id == key[1]) & (t.unit_name == key[2]) & (t.yr != z.name[3]) & (abs(t.yr - z.name[3]) <= 2) & (t.imp_co2 > .2 * t.unit_co2)]
            gone = set(other.fuel_type) - set(g.fuel_type)
            if any('petroleum coke' in str(f).lower() for f in gone) and z.name[3] <= 2016: continue
            if not solid: 
                r.loc[g.index[g.status != 'mismatch'], 'cause'] = 'unit CO2 far above what the listed fuels can give; a fuel may have no record'; continue
            if len(solid) > 1: continue
            i = solid[0]; missing = '; a main fuel of nearby years has no record' if gone else ''
        x = r.loc[i]
        if x.yr <= 2016 and 'petroleum coke' in str(x.fuel_type).lower(): continue
        room = z.unit_co2 - (z.unit_imp - x.imp_co2); room = z.unit_co2 if room <= 0 else room
        f = COAL_ENERGY if x.status in ('permitted alternate', 'alternate, eligibility unclear') else F[i][0]
        h = room * 1e3 / B[i][0]; e4, en = h * f[0] * x.g4 / 1e3, h * f[1] * x.gn / 1e3
        if abs(e4 + en - x.ch4 - x.n2o) < 20: continue
        w = 'high' if q > 3 else 'low'; ks = q if q > 3 else 1 / max(q, 1e-9)
        s10 = next((f' (about {t} times: unit or decimal slip)' for t in (10, 100, 1000) if near(ks, t, .15)), '')
        c = ('published heat input and ' if x.hi_basis == 'published heat input' else '') + f'both gases too {w} against unit CEMS CO2' + (missing or s10)
        r.loc[i, ['status', 'exp4', 'expn', 'cause', 'confidence']] = ['mismatch', e4, en, c, 'indirect']
        if not x.hi > 0: r.loc[i, 'hi_basis'] = 'unit CEMS CO2 / default factor'
    return r

def cems_history(r):
    """CEMS CO2 that collapses against the unit's other years although the unit ran and nothing else at the site took its place."""
    r = r.copy(); k = ['facility_id', 'unit_name']
    u = r[(r.src == 'C-Tier4') & (r.hours > 0)].drop_duplicates(k + ['yr'])
    for key, g in u.groupby(k):
        for i, x in g.iterrows():
            o = g[(g.yr != x.yr) & (g.unit_co2 > 1000)]
            if len(o) < 3 or x.unit_co2 <= 0: continue
            want = (o.unit_co2 / o.hours).median() * x.hours; near3 = o.loc[(o.yr - x.yr).abs().sort_values().index[:3]]
            rest = (near3.fac_co2 - near3.unit_co2).median(); bal = o.bal.replace(np.inf, nan).median()
            if not (x.unit_imp > 0 and .3 < x.unit_imp * bal / want < 3): continue        # the unit's own gases must contradict the low CO2
            want = x.unit_imp * bal
            if want < 5000 or x.unit_co2 > want / 50 or x.hours < 2000: continue
            if (x.fac_co2 - x.unit_co2) - rest > .3 * want: continue      # booked under another unit or tier that year
            j = r.index[(r.src == 'C-Tier4') & (r.facility_id == key[0]) & (r.unit_name == key[1]) & (r.yr == x.yr)]; j = r.loc[j].imp_co2.fillna(0).idxmax()
            f = want / x.unit_co2; c = 'unit CEMS CO2 far below what its gases and other years show' + (' (about 1000 times: likely thousand tonnes)' if 500 < f < 2000 else '')
            r.loc[j, ['status', 'cause', 'confidence', 'gap_co2']] = ['mismatch', c, 'indirect', want - x.unit_co2]
            if r.at[j, 'cause'] == c and r.at[j, 'exp4'] == r.at[j, 'exp4']: r.loc[j, ['exp4', 'expn']] = nan
    return r

def zero_units(r):
    """Subpart D units that report CO2 but no heat input and no gas for any fuel."""
    r = r.copy(); k = ['facility_id', 'unit_name', 'yr']
    d = r[(r.src == 'D') & (r.unit_co2 > 1000)]
    for key, g in d.groupby(k):
        if not (g.unit_zero.iloc[0] and g.fac_short.iloc[0]): continue
        c = [(rule(f)[0][0] * 25 + rule(f)[0][1] * 298) / co2_band(f)[0] if rule(f) and co2_band(f) else nan for f in g.fuel_type]
        if np.isnan(c).any(): continue
        i = g.index[int(np.argmin(c))]; x = r.loc[i]; f = COAL_ENERGY if rule(x.fuel_type)[0] is COAL else rule(x.fuel_type)[0]
        h = x.unit_co2 * 1e3 / co2_band(x.fuel_type)[0]
        r.loc[i, ['status', 'exp4', 'expn', 'cause', 'confidence', 'hi_basis']] = ['mismatch', h * f[0] * x.g4 / 1e3, h * f[1] * x.gn / 1e3,
            'unit reports CO2 but no heat input, methane or nitrous oxide' + ('' if len(g) == 1 else ' (lowest-emitting fuel assumed)'), 'indirect', 'unit CO2 / default factor']
        r.loc[i, 'hi'] = h
    return r

def no_factor(x):
    """Fuels without a clear Table C-2 row in that year: petroleum coke until RY2016, fuel gas and propane gas until RY2013."""
    f = str(x.fuel_type).lower()
    return (('petroleum coke' in f or 'plastic' in f or f == 'coke') and x.yr <= 2016) or (any(k in f for k in ('fuel gas', 'propane gas')) and x.yr <= 2013)

class X:
    """Row plus the history of the same unit and fuel."""
    def __init__(s, x, H): s.__dict__.update(x._asdict()); s._H = H
    def side(s, h):
        """Compare CO2 and gas-implied heat with the median of the other years of this unit and fuel."""
        a = s._H.get((s.src, s.facility_id, s.unit_name, s.fuel_type), []); yrs = [y for y, _, _ in a]
        if yrs.count(s.yr) > 1: return ''                                  # several streams share the name
        g = [(c, i) for y, c, i in a if yrs.count(y) == 1 and y != s.yr and c > 0 and i > 0]
        if len(g) < 2: return ''
        c, i = np.median([a[0] for a in g]), np.median([a[1] for a in g])
        oc, oi = abs(np.log(s.co2 / c)), abs(np.log(h / i))
        if any(np.percentile([a[j] for a in g], 75) > 3 * np.percentile([a[j] for a in g], 25) for j in (0, 1)): return ''   # history too unsteady
        typical = np.median([a[0] * 1e3 / a[1] for a in g]); b = co2_band(s.fuel_type)
        if not b[1] / 1.5 < typical < b[2] * 1.5: return ''
        s.typical = typical
        far = lambda v, j: v > 2 * max(a[j] for a in g) or v < min(a[j] for a in g) / 2      # outside anything this unit ever showed
        k = abs(np.log10(h * typical / s.co2 / 1e3)); slip = round(k) in (1, 2, 3) and abs(k - round(k)) < .05
        if not (far(h, 1) if oi > oc else far(s.co2, 0)) and not (slip and oi > oc): return ''
        if oi > np.log(3) and oc < np.log(2.5) and oi > 2 * oc: return 'gas'
        if oc > np.log(3) and oi < np.log(2.5) and oc > 2 * oi: return 'co2'
        return ''

def audit(r):
    r = r.copy(); sar = r.yr <= 2012
    r['g4'] = np.where(sar, 21, 25); r['gn'] = np.where(sar, 310, 298)
    R0 = r.fuel_type.map(rule); band = r.fuel_type.map(co2_band)
    f4 = pd.Series([a[0][0] if a else nan for a in R0], r.index); fn = pd.Series([a[0][1] if a else nan for a in R0], r.index)
    cf = pd.Series([b[0] if b else nan for b in band], r.index)
    hn = r.n2o / r.gn / fn * 1e3
    r['imp_co2'] = np.where(r.n2o == 0, 0, hn * cf / 1e3)
    g = r.groupby(['src', 'facility_id', 'unit_name', 'yr'])
    r['unit_imp'] = g.imp_co2.transform(lambda s: s.sum(skipna=False)); r['bal'] = r.unit_co2 / r.unit_imp; r['nf'] = g.yr.transform('size')
    H = {}
    for k, y, c, i in zip(zip(r.src, r.facility_id, r.unit_name, r.fuel_type), r.yr, r.co2, hn): H.setdefault(k, []).append((y, c, i))
    out = []
    for x in r.itertuples():
        R, b = accepted(x); basis = x.hi_basis; h = x.hi; conf = 'direct'; nt = lambda c: ('not testable', nan, nan, c, basis, h, '')
        if x.src == 'AA-liquor' and R is None: out.append(nt('no gas or no heat basis published')); continue
        if R is None: out.append(nt('fuel has no default factor (blend, other or unnamed)')); continue
        if x.ch4 != x.ch4 or x.n2o != x.n2o: out.append(nt('gas value missing')); continue
        if 'fuel gas' in str(x.unit_name).lower() and R[0] is GAS: R = [GAS, FGAS]
        if x.hi > 0: s, e4, en, c = test_direct(x, R)
        else:
            x = X(x, H); conf = 'indirect'
            if x.co2 > 0 and b: (s, e4, en, c, h), basis = test_indirect(x, R, b), 'CO2 / default factor'
            elif x.src in ('C-Tier4', 'D'): (s, e4, en, c, h), basis = test_unit(x, R, b), 'gas ratio and unit CO2'
            else: s, e4, en, c = 'not testable', nan, nan, 'all values zero' if x.ch4 + x.n2o == 0 else 'no heat input and no CO2'
        if s == 'mismatch' and no_factor(x) and (x.ch4 == 0 or 'gas' not in str(x.fuel_type).lower()): s, e4, en, c = 'not testable', nan, nan, 'no clear Table C-2 factor for this fuel in that year'
        if s == 'alt':
            s = 'ok' if e4 * 10 <= 1 else 'permitted alternate' if x.src == 'D' else 'alternate, eligibility unclear'
        out.append((s, e4, en, c, basis, h, conf if s != 'not testable' else ''))
    r[['status', 'exp4', 'expn', 'cause', 'hi_basis', 'hi', 'confidence']] = pd.DataFrame(out, index=r.index)
    # Tier 4: if the gases agree with CEMS CO2 and the published heat does not, the heat input is the odd one out
    w = (r.src == 'C-Tier4') & (r.cause == 'heat input and gases disagree by one common ratio') & r.bal.between(.85, 1.15) & (r.imp_co2 > .5 * r.unit_co2)
    r.loc[w, 'cause'] = 'published heat input out of line; gases agree with unit CEMS CO2'; r.loc[w, ['exp4', 'expn']] = nan
    # a unit CO2 that is itself far below other years cannot serve as a limit
    for i in r.index[r.cause.str.contains('than unit CO2 allows')]:
        x = r.loc[i]; o = r[(r.src == x.src) & (r.facility_id == x.facility_id) & (r.unit_name == x.unit_name) & (r.yr != x.yr)].drop_duplicates('yr').unit_co2
        if x.unit_co2 < .3 * o[o > 0].median(): r.loc[i, ['status', 'cause', 'exp4', 'expn']] = ['not testable', 'the two gases imply different heat inputs and the unit CO2 is out of line too', nan, nan]
    # Tier 3 carbon balance
    r['gap_co2'] = nan
    d = r.co2_calc - r.co2; off = (d.abs() > 100) & (d.abs() > .05 * r.co2_calc)
    r.loc[r.co2_calc.notna(), 'gap_co2'] = 0.; r['co2_arith'] = d.where(off)
    for i in r.index[off]:
        x = r.loc[i]; ok = lambda c: .5 < c * 1e3 / (hn[i] * cf[i]) < 1.6
        if 'Calciner' in str(x.unit_type): r.loc[i, 'gap_co2'] = nan; continue
        fz = any(k in str(x.fuel_type).lower() for k in ('fuel gas', 'blast furnace', 'coke oven'))
        if not fz and hn[i] > 0 and ok(x.co2) and not ok(x.co2_calc): t = 'published fuel or carbon input out of line; gases agree with reported CO2'; r.loc[i, 'gap_co2'] = nan
        elif ok(x.co2_calc): t = 'reported CO2 does not follow from published fuel and carbon content'; r.loc[i, 'gap_co2'] = d[i]
        else: t = 'reported CO2, gases and published fuel data do not fit each other; which is wrong is unclear'; r.loc[i, 'gap_co2'] = nan
        if x.status != 'mismatch': r.loc[i, ['status', 'cause', 'exp4', 'expn', 'confidence']] = ['mismatch', t, nan, nan, 'direct']
    for i in r.index[r.cause == 'reported CO2 out of line with both gases and with other years']:
        h, typical = r.at[i, 'hi']; want = h * typical / 1e3; r.at[i, 'hi'] = nan
        o = r[(r.facility_id == r.at[i, 'facility_id']) & (r.yr != r.at[i, 'yr'])].drop_duplicates('yr').fac_co2.dropna()
        if len(o) and r.at[i, 'co2'] > 3 * want and r.at[i, 'co2'] < 2 * o.max():      # may hold the CO2 of other units of the site
            r.at[i, 'cause'] = 'CO2 and both gases disagree; which side is wrong is unclear'; continue
        if .7 < r.at[i, 'u123'] / want < 1.4: r.at[i, 'cause'] = 'CO2 on the fuel line does not match the unit total, which fits the gases'
        else: r.at[i, 'gap_co2'] = want - r.at[i, 'co2']
    r['hi'] = r.hi.astype(float)
    return zero_units(cems_history(unit_pass(swapped(r))))

def finish(r):
    r = r.copy()
    r['gap25'] = np.where(r.status == 'mismatch', (r.exp4 - r.ch4) / r.g4 * 25 + (r.expn - r.n2o) / r.gn * 298, np.nan)
    r['alt_gap25'] = np.where(r.status.isin(['permitted alternate', 'alternate, eligibility unclear']), r.ch4 / r.g4 * 25 * 10, np.nan)   # what 0.011 instead of 0.001 kg CH4/mmBtu would add
    nt = r.status == 'not testable'; r.loc[nt, ['exp4', 'expn']] = np.nan
    r['confidence'] = np.where(nt, '', r.confidence)
    first = ['src', 'facility_id', 'facility_name', 'yr', 'unit_name', 'unit_type', 'fuel_type', 'fuel_type_other', 'fuel_type_blend', 'hi', 'hi_basis', 'ch4', 'n2o', 'co2',
             'exp4', 'expn', 'status', 'cause', 'gap25', 'gap_co2', 'confidence', 'alt_gap25', 'unit_co2', 'co2_calc', 'nf', 'bal']
    return r[first]

def no_fuel_rows(d):
    """Subpart D units with Part 75 CO2 but no fuel record at all: no gas was reported and none can be recomputed."""
    k = ['facility_id', 'yr', 'unit_name']; ren = {'reporting_year': 'yr'}
    e = pd.read_pickle(d + '/D_CONFIGURATION_LEVEL_INFO.pkl').rename(columns=ren); e['unit_co2'] = num(e.part_75_co2_emissions_mtons)
    f = pd.read_pickle(d + '/D_FUEL_LEVEL_INFORMATION.pkl').rename(columns=ren)
    e = e[(e.unit_co2 > 1000)].merge(f[k].drop_duplicates(), how='left', on=k, indicator=True); e = e[e._merge == 'left_only']
    e = e.assign(src='D', status='not testable', cause='unit reports CO2 but has no fuel record, so no methane or nitrous oxide', facility_id=num(e.facility_id), yr=num(e.yr), confidence='', hi_basis='')
    return e

if __name__ == '__main__':
    d = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else HERE + '/result.pkl'; aa = sys.argv[3] if len(sys.argv) > 3 else HERE + '/dl'
    r = load(d, aa); assert '--open-holdout' in sys.argv or not r.facility_id.map(held_out).any(), 'held-out facility in input'
    r = finish(audit(r)); n = no_fuel_rows(d)
    pd.concat([r, n.reindex(columns=r.columns)], ignore_index=True).to_pickle(out)
