"""Recompute Subpart C Tier 1 and Tier 2 fuel records from their own inputs.

heat input (mmBtu) = fuel quantity x HHV (or therms x 0.1, or billed mmBtu) when published,
                     else reported CO2 / Table C-1 CO2 factor
CO2 = heat x Table C-1 factor; CH4, N2O = heat x Table C-2 factor (kg/mmBtu / 1000 = t)
Factor versions: EPA GHG Emission Factors Hub files of 2011, 2014, 2015, 2018 and 2024.
Usage: python3 -I tier12.py DATA_DIR OUT.pkl
"""
import sys, time
import numpy as np, pandas as pd
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from engine import COAL, COAL_ENERGY, GAS, OIL, FGAS, MSW, WOOD, BIOGAS, BIOLIQ, BFG, COG, NAMED

# fuel (lower case) -> (HHV versions in mmBtu per published unit, CO2 factor versions in kg/mmBtu, first = current)
T1 = {
 'anthracite': ((25.09,), (103.69, 103.54)), 'bituminous': ((24.93,), (93.28, 93.40)),
 'subbituminous': ((17.25,), (97.17, 97.02)), 'lignite': ((14.21,), (97.72, 96.36)),
 'mixed (commercial sector)': ((21.39,), (94.27, 95.26)), 'mixed (electric power sector)': ((19.73,), (95.52, 94.38)),
 'mixed (industrial coking)': ((26.28,), (93.90, 93.65)), 'mixed (industrial sector)': ((22.35,), (94.67, 93.91)),
 'coal coke': ((24.8,), (113.67, 102.04)), 'coke': ((24.8,), (113.67, 102.04)),
 'municipal solid waste': ((9.95,), (90.7,)), 'petroleum coke': ((30.0,), (102.41,)), 'plastics': ((38.0,), (75.0,)),
 'tires': ((28.0, 26.87), (85.97,)), 'agricultural byproducts': ((8.25,), (118.17,)), 'peat': ((8.0,), (111.84,)),
 'solid byproducts': ((10.39, 25.83), (105.51,)), 'wood and wood residuals': ((17.48, 15.38), (93.8,)),
 'wood and wood residuals (dry basis)': ((17.48, 15.38), (93.8,)),
 'natural gas (weighted u.s. average)': ((.001026, .001028), (53.06, 53.02)), 'blast furnace gas': ((.000092,), (274.32,)),
 'coke oven gas': ((.000599,), (46.85,)), 'fuel gas': ((.001388,), (59.0, 66.72)), 'propane gas': ((.002516,), (61.46,)),
 'landfill gas': ((.000485, .000841), (52.07,)), 'other biomass gases': ((.000655, .000841), (52.07,)),
 'biogas (captured methane)': ((.000841,), (52.07,)), 'asphalt and road oil': ((.158,), (75.36,)),
 'aviation gasoline': ((.12,), (69.25,)), 'butane': ((.103, .101), (64.77, 65.15)), 'butylene': ((.105, .103), (68.72, 67.73)),
 'crude oil': ((.138,), (74.54, 74.49)), 'distillate fuel oil no. 1': ((.139,), (73.25,)),
 'distillate fuel oil no. 2': ((.138,), (73.96,)), 'distillate fuel oil no. 4': ((.146,), (75.04,)),
 'ethane': ((.068, .069), (59.6, 62.64)), 'ethylene': ((.058, .1), (65.96, 67.43)), 'heavy gas oils': ((.148,), (74.92,)),
 'isobutane': ((.099, .097), (64.94, 64.91)), 'isobutylene': ((.103,), (68.86, 67.74)), 'kerosene': ((.135,), (75.2,)),
 'kerosene-type jet fuel': ((.135,), (72.22,)), 'liquefied petroleum gases (lpg)': ((.092,), (61.71, 62.98)),
 'lubricants': ((.144,), (74.27,)), 'motor gasoline': ((.125,), (70.22,)), 'naphtha (<401 deg f)': ((.125,), (68.02,)),
 'natural gasoline': ((.11,), (66.88, 66.83)), 'other oil (>401 deg f)': ((.139,), (76.22,)), 'pentanes plus': ((.11,), (70.02,)),
 'petrochemical feedstocks': ((.125, .129), (71.02, 70.97)), 'propane': ((.091,), (62.87, 61.46)),
 'propylene': ((.091,), (67.77, 65.95)), 'residual fuel oil no. 5': ((.14,), (72.93,)), 'residual fuel oil no. 6': ((.15,), (75.1,)),
 'special naphtha': ((.125,), (72.34,)), 'unfinished oils': ((.139,), (74.54, 74.49)), 'used oil': ((.138, .135), (74.0,)),
 'biodiesel': ((.128,), (73.84,)), 'biodiesel (100%)': ((.128,), (73.84,)), 'ethanol': ((.084,), (68.44,)), 'ethanol (100%)': ((.084,), (68.44,)),
 'rendered animal fat': ((.125,), (71.06,)), 'vegetable oil': ((.12,), (81.55,)),
}
COALS = ('anthracite', 'bituminous', 'subbituminous', 'lignite', 'mixed (', 'coal coke', 'coke')

def c2(f, yr):
    """Table C-2 (CH4, N2O) sets legitimate for a fuel in a year."""
    if f == 'coke oven gas': return [COG]
    if f.startswith(COALS): return [COAL]
    if f in ('petroleum coke', 'plastics'): return [OIL, MSW]   # solids in some EPA tables, but every 2017-2023 record uses the petroleum pair
    if f in ('municipal solid waste', 'tires', 'agricultural byproducts', 'peat', 'solid byproducts'): return [MSW]
    if f.startswith('wood'): return [WOOD, MSW] if yr <= 2013 else [WOOD]   # Table C-2 changed for report year 2013
    if f.startswith('natural gas ('): return [GAS]
    if f == 'blast furnace gas': return [BFG]
    if f == 'fuel gas': return [FGAS, GAS, BFG] if yr <= 2013 else [FGAS]   # no own row in Table C-2 before the 2013 rule
    if f == 'propane gas': return [OIL, GAS, BFG] if yr <= 2016 else [OIL]
    if f in ('landfill gas', 'other biomass gases', 'biogas (captured methane)'): return [BIOGAS]
    if f.startswith(('biodiesel', 'ethanol')) or f in ('rendered animal fat', 'vegetable oil'): return [BIOLIQ]
    return [OIL]

# Fuels Table C-2 did not name (EPA, 2010 response to comments: CH4 and N2O not required). Fuel gas got a row in the
# 2013 amendments; that table still did not name the other three, the December 2016 rule (from report year 2017) did.
NO_FACTOR_UNTIL = {'fuel gas': 2013, 'petroleum coke': 2016, 'plastics': 2016, 'propane gas': 2016}

GWPS = [(21, 310), (25, 298), (28, 265)]
SLIPS = (1e-6, 1e-3, 1e-2, .1, 10, 1e2, 1e3, 1e6, 97.5, 1 / 97.5)      # 97.5 scf of natural gas = 1 therm
near = lambda a, b, t=.05: b > 0 and abs(a / b - 1) <= t
dec = lambda s: len(s.split('.')[1].rstrip('0')) if isinstance(s, str) and '.' in s else 0

def unit(s, v, n):
    """Half a unit in the last published digit. Trailing zeros are lost, so 0.1 may be a one-digit value."""
    if v == 0: return .5 * 10 ** -n
    return .5 * 10 ** -min(max(dec(s), 0), n)

def gwp(yr, m4, mn, e4, en, u4, un):
    """GWP pair behind the CO2e columns; the year's own pair unless mass and CO2e exclude it."""
    own = (21, 310) if yr <= 2012 else (25, 298)
    fit = lambda g: ((not (m4 == m4 and e4 == e4) or abs(e4 / g[0] - m4) <= u4 + .06 / g[0] + .01 * m4)
                     and (not (mn == mn and en == en) or abs(en / g[1] - mn) <= un + .06 / g[1] + .01 * mn))
    for g in [own] + [g for g in GWPS if g != own]:
        if fit(g): return g, True
    return own, False

def slip(r):
    for k, w in ((.1, 'ten times too low'), (10, 'ten times too high'), (.01, '100 times too low'), (100, '100 times too high'),
                 (1e-3, '1,000 times too low'), (1e3, '1,000 times too high')):
        if near(r, k, .04): return w
    return None

def gases(hi, F, m4, mn, u4, un):
    """Best factor set, expected masses and which gases miss: beyond 5% and beyond 1 t CO2e plus rounding."""
    def t(f):
        e4, en = hi * f[0] / 1e3, hi * f[1] / 1e3
        t4, tn = max(1 / 25, .05 * e4) + u4 + .002, max(1 / 298, .05 * en) + un + .0002
        return abs(m4 - e4) * 25 + abs(mn - en) * 298, e4, en, abs(m4 - e4) > t4, abs(mn - en) > tn, f
    if F[0] is COAL:      # the note under Table C-2 allows 0.001 kg CH4/mmBtu on coal for "Energy Industry" users
        a, b = t(COAL), t(COAL_ENERGY)
        return b if a[3] and not b[3] else a
    return min((t(f) for f in F), key=lambda z: (z[3] + z[4], z[0]))

# complete fuels (CO2, CH4 and N2O factors) used to spot a wrong fuel name
WHOLE = {'natural gas': (53.06,) + GAS, 'fuel gas': (59.0,) + FGAS, 'distillate oil': (73.96,) + OIL, 'residual oil': (75.1,) + OIL,
         'propane': (62.87,) + OIL, 'bituminous coal': (93.28,) + COAL, 'subbituminous coal': (97.17,) + COAL, 'municipal waste': (90.7,) + MSW,
         'agricultural byproducts': (118.17,) + MSW, 'solid byproducts': (105.51,) + MSW, 'tires': (85.97,) + MSW,
         'wood with the factors before 2013': (93.8,) + MSW, 'anthracite': (103.69,) + COAL, 'lignite': (97.72,) + COAL, 'coke': (113.67,) + COAL,
         'wood': (93.8,) + WOOD, 'biogas': (52.07,) + BIOGAS, 'coke oven gas': (46.85,) + COG}

def other_fuel(f, co2, m4, mn):
    if not co2 > 0: return None
    if f == 'natural gasoline' and mn > 0 and near(m4 / co2, GAS[0] / 53.06, min(.02 + .006 / max(m4, .001), .4)) \
       and near(mn / co2, GAS[1] / 53.06, min(.02 + .0006 / mn, .4)): return 'natural gas'
    if m4 < .1 or mn < .01: return None
    for n, (e, a, b) in WHOLE.items():
        if near(m4 / co2, a / e, .015 + .005 / m4) and near(mn / co2, b / e, .015 + .0005 / mn): return n

def gas_cause(f, yr, hi, F, m4, mn, e4, en, b4, bn):
    f4, fn = m4 / hi * 1e3, mn / hi * 1e3
    r4, rn = m4 / e4, mn / en
    if m4 == 0 and mn == 0: return 'both gases reported as zero'
    if b4 and m4 == 0 and not bn: return 'methane reported as zero'
    if bn and mn == 0 and not b4: return 'nitrous oxide reported as zero'
    if f.startswith('wood') and yr > 2013 and near(f4, MSW[0], .04) and near(fn, MSW[1], .04): return 'superseded wood factors (before the 2013 rule)'
    loose = min(.06 + (.005 / m4 if m4 else 1) + (.0005 / mn if mn else 1), .15)     # rounding of small masses
    if b4 and not bn and abs(rn - 1) < abs(rn - r4) and 'proposed' in single(0, f4, r4, F): return single(0, f4, r4, F)
    if near(r4, rn, loose) and .8 < r4 < 1.25: return 'CO2 and gases disagree by one common ratio'
    hit = [n for n, v in NAMED.items() if near(f4, v[0], .065) and near(fn, v[1], .065)]
    if hit: return f'factors of another fuel: {hit[0]}'
    if b4 and bn:
        s4, sn = slip(r4), slip(rn)
        if s4 and s4 == sn: return f'both gases {s4} (decimal slip)'
        if near(r4, 21, .04) and near(rn, 310, .04) or near(r4, 25, .04) and near(rn, 298, .04): return 'mass columns hold CO2e values (GWP applied twice)'
        if near(r4, rn, .06): return 'CO2 and gases disagree by one common ratio'
        if near(f4, F[1], .06) and near(fn, F[0], .06): return 'methane and nitrous oxide swapped'
        a, b = single(0, f4, r4, F), single(1, fn, rn, F)
        return f'{a}; {b}' if not ('no simple cause' in a and 'no simple cause' in b) else 'both gases differ, no simple cause found'
    if near(r4, rn, loose) and not (slip(r4) and slip(rn)): return 'CO2 and gases disagree by one common ratio'
    return single(0, f4, r4, F) if b4 else single(1, fn, rn, F)

def single(j, x, r, F):
    g = ('methane', 'nitrous oxide')[j]
    if r == 0: return f'{g} reported as zero'
    names = [n for n, v in NAMED.items() if near(x, v[j], .04) and not .8 < r < 1.25]
    s = slip(r)
    if s and names:                                     # both explain it: keep the closer one
        off = min(abs(np.log(r / k)) for k in (.1, 10, .01, 100, 1e-3, 1e3))
        if abs(np.log(x / NAMED[names[0]][j])) < off - .02: s = None
    if s: return f'{g} factor {s} (decimal slip)'
    if j == 0 and (F[0] == .001 and near(x, .0009, .03) or F[0] == .011 and near(x, .01, .03)): return 'methane factor of the 2009 proposed rule'
    if names: return f'{g} factor of another fuel: {names[0]}'
    if j == 1 and near(x, F[0], .06): return 'nitrous oxide computed with the methane factor'
    if any(near(r, 1 / k, .04) for k in ((21, 25), (310, 298))[j]): return f'{g} divided by its GWP'
    if any(near(r, k, .04) for k in ((21, 25), (310, 298))[j]): return f'{g} mass holds the CO2e value'
    return f'{g} differs, no simple cause found'

COLS = ['hi', 'hi_basis', 'exp4', 'expn', 'status', 'cause', 'gap25', 'confidence', 'gap_co2', 'co2_exp', 'gwp4', 'gwpn', 'ch4_t', 'n2o_t']

def one(x):
    nan = np.nan
    f = str(x.fuel_type).lower()
    nt = lambda why, hi=nan, basis='': (hi, basis, nan, nan, 'not testable', why, nan, '', nan, nan, nan, nan, nan, nan)
    if x.fuel_type is None or f in ('nan', 'none') or x.other == x.other and x.other is not None: return nt('blend or other fuel: no EPA default factor')
    if f not in T1: return nt('fuel not in Table C-1')
    HV, EF = T1[f]; F = c2(f, x.yr)
    if x.yr > 2013: HV, EF = HV[:1], EF[:1]             # older table versions only for report years up to 2013
    if (x.m4 >= 1 or x.m4 == x.mn == 0 and x.en > 5) and x.m4 == round(x.m4) and x.mn == round(x.mn) and dec(x.s4) == 0 and x.co2 > 0:
        h = x.co2 / EF[0] * 1e3; z = F[0]                     # both masses typed as whole tonnes: consistent, but rounding hides any error
        if abs(x.mn - h * z[1] / 1e3) <= 1 and abs(x.m4 - h * z[0] / 1e3) <= 1 and x.mn < 5: return nt('gases rounded to whole tonnes')
    u4, un = unit(x.s4, x.m4, 2), unit(x.sn, x.mn, 3)
    (g4, gn), same = gwp(x.yr, x.m4, x.mn, x.e4, x.en, u4, un)
    # best mass estimate: CO2e column / GWP (finer rounding) when it agrees with the mass column
    m4 = x.e4 / g4 if same and x.e4 == x.e4 else x.m4; mn = x.en / gn if same and x.en == x.en else x.mn
    if m4 != m4: m4 = x.e4 / g4
    if mn != mn: mn = x.en / gn
    # direct heat input
    hd = []; note = ''
    odd = x.tier == 2 and not (100 < x.hhv < 5000 and not isinstance(x.hu, str)) and x.q2 > 0 and x.hhv > 0 and not .2 < x.hhv / HV[0] < 5
    if x.therm > 0: hd = [x.therm * .1]
    elif x.mmbtu > 0: hd = [x.mmbtu]
    elif x.tier == 1 and x.q1 > 0: hd = [x.q1 * h for h in HV]
    elif x.tier == 2 and x.q2 > 0 and x.hhv > 0: hd = [x.q2 * x.hhv * (1e-6 if HV[0] < .01 and 100 < x.hhv < 5000 and not isinstance(x.hu, str) else 1)]   # Btu/scf, no unit published
    co2 = x.co2
    if not hd and co2 == 0 and not (m4 > 0 or mn > 0): return nt('all values zero (no fuel use reported)')
    if not hd and not co2 > 0: return nt('no CO2 and no fuel quantity to compare with')
    if m4 != m4 or mn != mn:
        if not hd or co2 != co2: return nt('methane or nitrous oxide left blank')
    hc = [co2 / e * 1e3 for e in EF] if co2 > 0 else []
    if f == 'municipal solid waste' and hc: hc += [hc[0] / .6, hc[0] / .4]    # only the biogenic (default 60%) or fossil part listed
    pick = lambda hs: min(hs, key=lambda h: (lambda z: (z[3] + z[4], round(z[0], 6)))(gases(h, F, m4, mn, u4, un)))
    basis, conf, cause0, gapc, cx = 'from CO2', 'indirect', '', nan, nan
    if hd:
        pairs = [(h, e, h * e / 1e3) for h in hd for e in EF]
        h, e, cx = min(pairs, key=lambda p: abs(p[2] - (co2 if co2 == co2 else 0)))
        if co2 != co2 or co2 <= 0: h, e, cx = pairs[0]
        cv = co2 if co2 == co2 else 0.
        hi, basis, conf = h, 'fuel x HHV', 'direct'; gapc = cx - cv
        if abs(gapc) > max(5, .05 * cx):
            if m4 != m4 or mn != mn: return nt('methane or nitrous oxide left blank')
            zd = gases(h, F, m4, mn, u4, un); okd = not (zd[3] or zd[4]) 
            hcb = pick(hc) if hc else None
            zc = gases(hcb, F, m4, mn, u4, un) if hc else None; okc = zc is not None and not (zc[3] or zc[4])
            strong = max(zd[1] * 25, zd[2] * 298) >= 1.2
            ratio = cv / cx
            if f.startswith('wood') and ratio < 1 and cv > 0: hi, basis, conf, gapc, cx = hcb, 'from CO2', 'indirect', nan, nan   # wet weight, default HHV is dry
            elif f == 'municipal solid waste' and (near(ratio, .6, .03) or near(ratio, .4, .03)): gapc = nan; cx = nan
            elif cv > 0 and any(near(ratio, k, .04) for k in SLIPS) and (okc or not strong):
                hi, basis, conf, gapc = hcb, 'from CO2', 'indirect', 0.; cause0 = 'fuel quantity or heating value published in another unit'
            elif odd and cv > 0: hi, basis, conf, gapc, cx = hcb, 'from CO2', 'indirect', nan, nan   # heating value not usable
            elif cv == 0 and m4 == 0 and mn == 0: cause0 = 'all emissions zero although fuel was burned'
            elif cv == 0: cause0 = 'CO2 reported as zero'
            elif okd and not okc and strong: cause0 = 'CO2 does not follow from the fuel (CH4 and N2O do)'
            elif okc and not okd: cause0 = 'fuel input and all emissions disagree by one common ratio'
            else: cause0 = 'CO2 does not match fuel x HHV'
        else: gapc = gapc if abs(gapc) > 5 else 0.
        if m4 != m4 or mn != mn: return nt('methane or nitrous oxide left blank')
    else: hi = pick(hc)
    _, e4, en, b4, bn, F1 = gases(hi, F, m4, mn, u4, un)
    big = max(e4 * 25, en * 298) >= 1.2
    gap = (e4 - m4) * 25 + (en - mn) * 298
    cause = cause0
    if not cause and (b4 or bn) and basis == 'from CO2':
        w = other_fuel(f, co2, m4, mn)     # either the fuel name or all three factors are wrong; no gap is claimed
        if w: cause = f'CO2, CH4 and N2O all fit another fuel: {w}'; gap = 0.
    if not cause and not same:
        # mass and CO2e columns contradict each other
        a4, an = x.e4 / g4, x.en / gn
        if abs(a4 - m4) * 25 > max(1, .05 * m4 * 25) or abs(an - mn) * 298 > max(1, .05 * mn * 298):
            miss = lambda p, q: abs(p - e4) * 25 + abs(q - en) * 298
            ma, mm = miss(a4, an), miss(m4, mn); ok = max(1, .06 * (e4 * 25 + en * 298))
            cause = ('CO2e column wrong, mass column fits the fuel' if mm <= ok and mm <= ma else
                     'mass column wrong, CO2e column fits the fuel' if ma <= ok else 'mass and CO2e columns disagree, neither fits the fuel')
            gap = (e4 - a4) * 25 + (en - an) * 298
    if (cause == '' and (b4 or bn) and m4 == 0 and mn == 0 and x.s4 == '0' and x.sn == '0' and x.co2 == round(x.co2) and x.yr <= 2013
            and e4 < .5 and en < .5): return nt('gases rounded to whole tonnes', hi, basis)     # typed as 0 next to a whole-tonne CO2
    if not cause and (b4 or bn): cause = gas_cause(f, x.yr, hi, F1, m4, mn, e4, en, b4, bn)
    alt = F1 is COAL_ENERGY and hi * .01 * 25 / 1e3 > 1
    if cause and not cause0 and (b4 or bn) and x.yr <= NO_FACTOR_UNTIL.get(f, 0): return nt('fuel had no named Table C-2 factor in that year', hi, basis)
    if cause: st = 'mismatch'
    elif alt:
        st = 'permitted alternate' if str(x.naics).startswith('2211') else 'alternate, eligibility unclear'
        cause = 'coal methane factor near 0.001 instead of 0.011 kg/mmBtu'
    elif basis == 'fuel x HHV' and cx == cx and cx > 5: st = 'ok'
    elif big: st = 'ok'
    else: return nt('too small: expected gases below rounding and 1 t CO2e', hi, basis)
    if cause0.startswith('fuel quantity or'): gap = 0. if not (b4 or bn) else gap
    return (hi, basis, e4 * g4, en * gn, st, cause, gap, conf, gapc, cx, g4, gn, m4, mn)

def load(d):
    c = pd.read_pickle(d + '/C_FUEL_LEVEL_INFORMATION.pkl').reset_index(drop=True)
    c['row'] = c.index                                  # position in the pickle, to find the raw row again
    c = c[~c.drop(columns='row').duplicated()]
    num = lambda s: pd.to_numeric(s, errors='coerce'); P = []
    for t in (1, 2):
        g = {k: c[f'tier{t}_{v}'] for k, v in (('co2', 'co2_combustion_emissions'), ('s4', 'ch4_combustion_emissions'),
             ('sn', 'n2o_combustion_emissions'), ('e4', 'ch4_emissions_co2e'), ('en', 'n2o_emissions_co2e'))}
        w = g['co2'].notna() | g['e4'].notna() | g['en'].notna() | c[f'tier_{t}_method_equation'].notna()
        r = pd.DataFrame(dict(row=c.row, src=f'C-Tier{t}', tier=t, facility_id=num(c.facility_id), facility_name=c.facility_name,
            yr=num(c.reporting_year), unit_name=c.unit_name, unit_type=c.unit_type, fuel_type=c.fuel_type,
            other=c.other_or_blend_fuel_type.fillna(c.fuel_type_other).fillna(c.fuel_type_blend), equation=c[f'tier_{t}_method_equation'],
            co2=num(g['co2']), s4=g['s4'], sn=g['sn'], m4=num(g['s4']), mn=num(g['sn']), e4=num(g['e4']), en=num(g['en']),
            q1=num(c.tier1_fuel_quantity), q2=num(c.tier2_eq_c2a_fuel_qty), hhv=num(c.tier2_eq_c2a_hhv), hu=c.tier2_eq_c2a_hhv_uom,
            therm=num(c.t1eqc1a_nat_gas_usage) if t == 1 else np.nan, mmbtu=num(c.t1eqc1b_nat_gas_usage) if t == 1 else np.nan))
        P.append(r[w])
    return pd.concat(P, ignore_index=True)

def bulk(d, r):
    """CH4 + N2O (t CO2e, AR4) of the same record in EPA's bulk file, when the key is unique in both."""
    b = pd.read_pickle(d + '/x_FUEL_DATA.pkl'); k = ['Facility Id', 'Reporting Year', 'Unit Name', 'Specific Fuel Type']
    b = b[~b.duplicated(k, keep=False)]
    b = pd.DataFrame(dict(facility_id=pd.to_numeric(b[k[0]]), yr=pd.to_numeric(b[k[1]]), unit_name=b[k[2]].astype(str).str.strip().str.lower(), fuel_type=b[k[3]],
        bulk4=pd.to_numeric(b['Fuel Methane (CH4) emissions (mt CO2e)']), bulkn=pd.to_numeric(b['Fuel Nitrous Oxide (N2O) emissions (mt CO2e)'])))
    q = r[['facility_id', 'yr', 'unit_name', 'fuel_type']].copy(); q['unit_name'] = q.unit_name.astype(str).str.strip().str.lower()
    dup = q.duplicated(keep=False).values
    o = q.merge(b, how='left', on=list(q.columns)); o.loc[dup, ['bulk4', 'bulkn']] = np.nan
    return o[['bulk4', 'bulkn']].values

if __name__ == '__main__':
    t0 = time.time(); r = load(sys.argv[1])
    b = pd.read_pickle(sys.argv[1] + '/x_FUEL_DATA.pkl').drop_duplicates('Facility Id')
    r['naics'] = r.facility_id.map(dict(zip(pd.to_numeric(b['Facility Id']), b['Primary NAICS Code'])))    # 2211 = electric power
    r[COLS] = pd.DataFrame([one(x) for x in r.itertuples(index=False)], index=r.index, columns=COLS)
    coal = r.fuel_type.fillna('').str.lower().str.startswith(COALS)
    # methane CO2e (GWP 25) missing if the standard coal factor applied; not counted in gap25
    r['gap25_if_standard'] = np.where(coal & r.status.str.contains('alternate'), (r.hi * COAL[0] / 1e3 - r.ch4_t) * 25, np.nan)
    r[['bulk4', 'bulkn']] = bulk(sys.argv[1], r)
    r = r.rename(columns={'e4': 'ch4', 'en': 'n2o', 'm4': 'ch4_mass', 'mn': 'n2o_mass'}).drop(columns=['s4', 'sn', 'hu'])
    r.to_pickle(sys.argv[2])
    print(r.status.value_counts().to_string()); print(f'{len(r)} records, {time.time() - t0:.0f} s')
