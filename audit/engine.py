"""Recompute CH4 and N2O for GHGRP fuel records that publish an annual heat input.

mass (t) = heat input (mmBtu) x Table C-2 factor (kg/mmBtu) / 1000
CO2e     = mass x GWP; Envirofacts uses SAR GWPs through 2012, AR4 from 2013.
Usage: engine.py DATA_DIR OUT.pkl [--open-holdout]
"""
import hashlib, sys
import numpy as np, pandas as pd

COAL = (.011, .0016)
# Table C-2 note: coal users in the IPCC "Energy Industry" category may employ 1 g CH4/mmBtu.
COAL_ENERGY = (.001, .0016)
GAS = (.001, .0001); OIL = (.003, .0006); FGAS = (.003, .0006)
MSW = (.032, .0042); WOOD = (.0072, .0036); BIOGAS = (.0032, .00063); BIOLIQ = (.0011, .00011)
BFG = (.000022, .0001); COG = (.00048, .0001)
NAMED = {'COAL': COAL, 'GAS': GAS, 'OIL/FUEL GAS': OIL, 'MSW/TIRES/SOLID BIOMASS': MSW, 'WOOD': WOOD,
         'BIOGAS': BIOGAS, 'LIQUID BIOFUEL': BIOLIQ, 'BLAST FURNACE GAS': BFG, 'COKE OVEN GAS': COG}

def held_out(fid):
    """20% of facilities, fixed before any result was seen."""
    return int(hashlib.sha256(f'ghgrp-holdout-08:{int(fid)}'.encode()).hexdigest(), 16) % 5 == 0

def rule(fuel):
    """Factor sets the rule accepts for a fuel (first is current; later ones are earlier versions)."""
    f = str(fuel).lower()
    if 'nan' == f or f == 'none': return None
    if 'blast furnace' in f: return [BFG]
    if 'coke oven' in f: return [COG]
    if 'petroleum coke' in f: return [OIL, MSW]
    if any(k in f for k in ('bitum', 'lignite', 'anthrac', 'coal', 'electric power', 'industrial sector',
                            'industrial coking', 'commercial sector')) or f == 'coke': return [COAL, COAL_ENERGY]
    if 'natural gas (w' in f or f == 'natural gas': return [GAS]
    if 'fuel gas' in f: return [FGAS, GAS]
    if 'propane gas' in f: return [OIL, GAS]
    if 'wood' in f: return [WOOD, MSW]
    if any(k in f for k in ('landfill', 'biogas', 'other biomass gas')): return [BIOGAS]
    if any(k in f for k in ('ethanol', 'biodiesel', 'rendered', 'vegetable oil')): return [BIOLIQ]
    if any(k in f for k in ('municipal', 'tires', 'plastics', 'agricultural', 'peat', 'solid byproducts')): return [MSW]
    if any(k in f for k in ('fuel oil', 'kerosene', 'propane', 'lpg', 'liquefied', 'butane', 'ethane', 'naphtha',
                            'used oil', 'gasoline', 'crude', 'distillate', 'residual', 'lubricant', 'petroleum',
                            'propylene', 'ethylene', 'butylene', 'isobut', 'pentane', 'unfinished', 'heavy gas oil',
                            'natural gasoline', 'special naphtha', 'asphalt')): return [OIL]
    return None

def load(d):
    a = pd.read_pickle(d + '/D_FUEL_LEVEL_INFORMATION.pkl').rename(columns={'total_annual_heat_input': 'hi',
        'ch4_emissions_co2e': 'ch4', 'n2o_emissions_co2e': 'n2o'}); a['src'] = 'D'
    c = pd.read_pickle(d + '/C_FUEL_LEVEL_INFORMATION.pkl')
    c = c[c.part_75_annual_heat_input.notna()].rename(columns={'part_75_annual_heat_input': 'hi',
        'part_75_ch4_emissions_co2e': 'ch4', 'part_75_n2o_emissions_co2e': 'n2o'}); c['src'] = 'C-Part75'
    k = ['src', 'facility_id', 'facility_name', 'reporting_year', 'unit_name', 'unit_type', 'fuel_type',
         'fuel_type_other', 'fuel_type_blend', 'hi', 'ch4', 'n2o']
    r = pd.concat([a[k], c[k]], ignore_index=True).rename(columns={'reporting_year': 'yr'})
    for x in ('hi', 'ch4', 'n2o', 'yr', 'facility_id'): r[x] = pd.to_numeric(r[x], errors='coerce')
    return r

def audit(r):
    r = r.copy(); sar = r.yr <= 2012
    r['g4'] = np.where(sar, 21, 25); r['gn'] = np.where(sar, 310, 298)
    r['f4'] = r.ch4 / r.g4 * 1000 / r.hi; r['fn'] = r.n2o / r.gn * 1000 / r.hi
    out = []
    for x in r.itertuples():
        R = rule(x.fuel_type)
        if R is None or not x.hi > 0 or x.ch4 != x.ch4 or x.n2o != x.n2o:
            out.append(('not testable', np.nan, np.nan, '')); continue
        best = min(R, key=lambda F: abs(x.ch4 - x.hi * F[0] * x.g4 / 1e3) + abs(x.n2o - x.hi * F[1] * x.gn / 1e3))
        e4, en = x.hi * best[0] * x.g4 / 1e3, x.hi * best[1] * x.gn / 1e3
        # tolerance: 5% or 1 t CO2e (published values are rounded)
        b4 = abs(x.ch4 - e4) > max(1, .05 * e4); bn = abs(x.n2o - en) > max(1, .05 * en)
        cause = ''
        if b4 or bn:
            near = lambda v, t: t > 0 and abs(v / t - 1) < .03
            hit4 = [n for n, F in NAMED.items() if near(x.f4, F[0])]; hitn = [n for n, F in NAMED.items() if near(x.fn, F[1])]
            both = [n for n in hit4 if n in hitn]
            if x.ch4 == 0 and x.n2o == 0: cause = 'both gases reported as zero'
            elif b4 and not bn and x.ch4 == 0: cause = 'methane reported as zero'
            elif bn and not b4 and x.n2o == 0: cause = 'nitrous oxide reported as zero'
            elif b4 and not bn and abs(x.f4 / best[0] - .1) < .003: cause = 'methane factor ten times too low (decimal slip)'
            elif both: cause = f'factors of another fuel: {both[0]}'
            elif b4 and not bn and hit4: cause = f'methane factor of another fuel: {hit4[0]}'
            elif bn and not b4 and hitn: cause = f'nitrous oxide factor of another fuel: {hitn[0]}'
            elif b4 and bn and near(x.ch4 / e4, x.n2o / en): cause = 'heat input and gases disagree by one common ratio'
            else: cause = 'no simple cause found'
        status = 'mismatch' if b4 or bn else 'ok'
        if status == 'ok' and best is COAL_ENERGY and x.hi * .01 * x.g4 / 1e3 > 1:
            # permitted for power plants (Subpart D); elsewhere the rule does not define who qualifies
            status = 'permitted alternate' if x.src == 'D' else 'alternate, eligibility unclear'
        out.append((status, e4, en, cause))
    r[['status', 'exp4', 'expn', 'cause']] = pd.DataFrame(out, index=r.index)
    r['gap'] = (r.exp4 - r.ch4) + (r.expn - r.n2o)
    return r

if __name__ == '__main__':
    r = load(sys.argv[1]); 
    if '--open-holdout' not in sys.argv: r = r[~r.facility_id.map(held_out)]
    audit(r).to_pickle(sys.argv[2])
