"""Aggregate CEMS parts to unit-year; build facility -> plant code map."""
import pandas as pd,numpy as np,re,glob
pd.set_option('display.width',250)
b='/tmp/claude-0/s/232473486794/scratchpad/';H=b+'agents/heat/'
k=['plant_id_epa','emissions_unit_id_epa','year']
c=pd.concat([pd.read_csv(f,dtype={'emissions_unit_id_epa':str}) for f in glob.glob(H+'dl/all_*.csv')])
c=c.groupby(k).agg(eia=('plant_id_eia','max'),h=('heat_content_mmbtu_sum','sum'),co2=('co2_mass_tons_sum','sum'),op=('operating_time_hours_sum','sum'),nh=('operating_time_hours_count','sum')).reset_index()
c.to_pickle(H+'dl/cems.pkl')
def n(s): return re.sub(r'^0+(?=.)','',re.sub(r'[^A-Z0-9]','',str(s).upper()))
g=pd.read_pickle(b+'open/D_CONFIGURATION_LEVEL_INFO.pkl')
x=pd.read_excel(H+'dl/xw.xlsx',sheet_name='ORIS Crosswalk')
M={}
for _,r in x.iterrows():
    M[str(r['GHGRP Facility ID'])]={int(q) for cc in x if cc.startswith('ORIS') for q in re.findall(r'\d+',str(r[cc]))}
for a,p in g[['facility_id','plant_code']].dropna().drop_duplicates().astype(str).values:
    m=re.fullmatch(r'(\d+)(\.0)?',p)
    if m: M.setdefault(a,set()).add(int(m[1]))
import pickle;pickle.dump(M,open(H+'dl/M.pkl','wb'))
