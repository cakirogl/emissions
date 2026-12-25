"""Stream only needed row groups/columns of PUDL core_epacems__hourly_emissions; aggregate to unit-year. arg: part nparts"""
import sys,io,struct,re,time,threading,urllib3,ssl,os
import pandas as pd, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
from concurrent.futures import ThreadPoolExecutor
b='/tmp/claude-0/s/232473486794/scratchpad/';H=b+'agents/heat/'
part,n=int(sys.argv[1]),int(sys.argv[2])
URL='https://s3.us-west-2.amazonaws.com/pudl.catalyst.coop/v2026.12.0/core_epacems__hourly_emissions.parquet';SIZE=4883852052
pool=urllib3.ProxyManager(os.environ['HTTPS_PROXY'],maxsize=8,ca_certs='/root/.ccr/ca-bundle.crt') if os.environ.get('HTTPS_PROXY') else urllib3.PoolManager(maxsize=8)
tot=[0]
def get(a,z):
    for k in range(6):
        try:
            r=pool.request('GET',URL,headers={'Range':f'bytes={a}-{z-1}'},timeout=60)
            if r.status==206 and len(r.data)==z-a: tot[0]+=z-a; return r.data
        except Exception as e: pass
        time.sleep(1+2*k)
    raise IOError((a,z))
class F(io.RawIOBase):
    def __init__(s): s.p=0
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.p
    def seek(s,o,w=0): s.p=o if w==0 else s.p+o if w==1 else SIZE+o; return s.p
    def read(s,k=-1):
        k=SIZE-s.p if k<0 else k; d=get(s.p,s.p+k); s.p+=k; return d
raw=open(H+'dl/tail.bin','rb').read();k=struct.unpack('<I',raw[-8:-4])[0]
meta=pq.read_metadata(io.BytesIO(b'PAR1'+raw[-k-8:]))
v=pd.read_pickle(b+'epa/v1.pkl')
coal=v.fuel_type.fillna('').str.contains('ituminous|Lignite|Anthracite|Mixed \\(|Petroleum Coke',regex=True)
fac=set(v[coal].facility_id.astype(str))
x=pd.read_excel(H+'dl/xw.xlsx',sheet_name='ORIS Crosswalk');x=x[x['GHGRP Facility ID'].astype(str).isin(fac)]
P=set()
for c in [c for c in x if c.startswith('ORIS')]:
    for t in x[c].dropna().astype(str): P|={int(q) for q in re.findall(r'\d+',t)}
c=pd.read_pickle(b+'open/D_CONFIGURATION_LEVEL_INFO.pkl');c=c[c.facility_id.astype(str).isin(fac)&c.plant_code.notna()]
P|={int(float(q)) for q in c.plant_code if re.fullmatch(r'\d+(\.0)?',str(q))}
P=sorted(P)
import bisect
idx={meta.row_group(0).column(j).path_in_schema:j for j in range(meta.num_columns)}
def hit(i):
    g=meta.row_group(i);y=g.column(idx['year']).statistics
    return not (y.max<2010 or y.min>2023)  # all plants, 2010-2023
    for q in ('plant_id_epa','plant_id_eia'):
        s=g.column(idx[q]).statistics
        if bisect.bisect_left(P,s.min)<bisect.bisect_right(P,s.max): return True
    return False
G=[i for i in range(meta.num_row_groups) if hit(i)]
if part==0: print('plants',len(P),'row groups',len(G),flush=True)
G=G[part::n]
cols=['plant_id_epa','plant_id_eia','emissions_unit_id_epa','year','heat_content_mmbtu','co2_mass_tons','operating_time_hours']
Pa=pa.array(P)
loc=threading.local()
def one(i):
    if not hasattr(loc,'f'): loc.f=pq.ParquetFile(F(),metadata=meta,pre_buffer=False)
    t=loc.f.read_row_group(i,columns=cols,use_threads=False)

    t=t.append_column('co2_with_heat',pc.if_else(pc.greater(t['heat_content_mmbtu'],0),t['co2_mass_tons'],None))
    return t.group_by(cols[:4],use_threads=False).aggregate([('heat_content_mmbtu','sum'),('co2_mass_tons','sum'),('operating_time_hours','sum'),('heat_content_mmbtu','count'),('operating_time_hours','count')]).to_pandas()
t0=time.time()
with ThreadPoolExecutor(5) as e: r=list(e.map(one,G))
r=pd.concat(r).groupby(cols[:4],dropna=False).sum().reset_index()
r.to_csv(H+f'dl/all_{part}.csv',index=False)
print(part,len(G),len(r),round(tot[0]/1e6),'MB',round(time.time()-t0),'s')
