"""Outside test: does the rule flag the first published version of reports that were later corrected, and predict the corrected value?
Usage: corrections_test.py RUN_DIR ARCHIVE_DIR   (plant totals, combustion-only plants whose CO2 did not change)"""
import pandas as pd,numpy as np
import sys; RUN, ARCH = sys.argv[1], sys.argv[2]
P=[]
for f in('engine','tier12','tier34'):
    d=pd.read_pickle(f'{RUN}/{f}.pkl');y=pd.to_numeric(d.yr);g4=np.where(y<=2012,21,25);gn=np.where(y<=2012,310,298)
    if f=='tier12': g4=d.gwp4.fillna(pd.Series(g4,index=d.index));gn=d.gwpn.fillna(pd.Series(gn,index=d.index))
    if f=='tier34': d=d[~d.src.eq('D, no heat')] ; g4=np.where(d.yr<=2012,21,25);gn=np.where(d.yr<=2012,310,298)
    a=pd.DataFrame(dict(fid=d.facility_id.astype(int),yr=d.yr.astype(int),c=d.ch4/g4*25,n=d.n2o/gn*298,e4=d.exp4/g4*25,en=d.expn/gn*298));t=a.e4.isna()|a.en.isna()
    a['nt']=(a.c.fillna(0)+a.n.fillna(0)).where(t,0);a.loc[t,'e4']=a.c;a.loc[t,'en']=a.n;P.append(a)
A=pd.concat(P).groupby(['fid','yr']).sum()
c=pd.read_csv(ARCH+'/changes.csv');c=c.sort_values('asof_before')
k=['facility_id','report_year'];o=c.drop_duplicates(k,keep='first')
o=o[(o.combustion_only_strict==1)];print('corrected combustion-only facility-years',len(o));o=o[(o.co2_before/o['co2_after']-1).abs()<.01];print('CO2 same within 1%',len(o))
o=o.merge(A,left_on=k,right_index=True);print('with current fuel records',len(o))
# current records must reproduce EPA's latest plant totals, with little untestable gas
o['lat4']=o.ch4_latest;o['latn']=o.n2o_latest
o=o[((o.c-o.lat4).abs()<=np.maximum(2,.03*o.lat4))&((o.n-o.latn).abs()<=np.maximum(2,.03*o.latn))&(o.nt<=.05*(o.c+o.n))];print('totals reproduce and testable',len(o))
bad=lambda v,e:(v-e).abs()>np.maximum(2,.05*e)
for g,b,l,e in(('ch4','ch4_before','lat4','e4'),('n2o','n2o_before','latn','en')):
    x=o[(o[b]-o[l]).abs()>np.maximum(5,.05*o[l])].copy();r=x[b]/x[l]
    sw=g=='ch4' and True
    alt=(r.between(9.5,11.6)|(1/r).between(9.5,11.6)) if sw else pd.Series(False,index=x.index)
    y=x[~alt];f=bad(y[b],y[e]);m=~bad(y[l],y[e])
    print(g,'changed for good',len(x),'| near 11x (allowed coal choice possible)',int(alt.sum()),'| rest',len(y),'| original flagged',int(f.sum()),'| corrected value matches the rule',int(m.sum()),'| both',int((f&m).sum()),'| original fine and corrected fails',int((~f&~m).sum()))
print(o.report_year.value_counts().sort_index().to_dict())
# control: same-size random unchanged facility-years
v=pd.read_csv(ARCH+'/versions.csv',low_memory=False);v=v[v.combustion_only_strict==1].sort_values('asof');z=v.drop_duplicates(k,keep='first')[k+['ch4_25','n2o_298']].merge(v.drop_duplicates(k,keep='last')[k+['ch4_25','n2o_298']],on=k,suffixes=('','_l'));z=z[~z.set_index(k).index.isin(c.set_index(k).index)].merge(A,left_on=k,right_index=True)
z=z[(z.ch4_25>20)&(z.nt<=.05*(z.c+z.n))&((z.c-z.ch4_25_l).abs()<=np.maximum(2,.03*z.ch4_25_l))];print('control never corrected',len(z),'flagged ch4',round(bad(z.ch4_25,z.e4).mean()*100,2),'% n2o',round(bad(z.n2o_298,z.en).mean()*100,2),'%')
