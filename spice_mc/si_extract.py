import glob,re,statistics,os
base=os.path.dirname(os.path.abspath(__file__))
for folder,keys in [('raw_si_sweep2',['Vo1:p','Vo2:p','Vo3:p','Vo4:p','Vow:p']),('raw_si_flavor',['Vo1:p','Vo2:p','Vo3:p'])]:
 data={k:[] for k in keys}
 for f in glob.glob(base+'/'+folder+'/mc1-*_op1.dc'):
  t=open(f).read().split('\nVALUE\n',1)[1]
  for k in keys:
   m=re.search(r'"'+re.escape(k)+r'"\s+"I"\s+([-+0-9.eE]+)',t)
   if m:data[k].append(abs(float(m.group(1))))
 print(folder)
 for k,v in data.items():print(k,'n',len(v),'mean_nA',statistics.mean(v)*1e9,'sigma_pct',100*statistics.stdev(v)/statistics.mean(v))
