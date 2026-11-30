import glob,re,statistics,os,json
base=os.path.dirname(__file__)
res={}
for case,names in [('nf',['Vo1:p','Vo2:p','Vo4:p','Vo8:p','Vo16:p']),('length',['Vo3:p','Vo6:p','Vo10:p','Vo20:p']),('pair',['Von:p','Vop:p']),('acv',['Vo:p'])]:
 vals={n:[] for n in names}
 for f in glob.glob(f'{base}/raw_layout_{case}/mc1-*_op1.dc'):
  txt=open(f).read().split('\nVALUE\n',1)[1]
  for n in names:
   m=re.search(r'"'+re.escape(n)+r'"\s+"I"\s+([-+0-9.eE]+)',txt)
   if m: vals[n].append(abs(float(m.group(1))))
 res[case]={}
 for n,a in vals.items():
  res[case][n]={'n':len(a),'mean_A':statistics.mean(a),'sigma_pct':100*statistics.stdev(a)/statistics.mean(a)} if a else {'n':0}
print(json.dumps(res,indent=2))
curves=[]
for f in sorted(glob.glob(f'{base}/raw_layout_pair/mc1-*_dcD.dc')):
 txt=open(f).read()
 pts=re.findall(r'"VDIFF"\s+([-+0-9.eE]+)\s+"Vdn:p"\s+([-+0-9.eE]+)\s+"Vdp:p"\s+([-+0-9.eE]+)',txt)
 p=[tuple(map(float,x)) for x in pts]
 for a,b in zip(p,p[1:]):
  d0=a[1]-a[2]; d1=b[1]-b[2]
  if d0*d1<=0 and d0!=d1:
   curves.append(a[0]-d0*(b[0]-a[0])/(d1-d0)); break
print('pair_offset_samples',len(curves),'offset_sigma_mV',statistics.stdev(curves)*1e3 if len(curves)>1 else None,'mean_mV',statistics.mean(curves)*1e3 if curves else None)
