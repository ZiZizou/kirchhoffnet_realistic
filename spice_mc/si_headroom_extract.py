import re,statistics
text=open('raw_si_headroom/dc1.dc').read().split('\nVALUE\n',1)[1]
pts=[]
for block in re.split(r'(?="VOUT" )',text):
 v=re.search(r'"VOUT"\s+([-+0-9.eE]+)',block)
 a=re.search(r'"Vo1:p"\s+([-+0-9.eE]+)',block)
 b=re.search(r'"Vow:p"\s+([-+0-9.eE]+)',block)
 if v and a and b:pts.append((float(v.group(1)),abs(float(a.group(1))),abs(float(b.group(1)))))
for i,name in [(1,'LVT W=0.2u L=1u'),(2,'RVT W=40u L=0.3u NF16')]:
 plateau=pts[-1][i]
 cross=next((p[0] for p in pts if p[i]>=.95*plateau),None)
 print(name,'plateau_nA',plateau*1e9,'95pct_headroom_V',cross)
