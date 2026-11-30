import re
for folder,ms in [('raw_si_sweep2',['Md1','Md2','Md3','Md4','Mdw']),('raw_si_flavor',['Md1','Md2','Md3'])]:
 t=open(folder+'/op1.dc').read(); print(folder)
 for x in ms:
  def val(k):
   m=re.search(r'"'+x+':'+k+r'"\s+"[^\"]+"\s+([-+0-9.eE]+)',t)
   return float(m.group(1)) if m else float('nan')
  gm,ids=val('gm'),val('ids')
  print(x,'vov',val('vgs')-val('vth'),'gm/id',gm/ids,'vdsat',val('vdsat'))
