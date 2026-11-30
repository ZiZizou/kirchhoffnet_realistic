"""Extract mirror sigma(I)/mu and nominal gm/Id per bias for inv_sweep.scs (lead)."""
import glob, re, statistics as st, os
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, 'raw_inv')
data = {}
for f in sorted(glob.glob(os.path.join(R, 'mc1-*_op1.dc'))):
    txt = open(f).read().split('\nVALUE\n', 1)[1]
    for m in re.finditer(r'"(Vo[A-E]:p)"\s+(?:"I"\s+)?(\S+)', txt):
        data.setdefault(m.group(1)[2], []).append(abs(float(m.group(2))))
op = {}
opf = os.path.join(R, 'op0.dc')
if os.path.exists(opf):
    txt = open(opf).read()
    for dev in 'ABCDE':
        blk = re.search(r'"Md%s"\s+"[^"]*"\s*\((.*?)\)' % dev, txt, re.S)
        if blk:
            nums = blk.group(1).split()
            op[dev] = nums
lab = {'A': '28n', 'B': '280n', 'C': '2.8u', 'D': '14u', 'E': '28n ref 40u/300n NF16'}
for k in sorted(data):
    a = data[k]; mu = st.mean(a)
    print('%-22s n=%d mean=%.4g A sigma/mu=%.2f%%' % (lab[k], len(a), mu, 100 * st.pstdev(a) / mu))
print('op0 present:', os.path.exists(opf))
