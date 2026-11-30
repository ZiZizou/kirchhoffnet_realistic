import glob, re, statistics as st, os
HERE = os.path.dirname(os.path.abspath(__file__))
files = sorted(glob.glob(os.path.join(HERE, 'raw_geom', 'mc1-*_op1.dc')))
data = {}
for f in files:
    txt = open(f).read().split('\nVALUE\n', 1)[1]
    for m in re.finditer(r'"(Vo[A-E]:p)"\s+(?:"I"\s+)?(\S+)', txt):
        data.setdefault(m.group(1), []).append(abs(float(m.group(2))))
for k in sorted(data):
    a = data[k]; mu = st.mean(a)
    print(k, 'n', len(a), 'mean %.4g A' % mu, 'sigma/mu %.3f%%' % (100 * st.pstdev(a) / mu))
