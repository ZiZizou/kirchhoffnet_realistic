"""Generate per-case MC decks and extract per-iteration statistics (lead, 2026-11-30).

Usage:
  python mc_extract.py gen      # writes decks/case_*.scs
  (run spectre on each deck, see run_cases.csh)
  python mc_extract.py extract  # parses raw_<case>/mc1-*_dcD.dc -> results.json + table
Only simulated statistics are recorded; no PDK model content.
"""
import glob, json, math, os, re, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = open(os.path.join(HERE, 'mc_cells.scs')).read()
CASES = [  # name, section, AF, ISET
    ('a1_28n', 'tt_localmc_post', 1, '28n'),
    ('a4_28n', 'tt_localmc_post', 4, '28n'),
    ('a16_28n', 'tt_localmc_post', 16, '28n'),
    ('a1_100n', 'tt_localmc_post', 1, '100n'),
    ('ctrl_a1_28n', 'tt_fet_post', 1, '28n'),
]


def gen():
    os.makedirs(os.path.join(HERE, 'decks'), exist_ok=True)
    for name, sec, af, iset in CASES:
        d = TEMPLATE.replace('section=tt_localmc_post', f'section={sec}')
        d = re.sub(r'AF=\S+', f'AF={af}', d, count=1)
        d = re.sub(r'ISET=\S+', f'ISET={iset}', d, count=1)
        if sec == 'tt_fet_post':  # nominal models: keep MC statement (no mismatch variation available)
            pass
        open(os.path.join(HERE, 'decks', f'case_{name}.scs'), 'w').write(d)
    print('\n'.join(c[0] for c in CASES))


def parse(path):
    vals = {}
    txt = open(path).read().split('\nVALUE\n', 1)[1]
    for line in txt.splitlines():
        m = re.match(r'"([^"]+)"\s+(\S+)', line)
        if m:
            vals.setdefault(m.group(1), []).append(float(m.group(2)))
    return vals


def per_run(v):
    x = v['VDIFF']; ip = [abs(a) for a in v['Vdp:p']]; inn = [abs(a) for a in v['Vdn:p']]
    d = [a - b for a, b in zip(ip, inn)]
    k0 = min(range(len(x)), key=lambda i: abs(x[i]))
    imirror = abs(v['Vmo:p'][k0])
    # zero crossing of d (offset); d increases with VDIFF
    off = None
    for i in range(len(x) - 1):
        if d[i] <= 0 <= d[i + 1] or d[i] >= 0 >= d[i + 1]:
            t = d[i] / (d[i] - d[i + 1]) if d[i] != d[i + 1] else 0.
            off = x[i] + t * (x[i + 1] - x[i]); j = i; break
    if off is None:
        return None
    gm = (d[j + 1] - d[j]) / (x[j + 1] - x[j])  # differential transconductance at the balance point
    return {'offset_V': off, 'gm_diff': gm, 'I_mirror': imirror, 'I_tail_sum': ip[k0] + inn[k0]}


def extract():
    out = {}
    for name, sec, af, iset in CASES:
        files = sorted(glob.glob(os.path.join(HERE, f'raw_{name}', 'mc1-*_dcD.dc')))
        runs = [r for r in (per_run(parse(f)) for f in files) if r]
        if not runs:
            print(name, 'no data'); continue
        def rel(key):
            a = [r[key] for r in runs]; mu = st.mean(a)
            return st.pstdev(a) / abs(mu) if mu else float('nan'), mu
        sg, mug = rel('gm_diff'); si, mui = rel('I_mirror')
        offs = [r['offset_V'] for r in runs]
        out[name] = {'section': sec, 'area_factor': af, 'gate_area_um2': 10 * 0.3 * af, 'ISET': iset,
                     'runs': len(runs), 'sigma_gm_rel': sg, 'mean_gm_S': mug,
                     'sigma_Imirror_rel': si, 'mean_Imirror_A': mui,
                     'sigma_offset_mV': 1e3 * st.pstdev(offs), 'mean_offset_mV': 1e3 * st.mean(offs),
                     'sigma_OTA_gm_rel_combined': math.sqrt(sg ** 2 + si ** 2)}
        o = out[name]
        print(f"{name:12s} n={o['runs']:3d} area={o['gate_area_um2']:5.1f}um2 I={iset:5s} "
              f"sig_gm={100*sg:5.2f}% sig_Imirror={100*si:5.2f}% sig_off={o['sigma_offset_mV']:.3f}mV "
              f"OTA_gm_combined={100*o['sigma_OTA_gm_rel_combined']:5.2f}%")
    json.dump(out, open(os.path.join(HERE, 'results.json'), 'w'), indent=2)


if __name__ == '__main__':
    {'gen': gen, 'extract': extract}[sys.argv[1]]()
