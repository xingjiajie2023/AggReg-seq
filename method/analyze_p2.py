import csv, statistics as st
from collections import defaultdict

rows = [r for r in csv.DictReader(open('p2_per_pair.csv')) if r.get('pair_id')]
for r in rows:
    for k in ('ntre_mean', 'transport_ntre_mean', 'capacity_mae', 'baseline_capacity_mae',
              'correspondence_acc', 'plan_eff_cols', 'f_fine', 'n_source', 'seed', 'fb'):
        r[k] = float(r[k])

arms = ['a0_capacity', 'a1_reconstruction', 'a2_feedback', 'a3_full']
short = {'a0_capacity': 'A0', 'a1_reconstruction': 'A1', 'a2_feedback': 'A2', 'a3_full': 'A3'}

print('== per-seed test nTRE (fb=1) ==')
for a in arms:
    for s in (0, 1, 2):
        v = [r['ntre_mean'] for r in rows if r['arm'] == a and r['seed'] == s and r['fb'] == 1 and r['split'] == 'test_locked']
        print(f'{short[a]} s{s} {st.mean(v):.4f}', end='   ')
    print()

print('\n== best checkpoint step ==')
for a in arms:
    steps = sorted({(r['seed'], r['ckpt_step'], r['ckpt_val']) for r in rows if r['arm'] == a})
    print(short[a], steps)

print('\n== factor breakdown, test, fb=1 (mean over seeds/pairs) ==')
facs = sorted({r['f_fine'] for r in rows if r['split'] == 'test_locked'})
for a in arms:
    for f in facs:
        v = [r['ntre_mean'] for r in rows if r['arm'] == a and r['fb'] == 1 and r['split'] == 'test_locked' and r['f_fine'] == f]
        c = [r['capacity_mae'] for r in rows if r['arm'] == a and r['fb'] == 1 and r['split'] == 'test_locked' and r['f_fine'] == f]
        print(f'{short[a]} f{int(f):<2} nTRE {st.mean(v):.4f}  cap {st.mean(c):.2f}  n={len(v)}')

print('\n== paired test deltas (same pair, same seed, fb=1) ==')
def pair_means(arm, fb, split):
    d = defaultdict(list)
    for r in rows:
        if r['arm'] == arm and r['fb'] == fb and r['split'] == split:
            d[(r['pair_id'], r['seed'])].append(r['ntre_mean'])
    return {k: st.mean(v) for k, v in d.items()}

for split in ('val', 'test_locked'):
    base = pair_means('a0_capacity', 1, split)
    for a in ('a1_reconstruction', 'a2_feedback', 'a3_full'):
        o = pair_means(a, 1, split)
        ks = sorted(set(base) & set(o))
        d = [o[k] - base[k] for k in ks]
        wins = sum(x < 0 for x in d)
        print(f'{split:12s} {short[a]} - A0: delta={st.mean(d):+.4f}  win {wins}/{len(d)}  '
              f'se={st.pstdev(d)/len(d)**0.5:.4f}')

print('\n== feedback effect within arm (test) ==')
for a in arms:
    off, on = pair_means(a, 0, 'test_locked'), pair_means(a, 1, 'test_locked')
    ks = sorted(set(off) & set(on))
    d = [on[k] - off[k] for k in ks]
    print(f'{short[a]}: fb1-fb0 = {st.mean(d):+.4f}  win {sum(x < 0 for x in d)}/{len(d)}')

print('\n== capacity: val vs test, per arm (fb=1) ==')
for a in arms:
    for split in ('val', 'test_locked'):
        v = [r['capacity_mae'] for r in rows if r['arm'] == a and r['fb'] == 1 and r['split'] == split]
        b = [r['baseline_capacity_mae'] for r in rows if r['arm'] == a and r['fb'] == 1 and r['split'] == split]
        print(f'{short[a]} {split:12s} cap {st.mean(v):6.2f}  base {st.mean(b):6.2f}  rel {st.mean(v)/st.mean(b):.2f}')
