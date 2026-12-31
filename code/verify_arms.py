import os, json
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
import numpy as np, pandas as pd
from scipy.stats import kendalltau

src = open('p_rep.py', encoding='utf8').read()
arm_src = src[src.index('SEED=int'):src.index('def batches(')]
NTR, NTE = 8000, 2000

def get_arms(mode, seed):
    os.environ.update(SPLIT=str(seed), MODE=mode)
    ns = dict(os=os, np=np, pd=pd, NTR=NTR, NTE=NTE)
    exec(arm_src, ns)
    return ns['arms']

D0 = pd.read_parquet('p_data.parquet').merge(pd.read_parquet('p_ts.parquet'), on='conv')

fails = []
checks = 0
def check(cond, msg):
    global checks
    checks += 1
    if not cond:
        fails.append(msg)
        print('FAIL:', msg)

for name in ('ssjf', 'ltr', 'pars'):
    d = (D0[(D0.rtok > 1) & (D0.rtok < 512)] if name == 'ssjf' else D0).reset_index(drop=True)
    Y = (d.rchars if name == 'pars' else d.rtok).to_numpy()
    # template seeds 1-4
    for seed in (1, 2, 3, 4):
        arms = get_arms('template', seed)
        for f in (0, 1):
            te, A, g = arms(d, f)
            check(len(te) == NTE, f'{name} template{seed} f{f} len(te)')
            check(set(A) == {'random', 'template'}, f'{name} template{seed} f{f} arms {set(A)}')
            for a in ('random', 'template'):
                z = np.load(f'results_rep/{name}_template{seed}_{f}_{a}.npy')
                check(z.shape == (NTE, 3), f'{name} template{seed} f{f} {a} shape {z.shape}')
                check(np.array_equal(z[:, 0], Y[te]), f'{name} template{seed} f{f} {a} y order')
                hum = (d.pn.iloc[te] < 100).to_numpy()
                check(np.array_equal(z[:, 2].astype(bool), hum), f'{name} template{seed} f{f} {a} hum col')
                # train/test disjoint, sizes, overlap, zero overlap for template arm
                check(len(A[a]) == NTR and not (set(A[a]) & set(te)), f'{name} template{seed} f{f} {a} train size/disjoint')
                ov = float(np.isin(g[te], g[A[a]]).mean())
                if a == 'template':
                    check(ov == 0.0, f'{name} template{seed} f{f} template overlap {ov}')
                meta = json.load(open(f'results_rep/{name}_template{seed}_{f}_{a}.json'))
                check(abs(meta['tau'] - float(kendalltau(z[:, 0], z[:, 1])[0])) < 1e-9, f'{name} template{seed} f{f} {a} json tau')
                check(abs(meta['overlap'] - ov) < 1e-12, f'{name} template{seed} f{f} {a} json overlap {meta["overlap"]} vs {ov}')
                check(abs(meta['template_share'] - float((~hum).mean())) < 1e-12, f'{name} template{seed} f{f} {a} json template_share')
    # time seed 1, ssjf/ltr only (pars has no time files)
    if name in ('ssjf', 'ltr'):
        arms = get_arms('time', 1)
        te, A, g = arms(d, 0)
        check(len(te) == NTE, f'{name} time1 len(te)')
        check(set(A) == {'past', 'pastnew', 'mixed'}, f'{name} time1 arms {set(A)}')
        for a in ('past', 'pastnew', 'mixed'):
            z = np.load(f'results_rep/{name}_time1_0_{a}.npy')
            check(z.shape == (NTE, 3), f'{name} time1 {a} shape {z.shape}')
            check(np.array_equal(z[:, 0], Y[te]), f'{name} time1 {a} y order')
            hum = (d.pn.iloc[te] < 100).to_numpy()
            check(np.array_equal(z[:, 2].astype(bool), hum), f'{name} time1 {a} hum col')
            check(len(A[a]) == NTR and not (set(A[a]) & set(te)), f'{name} time1 {a} train size/disjoint')
            ov = float(np.isin(g[te], g[A[a]]).mean())
            if a == 'pastnew':
                check(ov == 0.0, f'{name} time1 pastnew overlap {ov}')
            meta = json.load(open(f'results_rep/{name}_time1_0_{a}.json'))
            check(abs(meta['tau'] - float(kendalltau(z[:, 0], z[:, 1])[0])) < 1e-9, f'{name} time1 {a} json tau')
            check(abs(meta['overlap'] - ov) < 1e-12, f'{name} time1 {a} json overlap')
            check(abs(meta['template_share'] - float((~hum).mean())) < 1e-12, f'{name} time1 {a} json template_share')
            print(f'{name} time1 {a}: overlap={ov:.4f} tau={meta["tau"]:.4f} template_share={meta["template_share"]:.4f}')

print(f'CHECKS: {checks}  FAILS: {len(fails)}')
if fails:
    raise SystemExit(1)
print('ALL ARMS REPRODUCED EXACTLY')
