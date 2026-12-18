"""Recompute speedups from the raw runs the authors ship in tests/cpu/search/data/ (no GPU needed)."""
import json, sys
from pathlib import Path
root = Path(__file__).resolve().parent.parent / 'upstream/tests/cpu/search/data'
arms = dict(json.load(open(root / 'hls3_arms.json')))
arms.update(json.load(open(root / 'hls3_r3.json'))['arms'])
print(f'arms: {len(arms)}')
print(f"{'arm':26s} {'strategy':8s} {'gpu':26s} {'ref_s':>7s} {'best_s':>7s} {'speedup':>7s} {'best':>4s} {'full ok/all':>11s} {'GPU-h':>6s}")
for name in sorted(arms):
    a = arms[name]
    cand = {c['id']: c for c in a['candidates']}
    ref = a['reference_step_time']
    full = [s for s in a['screens'] if s['fidelity'] == 'full']
    ok = [s for s in full if s['valid'] and s['step_time'] and not s.get('aborted')
          and cand.get(s['candidate_id'], {}).get('valid') is not False]
    best = min(ok, key=lambda s: s['step_time']) if ok else None
    gh = sum(s['gpu_hours'] or 0 for s in a['screens'])
    hw = a['hardware']
    print(f"{name:26s} {str(a['strategy']):8s} {hw['gpu_type'][:22]+' x'+str(hw['gpus']):26s} {ref:7.3f} "
          + (f"{best['step_time']:7.3f} {ref/best['step_time']:7.2f} {best['candidate_id']:>4s}" if best else ' '*20)
          + f" {len(ok):5d}/{len(full):<5d} {gh:6.2f}")
    if best and '-v' in sys.argv:
        c = cand[best['candidate_id']]
        diff = {k: v for k, v in c['config'].items() if a['reference'].get(k) != v}
        print('    ', json.dumps(diff), 'code:', c.get('overlay_files'))
