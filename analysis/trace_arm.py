"""Print every full screen of one recorded arm with its config delta and the patch's first lines."""
import json, sys
from pathlib import Path
root = Path(__file__).resolve().parent.parent / 'upstream/tests/cpu/search/data'
arms = dict(json.load(open(root / 'hls3_arms.json'))); arms.update(json.load(open(root / 'hls3_r3.json'))['arms'])
for name in sys.argv[1:]:
    a = arms[name]; c = {x['id']: x for x in a['candidates']}; ref = a['reference_step_time']
    print(f'\n{name} ref={ref:.3f}')
    for s in a['screens']:
        if s['fidelity'] != 'full': continue
        x = c[s['candidate_id']]; st = s['step_time']
        d = {k: v for k, v in x['config'].items() if a['reference'].get(k) != v}
        print(f"  {s['candidate_id']:4s} {'ok ' if s['valid'] else 'BAD'} " + (f"{st:.3f} {ref/st:.2f}x" if st else '  -    -  '),
              json.dumps(d), '| patch:', ' '.join((x.get('patch_code') or [''])[1:3])[:150] if x.get('overlay_files') else '-')
