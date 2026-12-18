"""Mean step time over updates 11-30 (the paper's window), run-to-run spread, and loss agreement."""
import re, statistics as st, sys
from pathlib import Path
res = {}
for log in sorted(Path(sys.argv[1]).glob('*/train.log')):
    rows = [(int(m[1]), float(m[2]), float(m[3])) for m in
            re.finditer(r'step (\d+) \| loss ([\d.]+) .*?step_time ([\d.]+)s', log.read_text())]
    w = [r for r in rows if 11 <= r[0] <= 30]
    if len(w) != 20:
        raise SystemExit(f'{log}: {len(w)} of 20 timed updates, the run is not usable')
    res.setdefault(log.parent.name.rsplit('-', 1)[0], []).append((st.mean(r[2] for r in w), st.mean(r[1] for r in w)))
for k, v in res.items():
    t = [x[0] for x in v]
    print(f'{k:8s} runs {len(v)}  step {st.mean(t):.4f}s  spread {(max(t)-min(t))/st.mean(t):.2%}  loss {st.mean(x[1] for x in v):.5f}')
if {'orig', 'convfix'} <= set(res):
    a, b = (st.mean(x[0] for x in res[k]) for k in ('orig', 'convfix'))
    print(f'filling in the missing kernel alone: {a/b:.3f}x')
