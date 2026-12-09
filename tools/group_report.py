"""MaxVio = mean of the last 20 logged values.  Table for issue #9 from results/full/run_*.json and ana_ep_*.json.  python tools/group_report.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from moelab.theory import all_to_all_bytes  # noqa: E402

R = Path(__file__).resolve().parents[1] / 'results' / 'full'
ARMS = [('bal-bias (no limit)', 'bal-bias', 'bal-bias-s1'), ('m=4', 'rt-group-g8-m4', 'rt-group-g8-m4-s1'),
        ('m=2', 'rt-group-g8-m2', 'rt-group-g8-m2-s1'), ('m=1', 'rt-group-g8-m1', 'rt-group-g8-m1-s1')]


def row(n):
    r = json.loads((R / f'run_{n}.json').read_text())
    c = r['curve']
    if not (R / f'ana_ep_{n}.json').exists():                      # bal-bias seed 0 has no checkpoint on the volume
        return dict(val=r['final_val'], maxvio=sum(c['maxvio'][-20:]) / 20, dead=c['dead'][-1], span=float('nan'), mb=float('nan'))
    e = json.loads((R / f'ana_ep_{n}.json').read_text())
    hist = e['contiguous']['gpus_per_token']                       # per layer: histogram of distinct GPUs per token
    tot = sum(sum(h) for h in hist)
    span = sum(i * v for h in hist for i, v in enumerate(h)) / tot
    by = all_to_all_bytes(1024, span, 384, e['gpus'], 12)          # one copy per distinct destination GPU
    return dict(val=r['final_val'], maxvio=sum(c['maxvio'][-20:]) / 20, dead=c['dead'][-1], span=span, mb=by / 2**20)


if __name__ == '__main__':
    print('| arm | seed | val | MaxVio | dead | GPUs/token | modelled all-to-all MiB/seq |\n|---|---|---|---|---|---|---|')
    for label, s0, s1 in ARMS:
        for seed, n in ((0, s0), (1, s1)):
            x = row(n)
            print(f"| {label} | {seed} | {x['val']:.4f} | {x['maxvio']:.2f} | {x['dead']} | {x['span']:.2f} | {x['mb']:.0f} |")
