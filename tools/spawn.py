"""Fire-and-forget: spawn jobs on the deployed app, so they never depend on this machine staying up.

    S14_GPU=H100 modal deploy tools/modal_app.py
    python tools/spawn.py wave:balance train:up-drop analyze:model:up-drop nb:02

Training is cached per run (results/<profile>/run_<name>.json), so spawning a finished run costs nothing.
"""
import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
APP = 'era-v5-s14-moe'


def main(jobs):
    from modal_app import WAVES
    train = modal.Function.from_name(APP, 'train')
    for job in jobs:
        kind, arg = job.split(':', 1)
        if kind == 'wave':
            for n in WAVES[arg]:
                print(job, n, train.spawn(n, 'full', False).object_id)
        elif kind == 'train':
            print(job, train.spawn(arg, 'full', False).object_id)
        elif kind == 'analyze':
            print(job, modal.Function.from_name(APP, 'analyze').spawn(arg, 'full').object_id)
        elif kind == 'bench':
            print(job, modal.Function.from_name(APP, 'bench').spawn('full').object_id)
        elif kind == 'nb':
            print(job, modal.Function.from_name(APP, 'notebook').spawn(arg, 'full').object_id)
        else:
            raise SystemExit(f'unknown job {job}')


if __name__ == '__main__':
    main(sys.argv[1:])
