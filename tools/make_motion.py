"""Build the 'training in motion' loop from the training logs and encode the GIFs for the companion page.

    python tools/make_motion.py            # figures/motion_balancers.gif + docs/media/*.{webm,mp4,jpg}

The loop shows the load of every expert in every layer, frame by frame, for three balancers on the same 30M-token
recipe: none (softmax), the sign-bias balancer, and the lagged causal quantile balancer.  The page serves the GIFs as
short WebM/MP4 clips (the GIF stays the fallback); ffmpeg is needed for that step only.
"""
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GIFS = ['figures/02_takeover.gif', 'figures/03_collapse.gif', 'figures/motion_balancers.gif']


def build_gif():
    import sys
    sys.path.insert(0, str(ROOT))
    from moelab import gif
    gif.load_gif(['bal-none', 'sh-linear-bias-g1e-3', 'sh-quantile-lag'], ROOT / 'figures/motion_balancers.gif', frames=70,
                 titles=['no balancing (softmax)', 'sign-bias balancer', 'lagged quantile balancer'])


def encode(gif):
    src, stem = ROOT / gif, Path(gif).stem
    out = ROOT / 'docs' / 'media'
    out.mkdir(parents=True, exist_ok=True)
    vf = 'fps=10,scale=trunc(iw/2)*2:trunc(ih/2)*2:flags=lanczos,format=yuv420p'
    run = lambda *a: subprocess.run(['ffmpeg', '-y', '-v', 'error', *a], check=True)
    run('-i', str(src), '-vf', vf, '-c:v', 'libvpx-vp9', '-crf', '40', '-b:v', '0', '-an', str(out / f'{stem}.webm'))
    run('-i', str(src), '-vf', vf, '-c:v', 'libx264', '-crf', '30', '-preset', 'slow', '-movflags', '+faststart', '-an', str(out / f'{stem}.mp4'))
    run('-i', str(src), '-vf', 'select=eq(n\\,0)', '-frames:v', '1', '-q:v', '4', str(out / f'{stem}.jpg'))


if __name__ == '__main__':
    build_gif()
    if shutil.which('ffmpeg'):
        for g in GIFS:
            encode(g)
