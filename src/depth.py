"""Reconstruct *relative* scene geometry for the editable camera, not a DEM.

Motion mode uses two I-frames per moving shot, no model or remote services.
ONNX mode accepts a local, compatible Depth Anything V2 Small export.
Neither mode changes the supplied H.264/AAC archive.
"""
from pathlib import Path
import argparse
import subprocess
import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter, median_filter, map_coordinates

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'assets'
H, W = 122, 216
Y, X = np.mgrid[0:1:complex(H), 0:1:complex(W)].astype(np.float32)
PANS = (3, 6, 10, 14, 17, 20, 23)


def decode(path, filters, fmt, *, keys=False):
    args = ['ffmpeg', '-v', 'error', '-nostdin', '-threads', '2']
    if keys:
        args += ['-skip_frame', 'nokey']
    args += ['-i', str(path), '-an', '-vf', filters, '-fps_mode', 'passthrough',
             '-frames:v', '2' if keys else '1', '-pix_fmt', fmt, '-f', 'rawvideo', '-']
    return subprocess.check_output(args)


def flow_depth(src):
    """Estimate axial travel / distance from the growth of local texture.

    A patch at image coordinate p moves to c + (p-c)/(1-t/Z).
    Search 61 candidate values of t/Z and select by local normalized
    cross-correlation. Low-confidence areas borrow nearby geometry.
    """
    raw = decode(src, 'scale=432:244:flags=area', 'gray', keys=True)
    if len(raw) != 432*244*2:
        raise ValueError(f'{src}: expected keyframes 0 and 250')
    a, b = np.frombuffer(raw, np.uint8).reshape(2, 244, 432).astype(np.float32)
    yy, xx = np.indices(a.shape, dtype=np.float32)
    cy, cx = (np.array(a.shape)-1)*.5
    def norm(v):
        v = v - gaussian_filter(v, 3.8)
        return np.clip(v / np.sqrt(12 + uniform_filter(v*v, 11)), -2.8, 2.8)
    a, b = norm(a), norm(b)
    coeff = np.linspace(0, .18, 61, dtype=np.float32)
    def cost(z):
        samp = map_coordinates(b, (cy + (yy-cy)/(1-z), cx + (xx-cx)/(1-z)),
                               order=1, mode='nearest')
        return uniform_filter(np.square(a-samp), 11)[1::2, 1::2]
    scores = np.stack([cost(z) for z in coeff])
    best = np.argmin(scores, axis=0)
    est = coeff[best] * (449/250)
    conf = np.clip(1 - scores.min(0) / (np.mean(scores, 0)+1e-5), 0, 1)**2
    # Eliminate poor matches near the principal point, frame edge, and captions.
    r = np.maximum(abs(2*X-1), abs(2*Y-1))
    conf *= (r > .09) & (r*(1 + coeff[best]) < .978) & (best < 60)
    conf[(Y>.755) & (X<.35)] *= .05
    conf[(Y>.88) & (X>.84)] = 0
    est = median_filter(est, size=3)
    soft = lambda v: gaussian_filter(v, 2.8)
    weight = soft(conf)
    ground = .012 + .135 * np.maximum(0, (Y-.35)/.65)**1.45
    # Preserve pronounced differences across near/far terrain.
    ratio = (soft(est*conf) + .014 * ground) / (weight+.014)
    travel = float(np.clip(np.percentile(ratio, 98.7), .07, .17))
    return np.clip((ratio/travel - .03) / .97, 0, 1), travel


def reframe(d, use_original):
    # In the 16 frame-derived plates the bottom row includes the original
    # watermark. Map geometry to the same clean 1696x954 inset as the decoder.
    if use_original:
        # The released shot is already tighter than the complete artwork.
        u, v = (X-.5)*1.075+.5, (Y-.5)*1.075+.5
    else:
        u, v = (112 + X*1695)/1919, (Y*953)/1079
    return map_coordinates(d, (v*(H-1), u*(W-1)), order=1, mode='nearest')


def regularize(d, travel):
    """Smooth depth discontinuities until forward projection stays monotone."""
    d = np.clip(d, 0, 1)
    for _ in range(48):
        s = 1 / (1 - travel*(.03 + .97*d))
        u, v = (X-.5)*s, (Y-.5)*s
        uy, ux = np.gradient(u, 1/(H-1), 1/(W-1))
        vy, vx = np.gradient(v, 1/(H-1), 1/(W-1))
        if (ux*vy-uy*vx).min() > .24:
            break
        d = gaussian_filter(d, 1.05)
    return d


def infer(model, src, from_video):
    # Expects an NCHW float32 model with dynamic 14-aligned resolution.
    import onnxruntime as ort
    filters = ('crop=1696:954:112:0,' if from_video else '') + 'scale=588:336:flags=bicubic'
    rgb = np.frombuffer(decode(src, filters, 'rgb24'), np.uint8).reshape(336, 588, 3)
    x = (rgb/255. - [.485,.456,.406]) / [.229,.224,.225]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    net = ort.InferenceSession(str(model), opts, providers=['CPUExecutionProvider'])
    z = net.run(None, {net.get_inputs()[0].name: x.transpose(2,0,1)[None].astype('f')})[0].squeeze()
    if z.ndim != 2 or not np.isfinite(z).all():
        raise ValueError('expected one finite inverse depth plane')
    lo, hi = np.percentile(z, [.2, 99.95])
    plane = np.clip((z-lo)/max(1e-6, hi-lo), 0, 1)
    return map_coordinates(plane, (Y*(z.shape[0]-1), X*(z.shape[1]-1)), order=1)


def make(i, model=None):
    shot = ASSETS/'shots'/f'{i:02}.mp4'
    still = ASSETS/'stills'/f'{i:02}.png'
    if model:
        d = infer(model, still if still.exists() else shot, not still.exists())
        travel = 0 if i in PANS else .12
    elif i in PANS:
        # Zero translation means depth only affects visibility of snow.
        travel = 0
        d = .055 + .6 * Y**2.6
        if i == 20:
            d = .035 + .78 * np.exp(-((Y-.58+.24*X)/.30)**2) * np.clip(1.8-1.8*X,0,1)
    else:
        d, travel = flow_depth(shot)
        d = reframe(d, still.exists())
        if i == 5:  # walkway and rails
            d = .5*d + .5*np.clip((Y-.52)*2.05, .02, 1)
        if i == 16:  # keep summit stone close to a rigid object
            weight = np.clip((.18-abs(X-.52))/.065,0,1)*np.clip((Y-.13)*12,0,1)
            d = d*(1-weight) + .64*weight
    return regularize(gaussian_filter(d, 1.5), travel), travel


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('ids', type=int, nargs='*', help='0..23, default all')
    cli.add_argument('--model', type=Path, help='optional local dynamic NCHW ONNX file')
    cli.add_argument('--output', type=Path, default=ROOT/'build/depth')
    a = cli.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    for i in a.ids or range(24):
        if not 0 <= i < 24:
            cli.error('expected IDs 0 to 23')
        d, travel = make(i, a.model)
        d.astype('<f4').tofile(a.output / f'{i:02}.f32')
        print(f'{i:02}  suggested travel {travel:.4f}  depth [{d.min():.3f}, {d.max():.3f}]',flush=True)


if __name__ == '__main__':
    main()
