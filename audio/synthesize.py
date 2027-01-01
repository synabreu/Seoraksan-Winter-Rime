#!/usr/bin/env python3
"""Editable alternative winter Foley. No input media, network or model required.

Use from the project root: python3 audio/synthesize.py --output build/foley.wav
Times are approximate contact peaks measured from the finished audio mix.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

SR = 48_000
SHOT = 7.5
NS = int(SHOT * 24 * SR)
# Local time in hundredths of a second. Keys are zero-based shot numbers.
# Timing, not amplitude or waveform, is taken from the finished sound.
STEPS = {
    0: [45, 93, 151, 206, 266, 331, 401, 466, 533, 592, 648, 710],
    1: [26, 82, 148, 213, 271, 333, 389, 456, 513, 572, 639, 698],
    2: [41, 120, 188, 268, 354, 428, 499, 571, 653, 723],
    4: [35, 101, 167, 225, 287, 345, 406, 475, 540, 602, 658, 720],
    5: [30, 90, 153, 209, 273, 341, 397, 453, 513, 570, 634, 703],
    7: [48, 129, 215, 290, 363, 445, 542, 622, 693],
    8: [38, 109, 173, 240, 330, 396, 472, 542, 603, 683],
    9: [30, 94, 158, 215, 282, 350, 427, 511],
    11: [28, 101, 171, 248, 319, 393, 471, 537, 615, 697],
    12: [30, 95, 155, 224, 287, 352, 407, 473, 543, 608, 665, 727],
    13: [42, 126, 202, 273, 352, 441, 511, 595, 676],
    15: [34, 114, 187, 254, 333, 413, 489, 556, 640, 714],
    16: [41, 102, 172, 256, 351],
    18: [26, 101, 165, 234, 295, 367, 432, 501, 575, 637, 713],
    19: [33, 100, 177, 242, 310, 392, 467, 535, 610, 689],
    21: [42, 133, 232, 306, 391, 497, 576, 664],
    22: [34, 113, 197, 292, 403],
}
# Wind strength at each shot centre. Smoother and quieter inside the forest.
WIND = [.47, .49, .56, .48, .39, .34, .44, .94, 1.05, 1.02, 1.17, .74,
        .67, .76, .90, 1.12, 1.28, 1.12, .61, .74, .42, .91, 1.11, .49]
WATER = [(0, 0), (23, 0), (28, .11), (31, .77), (36, .83),
         (40, .64), (43.5, .83), (46.2, 1.18), (50, 1.12),
         (52, .95), (53, .12), (54, 0), (180, 0)]


def noise(rng, n, lo, hi):
    """Band-limited, unit-RMS texture. Short pre-roll removes filter start-up."""
    sos = butter(2, [lo, hi], fs=SR, btype="bandpass", output="sos")
    x = rng.standard_normal(n + 768, dtype=np.float32)
    y = sosfilt(sos, x)[768:].astype(np.float32)
    return y / max(np.std(y), 1e-7)


def place(out, start, wave, pan):
    """Place one mono event, with constant-power stereo panning and a small delay."""
    i = int(round(start * SR))
    for ch, side in enumerate((-1, 1)):
        j = i + max(0, round(-side * pan * .00045 * SR))
        size = min(len(out) - j, len(wave))
        if j < 0 or size <= 0:
            continue
        out[j:j + size, ch] += np.sqrt(1 + side * pan) * wave[:size]


def atmosphere(out, rng, control, bands, level, swell):
    """One continuous sound bed. Slow and fast gusts are shared across channels."""
    times, gains = zip(*control)
    t = np.arange(180 * 100 + 1) * .01
    env = np.interp(t, times, gains)
    for period, amount in ((2.4, swell), (.51, .40 * swell), (.1, .15 * swell)):
        knots = np.arange(0, 181 + period, period)
        env *= np.interp(t, knots, rng.uniform(1 - amount, 1 + amount, len(knots)))
    # Interpolate one second at a time to keep memory use bounded.
    envelope = np.empty(NS, np.float32)
    ticks = np.arange(SR) / SR
    for sec in range(180):
        sl = slice(sec * 100, sec * 100 + 101)
        envelope[sec * SR:(sec + 1) * SR] = np.interp(sec + ticks, t[sl], env[sl])
    for lo, hi, strength, width in bands:
        volume = level * strength * envelope
        mid = noise(rng, NS, lo, hi) * (1 - width ** 2) ** .5
        for ch in (0, 1):
            out[:, ch] += volume * (mid + width * noise(rng, NS, lo, hi))


def ice(rng, length, centre):
    """Brittle fracture, decaying in several inharmonic modes."""
    t = np.arange(round(length * SR)) / SR
    attack = (1 - np.exp(-t * 3400))
    wave = .62 * noise(rng, len(t), 1600, 8700) * np.exp(-t / .003)
    for ratio, amp in ((1, .8), (1.73, .45), (2.62, .23)):
        wave += amp * np.sin(2 * np.pi * t * centre * ratio) * np.exp(-7 * ratio * t / length)
    return wave * attack


def stream(out, rng, level):
    if level == 0:
        return
    atmosphere(out, rng, WATER,
               [(110, 350, .38, .37), (420, 890, .70, .51),
                (900, 2600, .53, .64), (2900, 8700, .24, .76)],
               .062 * level, .115)
    # Water bubbles rise in pitch. More spray and no isolated droplets at the falls.
    for start in rng.uniform(30.1, 51.8, 420):
        t = np.arange(3600) / SR
        pitch = rng.uniform(390, 2200)
        drift = rng.uniform(1., 5.)
        wave = np.sin(2 * np.pi * pitch * (t + drift * t ** 2))
        wave *= (1 - np.exp(-1300 * t)) * np.exp(-t * rng.uniform(85, 180))
        amp = rng.uniform(.007, .040) * (.48 if start >= 45 else 1)
        place(out, start, level * wave * amp, rng.uniform(-.83, .83))


def winter_wind(out, rng, level):
    if level == 0:
        return
    atmosphere(out, rng, [(SHOT * (i + .5), v) for i, v in enumerate(WIND)],
               [(52, 140, .43, .21), (142, 410, .59, .36),
                (420, 810, .61, .52), (875, 2250, .40, .62),
                (2390, 5750, .14, .72)], .067 * level, .31)
    # A few small twigs release ice at the canopy and rime close-ups.
    for start in (4.45, 23.37, 25.67, 28.55, 79.9, 106.1, 137.7, 140.5, 151.39, 154.75, 155.94):
        pan = rng.uniform(-.78, .78)
        for n in range(rng.integers(3, 12)):
            delay = n * rng.uniform(.009, .044)
            wave = ice(rng, rng.uniform(.027, .11), rng.uniform(1400, 4600))
            place(out, start + delay, wave * .049 * level * np.exp(-n / 4), pan)


def boot(rng, shot):
    """Heel, snow compaction, grain clicks, toe drag and occasional metal contact."""
    speed = rng.uniform(.88, 1.14)
    t = np.arange(round(SR * .445 * speed)) / SR / speed
    wood = shot in (5, 12)
    rock = shot in (2, 7, 8, 9, 11, 13, 16, 19, 21, 22)
    body = noise(rng, len(t), 88, 340 if rock else 275)
    texture = noise(rng, len(t), 390, rng.uniform(1470, 2650))
    crust = noise(rng, len(t), 1450, 5230 if rock else 4300)
    # Compact, slightly staggered clusters of broken grains, rather than white hiss.
    impulses = np.zeros(len(t))
    loc = rng.beta(1.3, 3., 520)
    impulses[(loc * (len(t) - 1)).astype(int)] = rng.uniform(.1, 1.2, len(loc))
    crinkle = np.convolve(impulses, np.exp(-np.arange(244) / 42), "full")[:len(t)]
    heel = (1 - np.exp(-230 * t)) * np.exp(-19 * t)
    sole = np.exp(-((t - .056) / .042) ** 2)
    toe = np.exp(-((t - rng.uniform(.145, .218)) / .072) ** 2)
    x = .145 * heel * body
    x += (.078 * sole + .040 * toe) * texture
    x += (.033 * sole + .021 * toe) * (.32 + .37 * crinkle) * crust
    if wood:
        x += .065 * heel * np.sin(2 * np.pi * rng.uniform(150, 210) * t)
    if rock and rng.random() < .79:
        tick = ice(rng, .056, rng.uniform(1850, 3800))
        begin = round(rng.uniform(.013, .116) * SR)
        x[begin:begin + len(tick)] += rng.uniform(.054, .133) * tick
    return x * np.minimum(1, t / .004) * np.minimum(1, (.445 - t) / .026)


def steps(out, rng, level):
    count = 0
    for shot, positions in STEPS.items():
        for peak in positions:
            onset = SHOT * shot + peak / 100 - .042
            x = boot(rng, shot) * level * rng.uniform(.84, 1.11)
            pan = (-1 if count % 2 else 1) * rng.uniform(.09, .21)
            # Trim soft tails at cuts into non-walking shots.
            end = round((SHOT * (shot + 1) - onset) * SR) - 24
            x = x[:end]
            x[-900:] *= np.linspace(1, 0, 900)
            place(out, onset, x, pan)
            count += 1
    return count


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("build/foley.wav"))
    ap.add_argument("--seed", type=int, default=1708)
    for name in ("wind", "water", "steps"):
        ap.add_argument("--" + name, type=float, default=1., help="linear gain, 0 = mute")
    args = ap.parse_args()
    if args.output.suffix.lower() != ".wav":
        ap.error("Use a .wav output path.")
    if args.seed < 0 or not all(0 <= x <= 10 for x in (args.wind, args.water, args.steps)):
        ap.error("Use a non-negative seed and gains in the range 0..10.")
    # Independent streams allow stems to be regenerated with other layers muted.
    wind, water, boots = [np.random.default_rng(s) for s in np.random.SeedSequence(args.seed).spawn(3)]
    mix = np.zeros((NS, 2), np.float32)
    winter_wind(mix, wind, args.wind)
    stream(mix, water, args.water)
    count = steps(mix, boots, args.steps)
    mix[:SR] *= np.sin(np.linspace(0, np.pi / 2, SR))[:, None] ** 2
    mix[-SR * 3:] *= np.cos(np.linspace(0, np.pi / 2, SR * 3))[:, None] ** 2
    # Smoothly limit peaks. The same output level is used even if a layer is muted.
    mix /= .64
    np.tanh(mix, out=mix)
    mix *= .64
    args.output.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(args.output, SR, np.rint(mix * 32767).astype("<i2"))
    print(f"{args.output} | {len(mix)} stereo frames @ {SR} Hz | {count} step cues"
          f" | sample peak {np.max(np.abs(mix)):.4f}")


if __name__ == "__main__":
    main()
