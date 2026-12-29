"""Reads any song file and finds where a clip should hit.

    python art.py song song.mp3 --out song.json

It measures the tempo and beat, lists the kicks, bass notes and snares with a weight from 0 to 1,
follows how loud and how heavy the song is, and picks the drop: the moment where the low end comes
in hardest after the song has pulled back. It is a suggestion: a person may know better.
"""
import subprocess

import librosa
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

from .film import ffmpeg

RATE = 44100
HOP = 128  # 2.9 ms, much finer than one video frame (41.7 ms)
BANDS = {"low": (30, 120), "body": (180, 1200), "click": (2000, 8000), "all": (30, 16000)}


def load(path):
    raw = subprocess.run([ffmpeg(), "-v", "error", "-i", path, "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.float32)


def envelopes(sound):
    """Loudness over time in each band, as amplitude."""
    out = {}
    # The low band needs a longer window to tell one bass cycle from the next.
    for size, names in ((2048, ("low",)), (512, ("body", "click", "all"))):
        power = np.abs(librosa.stft(sound, n_fft=size, hop_length=HOP, window="hann")) ** 2
        freq = librosa.fft_frequencies(sr=RATE, n_fft=size)
        for name in names:
            low, high = BANDS[name]
            out[name] = np.sqrt(power[(freq >= low) & (freq < high)].sum(0)) / size
    count = min(map(len, out.values()))
    return {name: value[:count] for name, value in out.items()}


def rises(level, gap=.09):
    """Times where a band jumps up, and how big each jump is."""
    lag = int(.03 * RATE / HOP)
    jump = np.zeros_like(level)
    jump[lag:] = np.maximum(level[lag:] - level[:-lag], 0)
    scale = np.percentile(level, 99) + 1e-9
    peaks, _ = find_peaks(jump, height=.18 * scale, distance=int(gap * RATE / HOP))
    # The jump is measured across `lag`, so the hit itself sits half of that earlier.
    return (peaks - lag / 2) * HOP / RATE, jump[peaks] / scale


def onset(sound, about, reach=.05):
    """The exact start of a hit near `about`, from the raw wave: where the level climbs fastest."""
    first = max(int((about - reach) * RATE), 0)
    piece = np.abs(sound[first:int((about + reach) * RATE)])
    if len(piece) < 600:
        return about
    level = uniform_filter1d(piece, 220)
    climb = level[220:] - level[:-220]
    return (first + int(climb.argmax()) + 110) / RATE


def hits(sound, env):
    found = []
    low_times, low_sizes = rises(env["low"])
    body_times, body_sizes = rises(env["body"])
    click_times, click_sizes = rises(env["click"])

    def near(times, sizes, t, reach=.035):
        close = np.abs(times - t) < reach
        return float(sizes[close].max()) if close.any() else 0.

    frame = RATE / HOP
    for t, size in zip(low_times, low_sizes):
        at = int(t * frame)
        held = env["low"][at + int(.18 * frame):at + int(.3 * frame)]
        top = env["low"][at:at + int(.1 * frame)]
        long = len(held) and len(top) and held.mean() > .5 * top.max()
        snap = near(click_times, click_sizes, t)
        kind = "kick+bass" if long and snap > .2 else "bass" if long else "kick"
        found.append({"kind": kind, "time": onset(sound, t) if snap > .2 else float(t), "weight": float(size)})
    for t, size in zip(body_times, body_sizes):
        click = near(click_times, click_sizes, t)
        if click > .25 and near(low_times, low_sizes, t) < .3:
            found.append({"kind": "snare", "time": onset(sound, t), "weight": float(.5 * size + .5 * click)})
    top = max((h["weight"] for h in found), default=1)
    for h in found:
        h["weight"] = round(min(h["weight"] / top, 1), 3)
        h["time"] = round(h["time"], 4)
    return sorted(found, key=lambda h: h["time"])


def beat_grid(sound):
    small = librosa.resample(sound, orig_sr=RATE, target_sr=22050)
    strength = librosa.onset.onset_strength(y=small, sr=22050, hop_length=256)
    tempo, frames = librosa.beat.beat_track(onset_envelope=strength, sr=22050, hop_length=256, units="time")
    beats = np.asarray(frames, float)
    if len(beats) > 8:  # a straight line through the beats is steadier than their average gap
        steps = np.round((beats - beats[0]) / np.median(np.diff(beats)))
        tempo = 60 / np.polyfit(steps, beats, 1)[0]
    return float(np.atleast_1d(tempo)[0]), beats


def steady_tempo(tempo, found, window=40):
    """Corrects the beat tracker with the drums themselves. One skipped beat is enough to pull its number off,
    so this tries every tempo within 4% and keeps the one whose half-beats the kicks and snares sit on best,
    judged in overlapping stretches so a break or a slowed-down ending can't spoil the rest."""
    times = np.array([h["time"] for h in found if h["kind"] != "bass"])
    sizes = np.array([h["weight"] for h in found if h["kind"] != "bass"])
    if len(times) < 16:
        return tempo
    tries = np.arange(tempo * .96, tempo * 1.04, .02)
    total = np.zeros(len(tries))
    for first in np.arange(0, max(times[-1] - window / 2, 1), window / 2):
        here = (times >= first) & (times < first + window)
        if here.sum() >= 12:
            turns = np.exp(2j * np.pi * np.outer(tries / 60 * 2, times[here] - first))
            total += np.abs(turns @ sizes[here])
    return float(tries[total.argmax()])


def right_count(tempo, beats, found, window=40):
    """The beat tracker sometimes counts a tempo the drums don't play, such as 106 in a song at 154.
    Every tempo from 80 to 180 is held against the hits. The tracker is overruled only when another one,
    that is not just half or double, fits clearly better. The beats are then laid out again."""
    times, sizes = (np.array([h[k] for h in found]) for k in ("time", "weight"))
    if len(times) < 40:
        return tempo, beats
    tries = np.arange(80, 180, .1)

    def fit(bpm):
        total = np.zeros(len(bpm))
        for first in np.arange(0, max(times[-1] - window / 2, 1), window / 2):
            here = (times >= first) & (times < first + window)
            if here.sum() >= 12:
                for part in (1, 2, 4):
                    total += np.abs(np.exp(2j * np.pi * np.outer(bpm / 60 * part, times[here] - first)) @ sizes[here])
        return total
    score = fit(tries)
    best = float(tries[score.argmax()])
    known = [tempo * x for x in (.5, 1, 2) if 80 <= tempo * x <= 180] or [tempo]
    if any(abs(best / k - 1) < .04 for k in known) or score.max() < 1.25 * max(fit(np.array([k + d for k in known for d in np.arange(-1, 1, .1)]))):
        return tempo, beats
    best = steady_tempo(best, found)
    gap = 60 / best
    shift = np.angle((np.exp(2j * np.pi * times / gap) * sizes).sum()) / (2 * np.pi) * gap % gap
    return best, np.arange(shift, times[-1], gap)


def find_drops(env, found, beats, tempo):
    """Every heavy hit scored by how much bigger the song is after it than before it."""
    frame = RATE / HOP
    bar = 4 * 60 / tempo
    power = {name: np.concatenate([[0], np.cumsum(env[name] ** 2)]) for name in ("low", "all")}
    scale = {name: np.sqrt(np.percentile(env[name] ** 2, 95)) + 1e-9 for name in power}

    def level(name, a, b):
        a, b = (int(np.clip(x * frame, 0, len(env["low"]))) for x in (a, b))
        return float(np.sqrt((power[name][b] - power[name][a]) / max(b - a, 1)) / scale[name])

    length = len(env["low"]) / frame
    out = []
    for h in found:
        t = h["time"]
        if "kick" not in h["kind"] and h["kind"] != "bass" or t < bar or t > length - 2 * bar:
            continue
        low_rise = level("low", t, t + 2 * bar) - level("low", t - bar, t - .02)
        full_rise = level("all", t, t + 2 * bar) - level("all", t - bar, t - .02)
        hush = 1 - level("all", t - 60 / tempo, t - .03)
        on_beat = np.abs(beats - t).min() < .06 if len(beats) else False
        score = 1.3 * low_rise + .8 * full_rise + .5 * hush + .5 * h["weight"] + (.15 if on_beat else 0)
        out.append({"time": t, "score": round(score, 3), "low_rise": round(low_rise, 3),
                    "full_rise": round(full_rise, 3), "hush_before": round(hush, 3)})
    best = []
    for d in sorted(out, key=lambda d: -d["score"]):
        if all(abs(d["time"] - other["time"]) > 2 * bar for other in best):
            best.append(d)
        if len(best) == 5:
            break
    return best


def read(path):
    sound = load(path)
    env = envelopes(sound)
    tempo, beats = beat_grid(sound)
    found = hits(sound, env)
    tempo, beats = right_count(steady_tempo(tempo, found), beats, found)
    step = int(.5 * RATE / HOP)
    curve = {n: [round(float(np.sqrt((env[n][i:i + step] ** 2).mean())), 4) for i in range(0, len(env[n]), step)]
             for n in ("low", "all")}
    return {"song": path, "length": round(len(sound) / RATE, 2), "tempo": round(tempo, 2),
            "beats": [round(float(b), 4) for b in beats], "hits": found,
            "drops": find_drops(env, found, beats, tempo), "level_every_half_second": curve}
