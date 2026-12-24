"""Synthesize an original, cozy lo-fi Rhodes & marimba soundtrack + synced micro-SFX
for docs/week3_checkin/cale_week3_explainer.mp4 (75.0s, 44.1 kHz stereo WAV).
"""

from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, filtfilt

SR = 44100
DURATION = 75.0
N_SAMPLES = int(SR * DURATION)
BPM = 96.0
BEAT = 60.0 / BPM  # 0.625 s


def midi_to_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def add_stereo(buf: np.ndarray, t0: float, mono: np.ndarray, pan: float = 0.0, gain: float = 1.0):
    i0 = int(round(t0 * SR))
    if i0 >= N_SAMPLES or i0 + len(mono) <= 0:
        return
    src_start = max(0, -i0)
    dst_start = max(0, i0)
    length = min(len(mono) - src_start, N_SAMPLES - dst_start)
    if length <= 0:
        return
    seg = mono[src_start : src_start + length] * gain
    ang = (pan + 1.0) * 0.25 * np.pi
    buf[dst_start : dst_start + length, 0] += seg * np.cos(ang)
    buf[dst_start : dst_start + length, 1] += seg * np.sin(ang)


def synth_rhodes_note(hz: float, dur: float) -> np.ndarray:
    n = int(SR * dur)
    t = np.arange(n) / SR
    att = np.minimum(1.0, t / 0.018)
    dec = np.exp(-t * 0.70)
    rel = np.minimum(1.0, np.maximum(0.0, (dur - t) / 0.14))
    env = att * dec * rel
    tine_env = np.exp(-t * 14.0) * att
    trem = 1.0 + 0.032 * np.sin(2.0 * np.pi * 3.6 * t)
    sig = (
        1.00 * np.sin(2.0 * np.pi * hz * t)
        + 0.24 * np.sin(2.0 * np.pi * 2.0 * hz * t) * np.exp(-t * 1.4)
        + 0.08 * np.sin(2.0 * np.pi * 3.0 * hz * t) * tine_env
        + 0.04 * np.sin(2.0 * np.pi * 4.0 * hz * t) * tine_env
    )
    return sig * env * trem


def synth_marimba(hz: float, dur: float = 0.55) -> np.ndarray:
    n = int(SR * dur)
    t = np.arange(n) / SR
    att = np.minimum(1.0, t / 0.005)
    env = att * np.exp(-t * 7.2)
    ov = 0.18 * np.sin(2.0 * np.pi * 3.98 * hz * t) * np.exp(-t * 32.0)
    sig = np.sin(2.0 * np.pi * hz * t) + 0.12 * np.sin(2.0 * np.pi * 2.0 * hz * t) * np.exp(-t * 16.0) + ov
    return sig * env


def synth_bass(hz: float, dur: float) -> np.ndarray:
    n = int(SR * dur)
    t = np.arange(n) / SR
    att = np.minimum(1.0, t / 0.025)
    rel = np.minimum(1.0, np.maximum(0.0, (dur - t) / 0.12))
    env = att * np.exp(-t * 0.88) * rel
    sig = 0.88 * np.sin(2.0 * np.pi * hz * t) + 0.22 * np.sin(2.0 * np.pi * 2.0 * hz * t)
    return sig * env


def synth_soft_kick() -> np.ndarray:
    dur = 0.16
    t = np.arange(int(SR * dur)) / SR
    freq = 48.0 + 66.0 * np.exp(-t * 38.0)
    phase = 2.0 * np.pi * np.cumsum(freq) / SR
    env = np.minimum(1.0, t / 0.004) * np.exp(-t * 24.0)
    return np.sin(phase) * env


def synth_shaker(rng: np.random.Generator, accent: float = 1.0) -> np.ndarray:
    dur = 0.065
    n = int(SR * dur)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n)
    b, a = butter(2, [3800 / (SR / 2), 8200 / (SR / 2)], btype="band")
    filt = filtfilt(b, a, noise)
    env = np.minimum(1.0, t / 0.006) * np.exp(-t * 58.0)
    return filt * env * accent


def synth_thump_boing() -> np.ndarray:
    """Playful cartoon soft landing thump + tiny rubbery bounce."""
    dur = 0.34
    t = np.arange(int(SR * dur)) / SR
    freq = 75.0 + 95.0 * np.exp(-t * 18.0) + 22.0 * np.sin(2.0 * np.pi * 11.0 * t) * np.exp(-t * 9.0)
    phase = 2.0 * np.pi * np.cumsum(freq) / SR
    env = np.minimum(1.0, t / 0.006) * np.exp(-t * 9.5)
    return np.sin(phase) * env


def synth_plug_pop(rng: np.random.Generator) -> np.ndarray:
    """Crisp cartoon plug unplug pop."""
    dur = 0.18
    n = int(SR * dur)
    t = np.arange(n) / SR
    freq = 160.0 + 460.0 * np.exp(-t * 28.0)
    pop = np.sin(2.0 * np.pi * np.cumsum(freq) / SR) * np.exp(-t * 22.0)
    click = rng.standard_normal(n)
    b, a = butter(2, [1800 / (SR / 2), 5400 / (SR / 2)], btype="band")
    click = filtfilt(b, a, click) * np.exp(-t * 55.0) * 0.45
    return 0.7 * pop + click


def synth_whoosh(rng: np.random.Generator) -> np.ndarray:
    """Soft airy slide whoosh."""
    dur = 0.45
    n = int(SR * dur)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n)
    b, a = butter(2, [350 / (SR / 2), 1800 / (SR / 2)], btype="band")
    filt = filtfilt(b, a, noise)
    env = np.sin(np.pi * (t / dur)) ** 1.4
    return filt * env


def synth_poof_chime(rng: np.random.Generator) -> np.ndarray:
    """Playful comic POOF + bright sparkle chime for blocked trivia."""
    dur = 0.65
    n = int(SR * dur)
    t = np.arange(n) / SR
    pop_f = 240.0 * np.exp(-t * 14.0) + 75.0
    pop = np.sin(2.0 * np.pi * np.cumsum(pop_f) / SR) * np.exp(-t * 20.0)
    puff = rng.standard_normal(n)
    b, a = butter(2, 1600 / (SR / 2), btype="low")
    puff = filtfilt(b, a, puff) * np.exp(-t * 18.0) * 0.4
    ch1 = synth_marimba(midi_to_hz(83), 0.45)  # B5
    ch2 = synth_marimba(midi_to_hz(86), 0.50)  # D6
    out = 0.55 * pop + puff
    out[: len(ch1)] += 0.36 * ch1
    off = int(0.08 * SR)
    out[off : off + len(ch2)] += 0.42 * ch2[: max(0, n - off)]
    return out


def add_warm_reverb(stereo: np.ndarray) -> np.ndarray:
    out = stereo.copy()
    taps = [
        (0.037, 0.14, 0.08),
        (0.071, 0.07, 0.13),
        (0.118, 0.09, 0.06),
        (0.173, 0.05, 0.08),
    ]
    for delay_s, gl, gr in taps:
        d = int(delay_s * SR)
        out[d:, 0] += stereo[:-d, 1] * gl
        out[d:, 1] += stereo[:-d, 0] * gr
    return out


def generate_soundtrack(out_wav: Path) -> dict:
    rng = np.random.default_rng(73)
    mix = np.zeros((N_SAMPLES, 2), dtype=np.float64)

    # Fresh bright-cozy 4-bar chord progression in G major: Gmaj7 -> Em9 -> Cmaj7 -> D9
    prog = [
        (43, [55, 59, 62, 66]),  # Gmaj7
        (40, [52, 59, 62, 66]),  # Em9
        (36, [48, 55, 59, 64]),  # Cmaj7
        (38, [50, 57, 60, 64]),  # D9
    ]

    # Playful G major pentatonic marimba melody
    melodies = [
        [(0.0, 71), (1.5, 74), (2.5, 76), (3.5, 74)],  # bar 0 (Gmaj7)
        [(0.0, 71), (1.0, 69), (2.0, 67), (3.0, 71)],  # bar 1 (Em9)
        [(0.0, 76), (1.5, 74), (2.5, 71), (3.5, 69)],  # bar 2 (Cmaj7)
        [(0.0, 69), (1.0, 71), (2.0, 74), (3.0, 79)],  # bar 3 (D9)
    ]

    bar_len = 4.0 * BEAT  # 2.5 s
    n_bars = int(DURATION / bar_len) + 1
    kick = synth_soft_kick()

    for bar in range(n_bars):
        t_bar = bar * bar_len
        if t_bar >= DURATION - 1.8:
            break
        bass_m, chord_ms = prog[bar % 4]
        energy = 0.86 if t_bar < 17.5 else (0.96 if t_bar < 59.0 else 1.06)

        for idx, m in enumerate(chord_ms):
            pan = -0.35 + 0.70 * (idx / max(1, len(chord_ms) - 1))
            note = synth_rhodes_note(midi_to_hz(m), bar_len * 0.96)
            add_stereo(mix, t_bar + idx * 0.028, note, pan=pan, gain=0.115 * energy)

        add_stereo(mix, t_bar, synth_bass(midi_to_hz(bass_m), 2.3 * BEAT), pan=-0.05, gain=0.17 * energy)
        add_stereo(mix, t_bar + 2.5 * BEAT, synth_bass(midi_to_hz(bass_m), 1.4 * BEAT), pan=0.05, gain=0.13 * energy)

        for beat_off, m in melodies[bar % 4]:
            t_note = t_bar + beat_off * BEAT
            if t_note >= DURATION - 2.4:
                continue
            m_use = m + (12 if (t_bar >= 60.0 and beat_off >= 2.0) else 0)
            plk = synth_marimba(midi_to_hz(m_use), 0.55)
            pan = -0.24 if (bar % 2 == 0) else 0.24
            add_stereo(mix, t_note, plk, pan=pan, gain=0.12 * energy)
            add_stereo(mix, t_note + 0.75 * BEAT, plk, pan=-pan, gain=0.04 * energy)

        if 1 <= bar and t_bar < DURATION - 3.6:
            add_stereo(mix, t_bar, kick, pan=0.0, gain=0.13)
            add_stereo(mix, t_bar + 2.5 * BEAT, kick, pan=0.0, gain=0.09)
            for eighth in range(8):
                acc = 0.032 if eighth % 2 == 0 else 0.018
                sh = synth_shaker(rng, accent=acc)
                add_stereo(mix, t_bar + eighth * 0.5 * BEAT, sh, pan=0.22 if eighth % 2 else -0.22, gain=1.0)

    # Final resolving warm Gmaj9 chord at t = 72.1s
    for idx, m in enumerate([55, 59, 62, 66, 69, 74]):
        pan = -0.4 + 0.8 * (idx / 5.0)
        add_stereo(mix, 72.1 + idx * 0.045, synth_rhodes_note(midi_to_hz(m), 2.85), pan=pan, gain=0.11)

    # Synced playful micro-SFX
    # Soft scene transition taps
    for st in [7.5, 17.5, 26.5, 37.5, 50.0, 59.0, 67.5]:
        add_stereo(mix, st, synth_marimba(midi_to_hz(79), 0.28), pan=0.0, gain=0.10)

    # Beat 1: Giant AI lands softly on laptop (t=2.35s)
    add_stereo(mix, 2.35, synth_thump_boing(), pan=0.2, gain=0.26)

    # Beat 2: Split chime (t=9.5s)
    for i, m in enumerate([74, 79]):
        add_stereo(mix, 9.5 + i * 0.11, synth_marimba(midi_to_hz(m), 0.45), pan=-0.15 + 0.3 * i, gain=0.14)

    # Beat 3: Books whoosh off (t=18.4s), brain lands on laptop (t=21.3s), stamp thud (t=23.35s)
    add_stereo(mix, 18.4, synth_whoosh(rng), pan=-0.35, gain=0.18)
    for i, m in enumerate([74, 79, 83]):
        add_stereo(mix, 21.25 + i * 0.07, synth_marimba(midi_to_hz(m), 0.42), pan=0.0, gain=0.12)
    add_stereo(mix, 23.35, synth_thump_boing(), pan=0.3, gain=0.18)

    # Beat 4: Orange plug pulls out (t=31.1s) + lookup() bright discovery chime (t=32.3s)
    add_stereo(mix, 31.1, synth_plug_pop(rng), pan=-0.25, gain=0.26)
    for i, m in enumerate([79, 86]):
        add_stereo(mix, 32.3 + i * 0.09, synth_marimba(midi_to_hz(m), 0.50), pan=0.2, gain=0.16)

    # Beat 5: Sticky note whispers onto conveyor (t=41.5s) + lands in Final Answer (t=46.6s)
    add_stereo(mix, 41.5, synth_plug_pop(rng), pan=-0.2, gain=0.20)
    add_stereo(mix, 46.6, synth_marimba(midi_to_hz(81), 0.45), pan=0.35, gain=0.15)

    # Beat 6: Gate clacks down (t=51.4s), POOF! (t=52.3s), Zorbia! checkmark chime (t=56.0s)
    add_stereo(mix, 51.35, synth_thump_boing(), pan=-0.05, gain=0.16)
    add_stereo(mix, 52.28, synth_poof_chime(rng), pan=0.0, gain=0.27)
    for i, m in enumerate([79, 83, 86]):
        add_stereo(mix, 56.0 + i * 0.08, synth_marimba(midi_to_hz(m), 0.45), pan=0.25, gain=0.15)

    # Beat 7: Three milestone trail pings
    for idx, (tm, mn) in enumerate([(59.7, 74), (61.4, 79), (63.3, 86)]):
        add_stereo(mix, tm, synth_marimba(midi_to_hz(mn), 0.48), pan=-0.3 + 0.3 * idx, gain=0.14)

    # Subtle room reverb + cozy warmth lowpass
    mix = add_warm_reverb(mix)
    b_lp, a_lp = butter(2, 9200 / (SR / 2), btype="low")
    mix[:, 0] = filtfilt(b_lp, a_lp, mix[:, 0])
    mix[:, 1] = filtfilt(b_lp, a_lp, mix[:, 1])

    # Smooth fade-in (0.7s) and fade-out (2.2s)
    fi = int(0.7 * SR)
    fo = int(2.2 * SR)
    mix[:fi] *= np.linspace(0.0, 1.0, fi)[:, None] ** 1.5
    mix[-fo:] *= np.linspace(1.0, 0.0, fo)[:, None] ** 1.8

    # Warm soft saturation + cozy background loudness (-17.0 dBFS RMS, peak <= -2 dBFS)
    mix = np.tanh(mix * 1.15)
    rms = float(np.sqrt(np.mean(mix ** 2)))
    target_rms = 10 ** (-17.0 / 20.0)
    mix *= target_rms / max(rms, 1e-9)
    peak = float(np.max(np.abs(mix)))
    if peak > 0.76:
        mix *= 0.76 / peak

    pcm = np.clip(mix * 32767.0, -32768, 32767).astype(np.int16)
    wavfile.write(str(out_wav), SR, pcm)

    final_rms_db = 20.0 * np.log10(float(np.sqrt(np.mean((pcm / 32767.0) ** 2))) + 1e-12)
    final_peak_db = 20.0 * np.log10(float(np.max(np.abs(pcm / 32767.0))) + 1e-12)
    return {"path": str(out_wav), "duration": DURATION, "rms_db": round(final_rms_db, 2), "peak_db": round(final_peak_db, 2)}


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "soundtrack.wav"
    info = generate_soundtrack(out)
    print(f"Generated {info['path']} ({info['duration']:.1f}s, RMS={info['rms_db']} dBFS, peak={info['peak_db']} dBFS)")
