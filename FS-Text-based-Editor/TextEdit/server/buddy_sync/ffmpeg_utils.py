"""Buddy's ffmpeg helpers, as audio_sync and otio_engine use them, decoding with PyAV instead of
an ffmpeg program (the plugin already has PyAV; the "ffmpeg_path" arguments are accepted and
ignored). decode_mono_pcm returns what Buddy's does: raw little-endian float32 mono PCM bytes,
every audio stream (or just the given channels) mixed down."""
import numpy as np


class NoAudioStreamError(RuntimeError):
    """The file has no audio stream at all (a video-only camera file, say)."""


def find_ffmpeg(override_path=None):
    return "pyav"


def audio_channel_layout(ffmpeg_path, file_path, timeout=60):
    """Channel counts per audio stream ([2, 2, 1]); [] if none or unreadable."""
    import av
    try:
        with av.open(file_path) as c:
            return [int(s.codec_context.channels or 1) for s in c.streams if s.type == "audio"]
    except Exception:
        return []


def count_audio_streams(ffmpeg_path, file_path, timeout=60):
    return len(audio_channel_layout(ffmpeg_path, file_path, timeout))


def channels_for_track(layout, track_count, track_index):
    """Which channels (counted straight through every stream) make up one of a clip's audio
    tracks; None if the layout can't be divided into track_count tracks (Buddy's rule)."""
    if not layout or track_count <= 0 or not (0 <= track_index < track_count):
        return None
    total = sum(layout)
    if len(layout) == track_count:
        first = sum(layout[:track_index])
        return list(range(first, first + layout[track_index]))
    if total % track_count == 0:
        per = total // track_count
        return list(range(track_index * per, track_index * per + per))
    return None


def terminate_active():
    pass


def decode_mono_pcm(ffmpeg_path, file_path, sample_rate, max_seconds=None, start_seconds=None,
                    channels=None, timeout=120):
    import av
    layout = audio_channel_layout(None, file_path)
    if not layout:
        raise NoAudioStreamError(f"{file_path} has no audio stream")
    start = float(start_seconds or 0.0)
    want = int(round(float(max_seconds) * sample_rate)) if max_seconds else None
    mixes = []
    with av.open(file_path) as c:
        streams = [s for s in c.streams if s.type == "audio"]
        first_ch = 0
        for st in streams:
            n_ch = int(st.codec_context.channels or 1)
            mine = list(range(first_ch, first_ch + n_ch))
            first_ch += n_ch
            pick = [k - mine[0] for k in mine if channels is None or k in channels]
            if not pick:
                continue
            if start >= 0.001:
                c.seek(int(start / st.time_base), stream=st, any_frame=False, backward=True)
            rs = av.AudioResampler(format="fltp", layout=None, rate=sample_rate)
            out, got, t0 = [], 0, None
            for frame in c.decode(st):
                if t0 is None:
                    t0 = float(frame.pts * st.time_base) if frame.pts is not None else 0.0
                for r in rs.resample(frame):
                    a = r.to_ndarray()
                    a = a[[p for p in pick if p < a.shape[0]] or [0]].mean(axis=0)
                    out.append(a.astype(np.float32))
                    got += len(a)
                if want is not None and got > want + int((start - (t0 or 0)) * sample_rate) + sample_rate:
                    break
            x = np.concatenate(out) if out else np.zeros(0, np.float32)
            skip = max(0, int(round((start - (t0 or 0.0)) * sample_rate))) if start >= 0.001 else 0
            x = x[skip:]
            if want is not None:
                x = x[:want]
            mixes.append(x)
    if not mixes:
        return b""
    n = max(len(m) for m in mixes)
    mix = np.zeros(n, np.float32)
    for m in mixes:
        mix[:len(m)] += m
    return mix.astype("<f4").tobytes()
