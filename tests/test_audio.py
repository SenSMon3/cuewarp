import pytest
from cuewarp import audio


@pytest.mark.parametrize("ms", [10, 20, 30])
def test_byte_boundaries(ms):
    raw = bytes(range(256)) * 5
    blocks = list(audio.frames([raw[i : i + 7] for i in range(0, len(raw), 7)], ms))
    assert all(len(f) == ms * 32 for f in blocks)
    assert b"".join(blocks)[: len(raw)] == raw
    with pytest.raises(ValueError, match="byte"):
        list(audio.frames([b"a"], ms))


def test_filter():
    assert audio.smooth([0, 1, 0, 0, 1, 1, 0, 1, 1], 1).tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 1]
    assert audio.smooth([0, 1, 0], 0).tolist() == [0, 1, 0]


def fixture(path, rate=16000):
    import wave

    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(bytes(rate * 2))
    return path


def test_wav(tmp_path):
    assert len(b"".join(audio.wav_chunks(fixture(tmp_path / "a.wav")))) == 32000
    with pytest.raises(ValueError, match="16 kHz"):
        list(audio.wav_chunks(fixture(tmp_path / "b.wav", 44100)))


def test_limit():
    def on(data, rate):
        return data[0] == 1 and rate == 16000

    assert audio.detect([b"\x01" + bytes(1279)], 20, on).tolist() == [1, 0]
    with pytest.raises(ValueError, match="limit"):
        audio.detect([bytes(32000)], 10, on, limit=2)
    with pytest.raises(ValueError, match="empty"):
        audio.detect([], 20, on)


def test_resample(tmp_path):
    import shutil

    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg unavailable")
    wav = fixture(tmp_path / "some space.wav", 44100)
    assert len(b"".join(audio.ffmpeg_chunks(wav))) == 32000
    with pytest.raises(ValueError, match="FFmpeg"):
        list(audio.ffmpeg_chunks(wav, stream=5))


def test_webrtc(tmp_path):
    pytest.importorskip("webrtcvad")
    bits = audio.listen(fixture(tmp_path / "silence.wav"), 20)
    assert len(bits) == 50 and not bits.any()


def test_every_split():
    raw = bytes(range(256)) * 9
    expected = list(audio.frames([raw], 20))
    for n in range(len(raw) + 1):
        assert list(audio.frames([raw[:n], raw[n:]], 20)) == expected
