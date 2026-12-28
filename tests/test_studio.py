import json
import subprocess
import sys
import wave
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import art
import install
from studio import film, lettering, people, review, songs, strokes


def flat(value, w=120, h=160):
    return np.full((h, w, 3), value, np.uint8)


def test_demo_makes_a_poster_and_a_clip_that_pass(tmp_path):
    from studio import demo
    r = demo.run(tmp_path)
    assert r["poster_check"]["size"] == [1200, 1500] and not r["poster_check"]["problems"]
    c = r["clip_check"]
    assert c["frames"] == 60 and c["size"] == [720, 900] and not c["problems"]
    assert abs(c["hits"][0]["off_ms"]) <= 34


def test_a_clip_with_a_bad_loop_and_too_many_flashes_is_caught(tmp_path):
    film.render(lambda n: flat(230 if n % 4 < 2 else 20), 58, tmp_path / "flash.mp4")
    said = film.measure(tmp_path / "flash.mp4")["problems"]
    assert any("flashes" in p for p in said)
    film.render(lambda n: flat(30 + n * 3), 60, tmp_path / "ramp.mp4")
    assert any("loop" in p for p in film.measure(tmp_path / "ramp.mp4")["problems"])


def test_a_hit_with_nothing_on_it_is_caught(tmp_path):
    film.render(lambda n: flat(60 if n < 30 else 160), 60, tmp_path / "a.mp4")
    r = film.measure(tmp_path / "a.mp4", [1.0, 1.6])
    assert r["hits"][0]["off_ms"] == 0
    assert [p for p in r["problems"] if "1.60" in p] and not [p for p in r["problems"] if "1.00" in p]


def beat(path, seconds=8, rate=44100):
    t = np.arange(int(.12 * rate)) / rate
    kick = np.sin(2 * np.pi * (50 * t + 3 * (1 - np.exp(-t * 40)))) * np.exp(-t * 22)
    x = np.zeros(seconds * rate)
    times = np.arange(.5, seconds - .5, .5)
    for s in times:
        i = int(s * rate)
        x[i:i + len(kick)] += kick * .8
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1), f.setsampwidth(2), f.setframerate(rate)
        f.writeframes((x * 32000).astype(np.int16).tobytes())
    return times


def test_song_reader_finds_the_kicks(tmp_path):
    times = beat(tmp_path / "s.wav")
    r = songs.read(tmp_path / "s.wav")
    found = np.array([h["time"] for h in r["hits"]])
    assert all(np.abs(found - t).min() < .03 for t in times)
    assert min(abs(r["tempo"] - x) for x in (60, 120, 240)) < 2


def test_sound_is_added_without_changing_the_picture(tmp_path):
    beat(tmp_path / "s.wav")
    film.render(lambda n: flat(90), 45, tmp_path / "a.mp4")
    film.add_sound(tmp_path / "a.mp4", tmp_path / "s.wav", 1.0, tmp_path / "b.mp4")
    assert film.measure(tmp_path / "b.mp4")["frames"] == 45


def test_no_face_is_said_plainly():
    assert people.photo_report(flat(128, 800, 1000))["problems"] == ["no face found"]


def test_hindi_is_shaped_into_joined_letters():
    plain = sum(len(lettering.outlines(c, "khand", "plain", 0)) for c in "कष")
    assert lettering.outlines("क्ष", "khand", "plain", 0) and len(lettering.outlines("क्ष", "khand", "plain", 0)) < plain + 2


def test_strokes_can_be_drawn_part_way():
    line = [[(20, 80, 12), (60, 70, 14), (110, 80, 12)]]
    half, whole = (strokes.lay(line, 128, 160, until=u)[0].sum() for u in (.5, 1))
    assert 0 < half < whole


def test_review_sheet_is_written(tmp_path):
    cv2.imwrite(str(tmp_path / "p.png"), flat(90, 1200, 1500))
    review.poster(tmp_path / "p.png", tmp_path / "s.jpg", [tmp_path / "p.png"])
    assert cv2.imread(str(tmp_path / "s.jpg")) is not None


def test_new_makes_a_log(tmp_path, monkeypatch, capsys):
    (tmp_path / "guides").mkdir()
    (tmp_path / "guides" / "LOG_TEMPLATE.md").write_text((ROOT / "guides" / "LOG_TEMPLATE.md").read_text("utf-8"), "utf-8")
    monkeypatch.setattr(art, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["art.py", "new", "Some Name, Title"])
    with pytest.raises(SystemExit) as e:
        art.main()
    assert e.value.code == 0
    assert "Some Name, Title" in (tmp_path / "work" / "some-name-title" / "LOG.md").read_text("utf-8")


@pytest.fixture
def repo(tmp_path, monkeypatch):
    git = lambda *a: subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@example.com", *a], check=True, capture_output=True)
    git("init")
    monkeypatch.setattr(art, "ROOT", tmp_path)
    return tmp_path, git


def test_safe_finds_private_things_even_after_they_are_deleted(repo, capsys):
    folder, git = repo
    (folder / "ok.md").write_text("hello")
    git("add", "."), git("commit", "-m", "a")
    assert art.safe(None) == 0
    (folder / "notes.md").write_text("write to someone" + "@" + "studio.com, key ghp_" + "a1B2" * 9)
    (folder / "photo.jpg").write_bytes(b"\xff\xd8\0")
    git("add", "."), git("commit", "-m", "b")
    git("rm", "-q", "notes.md", "photo.jpg"), git("commit", "-m", "c")
    capsys.readouterr()
    assert art.safe(None) == 1
    said = capsys.readouterr().out
    assert "email address" in said and "key or token" in said and "photo.jpg" in said


def test_installed_command_points_at_this_folder():
    text = install.stub()
    assert text.startswith("---\nname: art\n") and str(ROOT) in text and install.MARK in text
