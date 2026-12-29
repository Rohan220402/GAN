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
from studio import build, film, lettering, people, review, songs, strokes, study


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


@pytest.fixture
def kit(tmp_path):
    """A page of 12 coloured tiles, and a photo of the same tiles in grey."""
    page = np.zeros((640, 360, 3), np.uint8)
    parts = []
    for i in range(12):
        x, y = i % 3, i // 3
        page[y * 160:(y + 1) * 160, x * 120:(x + 1) * 120] = (40 + 15 * i, 200 - 12 * i, 90 + 60 * (i % 2))
        parts.append({"name": f"tile {i}", "shape": [[x / 3, y / 4], [(x + 1) / 3, y / 4], [(x + 1) / 3, (y + 1) / 4], [x / 3, (y + 1) / 4]],
                      "view": "top" if i < 6 else "all", "scene": i > 9})
    cv2.imwrite(str(tmp_path / "page.png"), page)
    cv2.imwrite(str(tmp_path / "photo.png"), np.repeat(page.mean(2, keepdims=True), 3, 2).astype(np.uint8))
    k = {"page": "page.png", "photo": "photo.png", "backdrop": [200, 180, 150], "parts": parts, "views": {"top": [.5, .3, 1.8], "low": [.5, .7, 2]},
         "title": {"text": "ab c", "font": "poppins", "at": [.1, .05], "width": .5, "colour": [240, 90, 40]}}
    (tmp_path / "kit.json").write_text(json.dumps(k), "utf-8")
    return tmp_path, k


def fake_song(tempo, drop, seed, length=60):
    """What songs.read() returns, for a made-up song: loud beats, softer off-beats, a hush of two beats before the drop."""
    beat, r = 60 / tempo, np.random.default_rng(seed)
    hits = []
    for i in range(int(length / beat * 2)):
        t = (drop % beat) + i * beat / 2
        if t < length and not drop - 2 * beat < t < drop - .01:
            hits.append({"kind": "kick", "time": float(t), "weight": float(np.clip((.8 if i % 2 == 0 else .35) + r.normal(0, .1), .1, 1))})
    level = [.05 if drop - 2 * beat < i / 2 < drop else 1. for i in range(int(length * 2))]
    return {"length": length, "tempo": tempo, "hits": hits, "drops": [{"time": drop}], "level_every_half_second": {"all": level}}


@pytest.mark.parametrize("tempo,drop", [(92, 31.2), (128, 28.05), (150, 33.3), (61, 30.0)])
def test_the_build_is_timed_by_the_song_it_gets(kit, tempo, drop):
    s = fake_song(tempo, drop, 1)
    p = build.plan(kit[1], s)
    times = np.array([h["time"] for h in s["hits"]]) - p["start"]
    assert abs(p["drop"] / 30 - (drop - p["start"])) < .02 and p["apart"][0][1] == p["drop"]
    cuts = [c[0] / 30 for c in p["camera"][1:-1] if c[2] == "cut" and c[0] != p["apart"][0][0]]
    assert len(cuts) >= 4 and all(np.abs(times - c).min() < .034 for c in cuts)
    lands = [v for v in p["land"].values() if v >= 0]
    assert len(lands) == 11 and lands == sorted(lands) and len(set(lands)) == 11 and lands[-1] < p["apart"][0][0]
    assert all(a < b for a, b, *_ in p["photo"]) and all(x[1] <= y[0] for x, y in zip(p["photo"], p["photo"][1:]))
    assert [c[0] for c in p["camera"]] == sorted(c[0] for c in p["camera"])


def test_two_songs_give_two_cuts(kit):
    a, b = build.plan(kit[1], fake_song(92, 31.2, 1)), build.plan(kit[1], fake_song(128, 28.05, 2))
    assert build.moments(a) != build.moments(b)


def test_a_drop_with_no_room_is_refused(kit):
    with pytest.raises(ValueError, match="drop"):
        build.plan(kit[1], fake_song(100, 30, 1), drop=2.0)


def test_built_frames_start_bare_end_where_they_began_and_show_the_real_page(kit):
    folder, k = kit
    p = build.plan(k, fake_song(120, 30, 1))
    shot = build.Shot(folder, p, 180, 320)
    first, last = shot(0).astype(int), shot(p["frames"] - 1).astype(int)
    assert np.abs(first - last).mean() < 3
    full = next(q for q in p["photo"] if q[2] == "grow")
    real = shot(full[0] + 2).astype(int)
    assert np.abs(real[..., 0] - real[..., 2]).mean() < 6      # the photo is grey, the paper isn't


def test_a_hole_in_the_kit_is_found(kit):
    folder, k = kit
    assert not build.check(folder)["problems"]
    k["parts"].pop(4)
    (folder / "kit.json").write_text(json.dumps(k), "utf-8")
    build.load.cache_clear()
    assert build.check(folder)["uncovered"] > .05


def test_study_knows_synced_cuts_from_random_ones(tmp_path):
    times = beat(tmp_path / "s.wav")
    def clip(cuts, name):
        film.render(lambda n: flat(40 + 90 * (sum(n >= round(c * 30) for c in cuts) % 2)), 240, tmp_path / name, sound=tmp_path / "s.wav")
        return study.study(tmp_path / name)["cut_sync"]
    on, off = clip(times[1:12:2], "on.mp4"), clip(times[1:12:2] + .23, "off.mp4")
    assert on["on_a_hit"] > .8 > .3 > off["on_a_hit"] and on["by_chance"] < .4


def test_a_miscounted_tempo_is_put_right_but_a_good_one_is_left_alone():
    gap, r = 60 / 154, np.random.default_rng(4)
    found = [{"time": i * gap / 2 + r.normal(0, .004), "weight": 1. if i % 2 == 0 else .4, "kind": "kick"} for i in range(300)]
    tempo, beats = songs.right_count(106., np.arange(0, 58, .566), found)
    assert abs(tempo - 154) < .5
    assert np.abs((beats + gap / 4) % (gap / 2) - gap / 4).max() < .04
    for good in (154., 77.):
        assert songs.right_count(good, beats, found)[0] == good


def test_a_shadow_part_never_takes_a_beat_and_leaves_while_the_parts_are_apart(kit):
    folder, k = kit
    s = fake_song(120, 30, 1)
    before = build.plan(k, s)["land"]
    k["parts"].append({"name": "shade", "shape": k["parts"][0]["shape"], "scene": True, "shadow": True})
    (folder / "kit.json").write_text(json.dumps(k), "utf-8")
    p = build.plan(k, s)
    assert p["land"] == before | {"shade": max(before.values())}
    piece = next(x for x in build.load(folder)["pieces"] if x["name"] == "shade")
    at = lambda t: build._move(piece, p, t, 180, 320, p["land"]["shade"], False)
    assert at(p["land"]["shade"] - 1) is None and at(p["apart"][0][0]) is None and at(p["apart"][0][1] + 5) is not None


def test_near_parts_slide_past_far_ones_when_the_camera_swings_but_not_from_straight_ahead(kit):
    folder, k = kit
    pieces = build.load(folder)["pieces"]
    far, near = min(pieces, key=lambda q: q["z"]), max(pieces, key=lambda q: q["z"])
    still = (0., 0., 0., np.zeros(3))
    def spot(q, yaw):
        see = build._lens(np.array([.5, .5, 1., 0, yaw, 0]), 360, 640, 360, 640)
        return see(build._corners(q, still, 360, 640)).mean(0)
    for q in (far, near):
        assert np.abs(spot(q, 0) - q["corners"].mean(0)).max() < .5
    slide = lambda q: spot(q, 8)[0] - spot(q, 0)[0]
    assert abs(slide(near) - slide(far)) > 10


def test_an_object_with_its_own_background_lands_where_the_kit_says(kit):
    folder, k = kit
    thing = np.zeros((50, 100, 4), np.uint8)
    thing[10:40, 20:80] = 255
    cv2.imwrite(str(folder / "thing.png"), thing)
    k["parts"].append({"name": "thing", "image": "thing.png", "at": [.5, .25], "width": .5})
    (folder / "kit.json").write_text(json.dumps(k), "utf-8")
    q = next(q for q in build.load(folder)["pieces"] if q["name"] == "thing")
    assert np.abs(np.array(q["mid"]) - (180, 160)).max() < 2 and q["z"] == max(p["z"] for p in build.load(folder)["pieces"])
