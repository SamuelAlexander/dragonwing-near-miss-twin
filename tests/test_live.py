"""The live screen's parts: pictures match their frame, the heat map is where the alerts were, the screen is composed right.

    .venv/bin/python -m pytest -q tests/test_live.py
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "src"), str(ROOT / "app"), str(ROOT / "scripts")]
from live import Twin, totals                      # noqa: E402
from twin.heat import HeatMap                      # noqa: E402
from twin.pictures import SIZE, SLOTS, Pictures    # noqa: E402
from twin.render3d import orbit                    # noqa: E402
from twin.screen import Screen                     # noqa: E402
from test_render3d import same                     # noqa: E402
PLAN = json.loads((ROOT / "configs/warehouse_022.json").read_text())


def picture(v): return np.full((SIZE[1], SIZE[0], 4), v, np.uint8)


def test_a_picture_is_found_by_its_frame_number_and_never_by_another(tmp_path):
    writer = Pictures(tmp_path / "ring", 2, create=True); reader = Pictures(tmp_path / "ring", 2)
    writer.put(1, 5, picture(9).tobytes()); assert (reader.get(1, 5) == 9).all()
    assert reader.get(0, 5) is None and reader.get(1, 6) is None and reader.get(1, 5 + SLOTS) is None
    writer.put(1, 5 + SLOTS, picture(7)); assert reader.get(1, 5) is None and (reader.get(1, 5 + SLOTS) == 7).all()


def test_heat_is_strongest_where_the_alerts_were():
    h = HeatMap(PLAN["floor"]); [h.add((-64, -82)) for _ in range(2)]; h.add((-50, -90)); g = h.level(); y, x = np.unravel_index(g.argmax(), g.shape)
    assert abs(h.x[x] + 64) < .3 and abs(h.y[y] + 82) < .3 and g.max() < 1 and h.count == 3


def test_the_screen_shows_each_camera_in_its_tile_its_boxes_and_the_heat():
    s = Screen(PLAN, cams=4); state, camera = dict(objects=[], conflicts=[]), orbit((-62.5, -82.5, .5), 25, -75, 55)
    tiles = [(picture(40 * (i + 1)), []) for i in range(4)]; tiles[2] = (tiles[2][0], [((800, 400, 1000, 900), "forklift", False), ((100, 400, 300, 900), "person", True)])
    a = s.draw(state, camera, tiles, dict(alert=None, totals=()))
    for i in range(4): assert (a[i * 270 + 200, 400] == 40 * (i + 1)).all()
    assert tuple(a[540 + 160, 201]) == (30, 158, 255) and tuple(a[540 + 160, 27]) == (240, 52, 58)
    h = HeatMap(PLAN["floor"]); [h.add((-62.5, -82.5)) for _ in range(3)]; s.view.set_heat(h.level(), h.rect)
    calm, hot = s.draw(state, camera, tiles, {}), s.draw(dict(state, heat=1.0), camera, tiles, {})
    assert same(calm[:, 482:], a[:, 482:]) and int(hot[540, 1200, 0]) - int(hot[540, 1200, 2]) > 100 > int(calm[540, 1200, 0]) - int(calm[540, 1200, 2])
    warned = s.draw(state, camera, tiles, dict(alert=(1.9, True), totals=())); assert tuple(warned[44, 530]) == (178, 24, 32) and s.stream(state, camera, tiles, {}) is None
    assert same(s.stream(state, camera, tiles, {})[..., :3], calm); s.view.release()


def test_moving_and_idle_time_are_counted_for_forklifts_only():
    from feed import staged
    from twin.geometry import load_cameras
    from twin.sight import Plan
    scene = next(Path.home().glob("Datasets/smartspaces-2026/*/Warehouse_022")); twin, now = Twin(load_cameras(scene), Plan.load(ROOT / "configs/warehouse_022.json")), {}
    for r in staged(scene):
        now[r["cam"]] = [tuple(b) for b in r["boxes"]]
        if r["cam"] == 3: twin.step(r["frame"] / 30, [now[c] for c in range(4)])
    s = twin.status(); assert 8 < s["moving_s"] < 12.1 and s["idle_s"] < .5 and s["alerts"] == 1 == twin.heat.count and totals(s)[0][1][0].startswith("0:")
    assert 4.0 < twin.events[0]["t"] < 5.0 and twin.events[0]["blind"]


def test_driver_is_not_a_pedestrian():
    from twin.tracker import aboard
    truck = ("forklift", .9, 100, 100, 200, 300)
    assert aboard((130, 120, 170, 210), [truck])                 # in the seat
    assert not aboard((130, 120, 170, 295), [truck])             # feet on the floor before the truck
    assert not aboard((180, 120, 240, 210), [truck])             # half beside it
    assert not aboard((130, 120, 170, 210), [("person", .9, 100, 100, 200, 300)])


def test_open_hall_hides_nobody():
    from twin.sight import Plan
    plan = Plan.load(Path(__file__).resolve().parents[1] / "configs/hall_b.json")
    assert plan.clear([[0, -5], [1, -18]], [[5, -15], [9, -1]]).all()


def drive(boxes_of, seconds=3.0):
    """A truck crosses two cameras' view; only camera 0 ever boxes it. boxes_of(camera, truck x) gives camera 1's person box."""
    from twin.geometry import load_cameras
    from twin.tracker import FloorTracker
    cams = load_cameras(next(Path.home().glob("Datasets/smartspaces-2026/*/Warehouse_022")))[:2]; tracker = FloorTracker(cams); people = []
    for i in range(int(seconds * 15)):
        x = -66 + 1.5 * i / 15; at = np.array([x, -83.0])
        corners = np.array([[at[0] + dx, at[1] + dy, z] for dx in (-1.2, 1.2) for dy in (-.6, .6) for z in (0, 2.05)]); uv, _ = cams[0].project(corners)
        rows = [[("forklift", .9, *uv.min(0), *uv.max(0))], [("person", .9, *boxes_of(cams[1], at))]]
        people += [t.id for t in tracker.step(i / 15, rows) if t.kind == "person"]
    assert any(t.kind == "forklift" and t.confirmed and t.speed > .5 for t in tracker.tracks); return people


def upright(cam, at, low, high):
    uv, z = cam.project(np.array([[*at, high], [*at, low]])); half = .3 * cam.K[0, 0] / z.mean(); u = uv[:, 0].mean()
    return u - half, uv[0, 1], u + half, uv[1, 1]


def test_driver_seen_by_a_camera_that_misses_the_truck_is_not_a_pedestrian():
    assert len(drive(lambda cam, at: upright(cam, at, .7, 1.98))) < 15                                 # gone within a second: half to learn that the truck moves, half in its seat
    beside = drive(lambda cam, at: upright(cam, at + [0, 2.0], 0, 1.75)); assert len(beside) > 30 and len(set(beside)) == 1      # walks along beside it
    still = drive(lambda cam, at: upright(cam, (-64.0, -84.5), 0, 1.75)); assert len(still) > 30 and len(set(still)) == 1       # the truck passes close by
