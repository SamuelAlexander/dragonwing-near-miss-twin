"""The 3D view: it draws, it is not mirrored, and the hidden walker is really hidden.

    .venv/bin/python -m pytest -q tests/test_render3d.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from render_looks import WALKER, shots, stage                  # noqa: E402
from twin.render3d import LOOKS, View3D, lerp, orbit, project  # noqa: E402

SIZE = (1920, 1080)
PLAN = json.loads((ROOT / "configs/warehouse_022.json").read_text())


@pytest.fixture(scope="module", params=list(LOOKS))
def view(request):
    v = View3D(PLAN, SIZE, look=request.param)
    yield v
    v.release()


def changed(view, state, camera, hide):
    """The pixels that differ when some objects are left out."""
    a = view.draw(state, camera)
    b = view.draw({**state, "hide": hide}, camera)
    return np.abs(a.astype(int) - b).max(2) > 0


def same(a, b):
    """Equal but for GPU rounding: one grey level on a handful of pixels (seen on a Mac: 1 pixel, on the first frame)."""
    d = np.abs(np.asarray(a).astype(int) - b); return d.max() <= 1 and (d.max(2) > 0).sum() <= 10


def test_the_overview_is_not_empty(view):
    image = view.draw(*shots(stage())["overview"])
    assert image.shape == (1080, 1920, 3) and image.dtype == np.uint8
    assert image.std() > 10
    red = (image[..., 0] > 200) & (image[..., 1] < 90) & (image[..., 2] < 95)
    assert red.mean() > 0.02                                    # the conflict stretch
    assert view.triangles < 400_000


def test_lower_points_are_lower_in_the_picture_and_left_is_left(view):
    camera = orbit((-62.0, -84.0, 1.0), 8, -90, 5, 40)          # north is ahead, so west is on the left
    uv, _ = project(camera, SIZE, [[-62, -84, 1.7], [-62, -84, 0.1], [-63.5, -84, 1], [-60.5, -84, 1]])
    assert uv[1, 1] > uv[0, 1] and uv[2, 0] < uv[3, 0]
    # and the pixels agree with the projection: one person, where they stand
    for x in (-63.5, -60.5):
        person = {"kind": "person", "id": 7, "xy": [x, -84], "yaw": 0.0, "speed": 1.2, "phase": 0.0, "path": [], "sigma": []}
        rows, cols = np.nonzero(changed(view, {"objects": [person], "conflicts": []}, camera, [7]))
        want, _ = project(camera, SIZE, [[x, -84, 1.72], [x, -84, 0.0]])
        assert abs(np.median(cols) - want[:, 0].mean()) < 60
        assert abs(rows.min() - want[0, 1]) < 15 and rows.max() > want[1, 1] - 25


def test_the_walker_is_hidden_from_the_driver_until_revealed(view):
    s = shots(stage())
    hidden, shown = (int(changed(view, *s[k], [WALKER]).sum()) for k in ("driver", "reveal"))
    print(view.look["ground"], "walker pixels: driver", hidden, "reveal", shown)
    assert hidden == 0
    assert shown > 2000


def test_the_camera_move_starts_and_ends_on_its_cameras():
    a, b = orbit((0, 0, 0), 20, 60, 40, 32), orbit((3, 1, 1), 5, -80, 5, 60)
    for t, c in ((0, a), (1, b)):
        assert np.allclose(lerp(a, b, t)["eye"], c["eye"]) and np.allclose(lerp(a, b, t)["target"], c["target"])


def test_stream_gives_the_same_pictures_one_frame_later(view):
    a, b = shots(stage())["overview"], shots(stage())["driver"]
    first = view.stream(*a)
    if first is None:                                           # a fresh view has no frame before this one
        first = view.stream(*a)
    late = view.stream(*b)
    assert same(late[::-1, :, :3], view.draw(*a))
