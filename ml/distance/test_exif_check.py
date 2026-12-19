"""read_exif returns the UPRIGHT size (dist-003c). Synthetic image made in the test; no real photo."""
import pytest

PIL = pytest.importorskip("PIL.Image")

from ml.distance.exif_check import TAG_ORIENTATION, read_exif


def _make(tmp_path, orientation):
    from PIL import Image

    im = Image.new("RGB", (40, 30), (120, 120, 120))  # stored size 40 x 30
    exif = Image.Exif()
    if orientation is not None:
        exif[TAG_ORIENTATION] = orientation
    p = tmp_path / f"o{orientation}.jpg"
    im.save(p, exif=exif)
    return str(p)


@pytest.mark.parametrize("o", [5, 6, 7, 8])
def test_rotated_orientations_swap_to_upright(tmp_path, o):
    r = read_exif(_make(tmp_path, o))
    assert (r["width"], r["height"]) == (30, 40)
    assert (r["raw_width"], r["raw_height"]) == (40, 30)
    assert r["orientation"] == o


@pytest.mark.parametrize("o", [1, 2, 3, 4, None])
def test_other_orientations_unchanged(tmp_path, o):
    r = read_exif(_make(tmp_path, o))
    assert (r["width"], r["height"]) == (40, 30)
    assert (r["raw_width"], r["raw_height"]) == (40, 30)
