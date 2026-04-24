import numpy as np

from src.preprocessing.classical_localization import extract_plate_roi


def test_extract_plate_roi_returns_valid_bbox():
    img = np.zeros((120, 240, 3), dtype=np.uint8)
    img[40:80, 70:180] = 255

    out = extract_plate_roi(img)
    x1, y1, x2, y2 = out.bbox

    assert x1 < x2
    assert y1 < y2
    assert out.crop.size > 0
