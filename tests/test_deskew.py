# Copyright (c) 2019-2026, Stéphane Brunner

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
import pytest
from skimage import io
from skimage.metrics import structural_similarity

from deskew import determine_skew, determine_skew_debug_images

NpNdarrayInt = npt.NDArray[np.uint8]


def check_image(root_folder: Path, image: NpNdarrayInt, name: str, level: float = 0.9999) -> None:
    """Check the image."""
    assert image is not None, "Image required"
    expected_name = Path(__file__).parent / f"{name}.expected.png"
    result_name = Path(root_folder) / f"{name}.result.png"
    diff_name = Path(root_folder) / f"{name}.diff.png"
    # Set to True to regenerate images
    if False:
        cv2.imwrite(str(expected_name), image)
        return
    if not expected_name.is_file():
        cv2.imwrite(str(result_name), image)
        cv2.imwrite(str(expected_name), image)
        pytest.fail("Expected image not found: " + str(expected_name))
    expected = cv2.imdecode(np.fromfile(expected_name, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert expected is not None, "Wrong image: " + str(expected_name)
    score, diff = image_diff(expected, image)
    if diff is None:
        cv2.imwrite(str(result_name), image)
        assert diff is not None, "No diff generated"
    if score < level:
        cv2.imwrite(str(result_name), image)
        cv2.imwrite(str(diff_name), diff)
        assert score >= level, f"{result_name} != {expected_name} => {diff_name} ({score} < {level})"


def image_diff(image1: NpNdarrayInt, image2: NpNdarrayInt) -> tuple[float, NpNdarrayInt]:
    """Do a diff between images."""
    score, diff = structural_similarity(image1, image2, multichannel=True, full=True, channel_axis=2)
    diff = (255 - diff * 255).astype("uint8")
    return score, diff


@pytest.mark.parametrize(
    ("image", "expected_angle"),
    [
        ("1", pytest.approx(-1.0, abs=0.01)),
        ("2", pytest.approx(-2.0, abs=0.01)),
        ("3", pytest.approx(-6.0, abs=0.01)),
        ("4", pytest.approx(7.0, abs=0.01)),
        ("5", pytest.approx(3.0, abs=0.01)),
        ("6", pytest.approx(-3.0, abs=0.01)),
        ("7", pytest.approx(3.0, abs=0.01)),
        ("8", pytest.approx(15.0, abs=0.01)),
    ],
)
def test_deskew(image: str, expected_angle: object) -> None:
    """Test the deskew function."""
    scan = io.imread(str(Path(__file__).parent / f"deskew-{image}.png"))
    angle = determine_skew(scan)
    assert angle == expected_angle


@pytest.mark.parametrize(
    ("min_angle", "max_angle", "angle_pm_90", "num_peaks", "expected", "postfix", "level"),
    [
        (None, None, False, 20, -3, "", 0.9999),
        (None, None, True, 20, -3, "-90", 0.9999),
        (-10, 10, False, 20, -3, "-min-max", 0.9999),
        (5, 10, False, 20, None, "-min-max-positive", 0.9999),
        (-10, -5, False, 20, None, "-min-max-negative", 0.9999),
        (35, -35, False, 20, None, "-min-max-inverted", 0.9999),
        (-10, 10, True, 20, -3, "-90-min-max", 0.9999),
        (5, 10, True, 20, None, "-90-min-max-positive", 0.9999),
        (-10, -5, True, 20, None, "-90-min-max-negative", 0.9999),
        (80, -80, True, 20, None, "-90-min-max-inverted", 0.9999),
        (None, None, False, 200, -3, "-many-peaks", 0.93),
        (None, None, True, 200, -3, "-90-many-peaks", 0.93),
    ],
)
def test_determine_skew_debug_images(
    min_angle: float | None,
    max_angle: float | None,
    angle_pm_90: bool,
    num_peaks: int,
    expected: float | None,
    postfix: str,
    level: float,
    tmp_path: Path,
) -> None:
    """Test the determine_skew_debug_images function."""
    image = io.imread(str(Path(__file__).parent / "deskew-6.png"))
    angle, debug_images = determine_skew_debug_images(
        image,
        min_angle=min_angle,
        max_angle=max_angle,
        angle_pm_90=angle_pm_90,
        num_peaks=num_peaks,
    )
    assert [name for name, _ in debug_images] == ["hough_transform", "detected_lines", "polar_angles"]
    for name, debug_image in debug_images:
        assert debug_image.dtype == np.uint8
        check_image(tmp_path, np.asarray(debug_image, dtype=np.uint8), f"debug-images-{name}{postfix}", level)
    if expected is None:
        assert angle is None
    else:
        assert angle == pytest.approx(expected, abs=0.01)


def test_debug_images_in_worker_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    # Reject GUI dependencies even when the default backend happens to be Agg.
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    monkeypatch.setitem(sys.modules, "tkinter", None)
    images = [io.imread(str(Path(__file__).parent / f"deskew-{name}.png")) for name in ("6", "7")]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(determine_skew_debug_images, images))

    for image, (angle, plots) in zip(images, results, strict=True):
        expected_angle, expected_plots = determine_skew_debug_images(image)
        assert angle == expected_angle
        assert len(plots) == 3
        for (name, plot), (expected_name, expected_plot) in zip(plots, expected_plots, strict=True):
            assert name == expected_name
            np.testing.assert_array_equal(plot, expected_plot, strict=True)
