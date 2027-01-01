# Copyright (c) 2019-2027, Stéphane Brunner

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
import pytest
from PIL import Image
from skimage import io
from skimage.metrics import structural_similarity

from deskew import ImageType, determine_skew, determine_skew_debug_images, determine_skew_dev
from deskew.cli import main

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


def _tilt(page: NpNdarrayInt, correction: float) -> NpNdarrayInt:
    height, width = page.shape
    transform = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), -correction, 1)
    return np.asarray(cv2.warpAffine(page, transform, (width, height), borderValue=255), dtype=np.uint8)


def _ruled_page() -> NpNdarrayInt:
    page = np.full((320, 640), 255, dtype=np.uint8)
    for y in range(40, 300, 24):
        page[y : y + 4, 36:604] = 0
    return page


@pytest.mark.parametrize("mode", ["1", "P", "I;16", "LA", "RGBA"])
def test_png_modes(mode: str, tmp_path: Path) -> None:
    page = _tilt(_ruled_page(), -2.35)
    if mode in {"LA", "RGBA"}:
        # Only alpha defines the lines. Transparent pixels contain unrelated data.
        hidden = np.random.default_rng(746).integers(0, 256, page.shape, dtype=np.uint8)
        ink = np.where(page == 255, hidden, 0)
        png = Image.fromarray(np.dstack([ink] * (len(mode) - 1) + [255 - page]))
    elif mode == "I;16":
        png = Image.fromarray(page.astype(np.uint16) * 257)
    elif mode == "P":
        png = Image.fromarray(page).quantize(colors=4)
    else:
        png = Image.fromarray(page > 127)
    assert png.mode == mode
    path = tmp_path / "scan.png"
    png.save(path)
    decoded = io.imread(str(path))
    assert determine_skew(decoded, min_deviation=0.1) == pytest.approx(-2.35, abs=0.1)


def test_cli_grayscale_alpha(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "la.png"
    page = _tilt(_ruled_page(), -2.35)
    Image.fromarray(np.dstack((np.zeros_like(page), 255 - page))).save(path)
    monkeypatch.setattr("sys.argv", ["deskew", "--num-angles", "1800", str(path)])
    main()
    assert float(capsys.readouterr().out.split()[-1]) == pytest.approx(-2.35, abs=0.1)


@pytest.mark.parametrize("shape", [(), (64,), (40, 64, 0), (40, 64, 5), (1, 40, 64, 3)])
def test_invalid_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="shape"):
        determine_skew(np.zeros(shape, dtype=np.uint8))


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf, -np.inf])
def test_invalid_deviation(value: float) -> None:
    with pytest.raises(ValueError, match="min_deviation"):
        determine_skew(_ruled_page(), min_deviation=value)
    with pytest.raises(ValueError, match="min_deviation"):
        determine_skew_dev(_ruled_page(), min_deviation=value)


@pytest.mark.parametrize("value", [0, -5])
def test_invalid_num_angles(
    value: int, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(ValueError, match="num_angles"):
        determine_skew(_ruled_page(), num_angles=value)
    monkeypatch.setattr("sys.argv", ["deskew", "--num-angles", str(value), "scan.png"])
    with pytest.raises(SystemExit, match="2"):
        main()
    assert "--num-angles must be" in capsys.readouterr().err


@pytest.mark.parametrize("mode", ["L1", "LA", "RGBA", "bool", "bool RGB", "uint16", "uint16 RGB"])
def test_debug_modes(mode: str, caplog: pytest.LogCaptureFixture) -> None:
    page = _tilt(_ruled_page(), -3)
    image: ImageType
    if mode == "L1":
        image = page[..., None]
    elif mode in {"LA", "RGBA"}:
        image = np.dstack([np.zeros_like(page)] * (len(mode) - 1) + [255 - page])
    else:
        image = page > 127 if mode.startswith("bool") else page.astype(np.uint16) * 257
        if mode.endswith("RGB"):
            image = np.dstack([image] * 3)
    assert determine_skew(image) == pytest.approx(-3)
    angle, plots = determine_skew_debug_images(image)
    assert angle == pytest.approx(-3)
    assert len(plots) == 3
    assert all(plot.ndim == 3 and np.ptp(plot) > 0 for _, plot in plots)
    assert "Clipping input data" not in caplog.text


def test_cli_blank_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    source, output = tmp_path / "blank.png", tmp_path / "out.png"
    page = np.full((80, 120), 60000, dtype=np.uint16)
    Image.fromarray(page).save(source)
    monkeypatch.setattr("sys.argv", ["deskew", "-o", str(output), str(source)])
    main()
    assert "unrotated" in capsys.readouterr().err
    np.testing.assert_array_equal(io.imread(output), page, strict=True)


@pytest.mark.parametrize(
    ("mode", "background", "expected"),
    [
        ("L", "123", (123,)),
        ("L", "30,45,90", (55,)),
        ("RGB", "17,127,255", (17, 127, 255)),
        ("LA", "180", (180, 255)),
        ("LA", "0,73", (0, 73)),
        ("RGBA", "255,255,255", (255, 255, 255, 255)),
        ("RGBA", "15,80,255,33", (15, 80, 255, 33)),
    ],
)
def test_cli_background(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    background: str,
    expected: tuple[int, ...],
) -> None:
    source, output = tmp_path / "scan.png", tmp_path / "out.png"
    page = _tilt(_ruled_page(), 5)
    Image.fromarray(page).convert(mode).save(source)
    monkeypatch.setattr("sys.argv", ["deskew", "-o", str(output), "--background", background, str(source)])
    main()
    result = io.imread(output)
    assert result.dtype == np.uint8
    assert result.shape[0] > page.shape[0]
    np.testing.assert_array_equal(np.atleast_1d(result[0, 0]), expected)
    # Constant white pixels stay white even across the interpolated boundary.
    if mode == "RGBA" and expected[-1] == 255:
        assert np.all(result[..., 3] == 255)
        assert np.all(result[:10] == 255)
    center = result[100:220, 250:390]
    assert center.min() == 0
    assert center.max() == 255


@pytest.mark.parametrize("color", ["42", "10,20", "1,2,256", "red,green,blue"])
def test_cli_invalid_background(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, color: str) -> None:
    source, output = tmp_path / "scan.png", tmp_path / "out.png"
    Image.fromarray(_ruled_page()).convert("RGBA").save(source)
    monkeypatch.setattr("sys.argv", ["deskew", "-o", str(output), "--background", color, str(source)])
    with pytest.raises(SystemExit, match="2"):
        main()
    assert not output.exists()


def _tilt(page: NpNdarrayInt, correction: float) -> NpNdarrayInt:
    height, width = page.shape
    transform = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), -correction, 1)
    return np.asarray(cv2.warpAffine(page, transform, (width, height), borderValue=255), dtype=np.uint8)


def _ruled_page() -> NpNdarrayInt:
    page = np.full((320, 640), 255, dtype=np.uint8)
    for y in range(40, 300, 24):
        page[y : y + 4, 36:604] = 0
    return page


def test_perpendicular_votes() -> None:
    page = _ruled_page()
    page[:, 100:104] = 0
    page[:, 500:504] = 0
    page = _tilt(page, -3)
    angle, (_, (_, peaks, _), (original, folded)) = determine_skew_dev(page)
    assert angle is not None
    assert angle == pytest.approx(np.deg2rad(-3))
    assert len(original) >= 2
    assert folded[angle] == sum(n for a, n in original.items() if round(np.rad2deg(a)) in {-3, 87})
    assert sum(folded.values()) == len(peaks)
    assert determine_skew(page, min_angle=-3, max_angle=-3) == pytest.approx(-3)
    assert determine_skew(page, angle_pm_90=True, min_angle=87, max_angle=87) == pytest.approx(87)


def test_true_diagonal_and_empty_page() -> None:
    assert determine_skew(_tilt(_ruled_page(), 45)) == pytest.approx(-45)
    angle, (_, _, histograms) = determine_skew_dev(np.ones((80, 80), dtype=bool))
    assert angle is None
    assert histograms == ({}, {})


def test_debug_perpendicular_diagonals() -> None:
    # On this grid the +45 degree normal is just below pi/4 in floating point.
    page = np.full((319, 319), 255, dtype=np.uint8)
    for y in (0, 318):
        cv2.line(page, (0, y), (318, 318 - y), 0, 6)
    angle, plots = determine_skew_debug_images(page, min_deviation=180 / 1516)
    assert angle == pytest.approx(-45)
    lines = dict(plots)["detected_lines"]
    blue, green, red = np.moveaxis(lines, -1, 0)
    highlighted = (green > blue) & (green > red)
    # Both arms of the X should be highlighted away from the intersection.
    height, width = highlighted.shape
    assert highlighted[: height // 3, : width // 2].any()
    assert highlighted[: height // 3, width // 2 :].any()


@pytest.mark.parametrize("correction", [-2.35, 0.73, 4.18, -0.36])
def test_fine_resolution(correction: float) -> None:
    page = _tilt(_ruled_page(), correction)
    coarse = determine_skew(page)
    fine = determine_skew(page, min_deviation=0.1)
    assert fine is not None
    assert coarse is not None
    assert fine == pytest.approx(correction, abs=0.1)
    assert abs(fine - correction) < abs(coarse - correction)


@pytest.mark.parametrize("step", [200, 360, 400])
def test_single_angle_grid(step: float) -> None:
    assert determine_skew(_ruled_page(), min_deviation=step) == 0


def test_scattered_baselines() -> None:
    """#625: several straight borders outnumber any single fine bin of the text."""
    page = np.full((480, 760), 255, dtype=np.uint8)
    for i, dy in enumerate([-4, 3, -1, 1, 0, 2, -3, 0, -2, 1, 2, -2, 4, -3, 3, -1]):
        y = 55 + i * 23
        cv2.line(page, (40, y), (710, y + dy), 0, 2, cv2.LINE_AA)
    page = _tilt(page, 2.35)
    for x in range(30, 600, 125):
        cv2.line(page, (x, 0), (x, 479), 0, 3)
    assert determine_skew(page, min_deviation=0.1) == pytest.approx(2.35, abs=0.1)


@pytest.mark.parametrize("rise", [0, -44, 38])
def test_faint_text_with_scanner_border(rise: int) -> None:
    """#746: one straight border line has a bigger raw count than all the text lines."""
    page = np.full((512, 800), 255, dtype=np.uint8)
    for y in range(69, 470, 23):
        cv2.putText(
            page,
            f"Item {y}  amount due in March",
            (70, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.57,
            145,
            2,
            cv2.LINE_AA,
        )
    page = _tilt(page, -2.35)
    cv2.line(page, (0, 30 - rise // 2), (799, 30 + rise // 2), 0, 8, cv2.LINE_AA)
    assert determine_skew(page) == pytest.approx(-2, abs=0.5)
    assert determine_skew(page, min_deviation=0.1) == pytest.approx(-2.35, abs=0.15)


def test_diagonal_grid_noise() -> None:
    """#746: dense raster detail produces many weak peaks on both diagonals."""
    rng = np.random.default_rng(746)
    page = np.full((480, 640), 255, dtype=np.uint8)
    for x, y in rng.integers((10, 10), (630, 470), size=(2000, 2)):
        cv2.circle(page, (x, y), int(rng.integers(2, 6)), 0, -1)
    for y in (38, 438):
        cv2.line(page, (35, y), (605, y), 0, 2)
    page = _tilt(page, -0.62)
    assert determine_skew(page) == pytest.approx(-1, abs=0.5)
    assert determine_skew(page, min_deviation=0.1) == pytest.approx(-0.62, abs=0.15)


def test_border_at_the_page_edge() -> None:
    """#746: a border glued to the accumulator edge must not win over the text."""
    page = np.full((512, 800), 255, dtype=np.uint8)
    for y in range(80, 470, 24):
        cv2.putText(
            page,
            f"Item {y}  amount due in March",
            (70, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.57,
            150,
            2,
            cv2.LINE_AA,
        )
    page = _tilt(page, -2.35)
    page[:4] = 0
    page[-4:] = 0
    assert determine_skew(page) == pytest.approx(-2, abs=0.5)
    assert determine_skew(page, min_deviation=0.1) == pytest.approx(-2.35, abs=0.15)


def test_multipage_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pdf = pytest.importorskip("pypdfium2")
    source, output = tmp_path / "scan.PDF", tmp_path / "corrected.pdf"
    ruled = Image.fromarray(_ruled_page()).convert("RGB")
    tilted = ruled.rotate(3, fillcolor="white")
    blank = Image.new("RGB", (320, 640), "white")
    tilted.save(source, save_all=True, append_images=[blank], resolution=144)

    monkeypatch.setattr(sys, "argv", ["deskew", str(source)])
    main()
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    assert float(lines[0].split()[-1]) == pytest.approx(-3, abs=0.5)
    assert lines[1].endswith("None")

    monkeypatch.setattr(sys, "argv", ["deskew", "-o", str(output), str(source)])
    main()
    with pdf.PdfDocument(output) as result:
        assert len(result) == 2
        assert result[0].get_size() == (320, 160)
        assert result[1].get_size() == (160, 320)
        image = result[0].render(scale=2)
        assert determine_skew(image.to_numpy()) == pytest.approx(0, abs=0.5)
        empty = result[1].render()
        assert np.all(empty.to_numpy() == 255)


def test_pdf_requires_separate_pdf_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "scan.pdf"
    for output in (source, tmp_path / "scan.png"):
        monkeypatch.setattr(sys, "argv", ["deskew", "-o", str(output), str(source)])
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 2
