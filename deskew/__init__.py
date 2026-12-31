# Copyright (c) 2019-2026, Stéphane Brunner

import warnings
from collections import Counter
from io import BytesIO
from threading import Lock
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from skimage.color import rgb2gray, rgba2rgb
from skimage.feature import canny
from skimage.transform import hough_line, hough_line_peaks
from skimage.util import img_as_float

if TYPE_CHECKING:
    from typing import TypeAlias

    import matplotlib.projections.polar

    ImageType: TypeAlias = npt.NDArray[np.bool_ | np.integer[Any] | np.floating[Any]]
    ImageTypeUint64: TypeAlias = npt.NDArray[np.uint8]
    ImageTypeFloat64: TypeAlias = npt.NDArray[np.float64]
else:
    ImageType = np.ndarray
    ImageTypeUint64 = np.ndarray
    ImageTypeFloat64 = np.ndarray

_plot_lock = Lock()


def _grayscale(image: ImageType) -> ImageType:
    """Composite straight alpha against white paper before detecting edges."""
    if image.ndim == 2:
        return image
    if image.ndim != 3 or image.shape[2] not in (1, 2, 3, 4):
        message = f"Expected an image of shape (H, W) or (H, W, 1-4), got {image.shape}"
        raise ValueError(message)
    if image.shape[2] == 1:
        return image[..., 0]
    if image.shape[2] == 2:
        channels: ImageTypeFloat64 = img_as_float(image)  # type: ignore[no-untyped-call]
        gray, alpha = channels[..., 0], channels[..., 1]
        return np.asarray(gray * alpha + (1 - alpha))
    if image.shape[2] == 4:
        image = rgba2rgb(image)  # type: ignore[no-untyped-call]
    return np.asarray(rgb2gray(image))


def _angle_bins(columns: npt.NDArray[np.intp], period: int) -> npt.NDArray[np.intp]:
    """Fold Hough columns in half-bin units, without floating point rounding.

    The period is a quarter or a half turn in half bins. On a grid with an odd
    number of angles a quarter turn falls between two bins, so the perpendicular
    normals of a line land in the two neighbouring bins.
    """
    return (2 * columns + period // 2) % period - period // 2


def determine_skew_dev(
    image: ImageType,
    sigma: float = 3.0,
    num_peaks: int = 20,
    min_angle: float | None = None,  # -np.pi / 2,
    max_angle: float | None = None,  # np.pi / 2,
    min_deviation: float = np.pi / 180,
    angle_pm_90: bool = False,
) -> tuple[
    np.float64 | None,
    tuple[
        tuple[ImageTypeUint64, list[list[np.float64]], ImageTypeFloat64],
        tuple[list[Any], list[np.float64], list[np.float64]],
        tuple[dict[np.float64, int], dict[np.float64, int]],
    ],
]:
    """Calculate skew angle."""
    if not np.isfinite(min_deviation) or min_deviation <= 0:
        message = "min_deviation must be finite and positive"
        raise ValueError(message)
    num_angles = max(1, round(np.pi / min_deviation))
    edges = canny(_grayscale(image), sigma=sigma)  # type: ignore[no-untyped-call]
    out, angles, distances = hough_line(edges, np.linspace(-np.pi / 2, np.pi / 2, num_angles, endpoint=False))  # type: ignore[no-untyped-call]
    hough_line_out = (out, angles, distances)

    hspace, angles_peaks, dists = hough_line_peaks(  # type: ignore[no-untyped-call]
        out,
        angles,
        distances,
        min_angle=max(1, round(num_angles * 10 / 180)),  # Suppress within 10 degrees, not 10 bins.
        num_peaks=num_peaks,
        threshold=0.05 * np.max(out),
    )
    hough_line_peaks_out = (hspace, angles_peaks, dists)

    if len(angles_peaks) == 0:
        return None, (hough_line_out, hough_line_peaks_out, ({}, {}))

    # Debug histograms describe the detected peaks, independently of the voting.
    freqs_original = dict(Counter(angles_peaks))

    # Fold on the integer grid so the perpendicular normals of a line coincide.
    # hough_line_peaks() returns angles taken from the grid, which is strictly
    # increasing, so searchsorted finds the column of every peak back. Checked, because a
    # re-computed peak position would fold to the neighbouring bin without any error.
    columns = np.searchsorted(angles, angles_peaks)
    assert columns.max() < len(angles)
    assert np.array_equal(angles[columns], angles_peaks)
    period = 2 * num_angles if angle_pm_90 else num_angles
    bins = _angle_bins(columns, period)
    corrected = np.deg2rad(90 * bins / num_angles)
    keep = np.ones_like(bins, dtype=bool)
    if min_angle is not None:
        keep &= corrected >= min_angle
    if max_angle is not None:
        keep &= corrected <= max_angle
    if not keep.any():
        return None, (hough_line_out, hough_line_peaks_out, ({}, {}))

    freqs = dict(Counter(corrected[keep]))

    indices = bins[keep] % period

    # At 45 degrees a distance bin can contain two pixel diagonals. Count the edge
    # pixels a peak explains above its local background, so that the alternating
    # high and low counts of the pixel grid do not look like a line. The window
    # stays inside the 10 degrees peak suppression, a neighbouring peak would
    # otherwise enter the background estimate.
    # The window is clamped at the accumulator edges, which repeats the edge row in the
    # background estimate: a border drawn on the first row of the page votes no better than
    # the same border in the middle. test_border_at_the_page_edge keeps that visible.
    rows = np.searchsorted(distances, dists[keep])
    row_offsets = np.arange(-5, 6)
    neighborhood = out[np.clip(rows[:, None] + row_offsets, 0, len(distances) - 1), columns[keep, None]]
    center = np.abs(row_offsets) <= 1
    support = neighborhood[:, center].sum(axis=1) - center.sum() * neighborhood.mean(axis=1)

    # One straight border line has a huge raw count but little excess support, which is
    # what makes it lose against the text lines. A peak without any excess votes zero,
    # so an image without lines falls back on the tallest raw peak: hough_line_peaks
    # returns the peaks by decreasing height and argmax takes the first one.
    votes = np.bincount(indices, weights=np.maximum(support, 0), minlength=period)
    angle = corrected[keep][np.argmax(votes[indices])]

    return (
        angle,
        (hough_line_out, hough_line_peaks_out, (freqs_original, freqs)),
    )


def determine_skew_debug_images(
    image: ImageType,
    sigma: float = 3.0,
    num_peaks: int = 20,
    angle_pm_90: bool = False,
    min_angle: float | None = None,
    max_angle: float | None = None,
    min_deviation: float = 1.0,
) -> tuple[np.float64 | None, list[tuple[str, ImageType]]]:
    """Calculate skew angle, and return images useful for debugging."""
    import cv2  # pylint: disable=import-outside-toplevel # noqa: PLC0415
    from matplotlib.backends.backend_agg import FigureCanvasAgg  # pylint: disable=import-outside-toplevel # noqa: PLC0415
    from matplotlib.figure import Figure  # pylint: disable=import-outside-toplevel # noqa: PLC0415

    min_angle = np.deg2rad(min_angle) if min_angle is not None else None
    max_angle = np.deg2rad(max_angle) if max_angle is not None else None

    skew_angle, data = determine_skew_dev(
        image,
        sigma=sigma,
        num_peaks=num_peaks,
        min_angle=min_angle,
        max_angle=max_angle,
        min_deviation=np.deg2rad(min_deviation),
        angle_pm_90=angle_pm_90,
    )
    hough_line_data, hough_line_peaks_data, all_freqs = data
    freqs0, freqs = all_freqs

    booth_angle: list[float] = []
    skew_angles0: list[float] = []
    if skew_angle is not None:
        skew_angle0: float = float(skew_angle % np.pi - np.pi / 2)
        booth_angle = [float(skew_angle), skew_angle0]
        skew_angles0 = [skew_angle0] if angle_pm_90 else booth_angle

    limits: list[tuple[float, float]] = []
    limits2: list[tuple[float, float]] = []
    if min_angle is not None and max_angle is not None:
        min_angle_norm = min_angle % (np.pi / (1 if angle_pm_90 else 2))
        max_angle_norm = max_angle % (np.pi / (1 if angle_pm_90 else 2))
        if min_angle_norm < max_angle_norm:
            min_angle_norm += np.pi / (1 if angle_pm_90 else 2)
        for add in [0.0] if angle_pm_90 else [0.0, np.pi / 2]:
            min_angle_limit: float = (min_angle_norm + add + np.pi / 2) % np.pi - np.pi / 2
            max_angle_limit: float = (max_angle_norm + add + np.pi / 2) % np.pi - np.pi / 2
            min_angle_limit2: float = min_angle_limit % np.pi - np.pi / 2
            max_angle_limit2: float = max_angle_limit % np.pi - np.pi / 2
            if min_angle_limit < max_angle_limit:
                limits.append((-np.pi / 2, min_angle_limit))
                limits.append((max_angle_limit, np.pi / 2))
            else:
                limits.append((max_angle_limit, min_angle_limit))
            if min_angle_limit2 < max_angle_limit2:
                limits2.append((-np.pi / 2, min_angle_limit2))
                limits2.append((max_angle_limit2, np.pi / 2))
            else:
                limits2.append((max_angle_limit2, min_angle_limit2))

    debug_images: list[tuple[str, ImageType]] = []

    def save_plot(fig: Figure, name: str) -> None:
        with BytesIO() as buffer:
            FigureCanvasAgg(fig)
            # Layout and drawing both access Matplotlib's shared font caches.
            with _plot_lock:
                fig.tight_layout()
                fig.savefig(buffer, format="png", facecolor="white")
            data = np.frombuffer(buffer.getvalue(), dtype=np.uint8)
            plot = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if plot is None:
                message = "Unable to decode debug plot"
                raise ValueError(message)
            debug_images.append((name, plot))

    # Hough transform
    hspace, theta, distances = hough_line_data
    del distances
    fig = Figure(figsize=(15, 5))
    axe = fig.subplots()

    axe.imshow(
        np.log(1 + hspace),
        cmap="gray",
        aspect="auto",
        extent=(-90, 90, 0, hspace.shape[0]),
    )
    axe.set_title("Hough transform")
    axe.set_xlabel("Angles (degrees)")
    axe.set_ylabel("Distance (pixels)")
    for angle in skew_angles0:
        axe.axline((np.rad2deg(angle), 0), (np.rad2deg(angle), 10), color="lightgreen")

    for limit_min, limit_max in limits2:
        if limit_min != -np.pi / 2:
            axe.axline((np.rad2deg(limit_min), 0), (np.rad2deg(limit_min), 10))
        if limit_max != np.pi / 2:
            axe.axline((np.rad2deg(limit_max), 0), (np.rad2deg(limit_max), 10))

        axe.annotate(
            "ignored",
            xy=(np.rad2deg(limit_min), hspace.shape[0] * 3 / 4),
            xycoords="data",
            xytext=(np.rad2deg(limit_min + limit_max) / 2, hspace.shape[0] * 4 / 5),
            textcoords="data",
            ha="center",
            arrowprops={"arrowstyle": "-", "color": "lightblue"},
        )
        axe.annotate(
            "ignored",
            xy=(np.rad2deg(limit_max), hspace.shape[0] * 3 / 4),
            xycoords="data",
            xytext=(np.rad2deg(limit_min + limit_max) / 2, hspace.shape[0] * 4 / 5),
            textcoords="data",
            ha="center",
            arrowprops={"arrowstyle": "-", "color": "lightblue"},
            color="lightblue",
        )

    save_plot(fig, "hough_transform")

    # Detected lines
    # Leave room for the title even on small input crops.
    fig = Figure(figsize=(max(2, image.shape[0] / 100), max(2, image.shape[1] / 100)))
    axe = fig.subplots()

    display = image
    if image.ndim == 3:
        if image.shape[2] <= 2:
            display = _grayscale(image)
        elif image.dtype != np.uint8:
            # Matplotlib expects RGB(A) as bytes or floats in [0, 1].
            display = img_as_float(image)  # type: ignore[no-untyped-call]
    axe.imshow(display, cmap="gray")
    axe.set_ylim((image.shape[0], 0))
    axe.set_axis_off()
    axe.set_title("Detected lines")

    _, peaks, dists = hough_line_peaks_data
    columns = np.searchsorted(theta, peaks)
    assert columns.max() < len(theta)
    assert np.array_equal(theta[columns], peaks)
    bins = _angle_bins(columns, 2 * len(theta) if angle_pm_90 else len(theta))
    folded = dict(zip(peaks, np.deg2rad(90 * bins / len(theta)), strict=True))
    for line_angle, dist in zip(peaks, dists, strict=True):
        (coord0x, coord0y) = dist * np.array([np.cos(line_angle), np.sin(line_angle)])
        if folded[line_angle] == skew_angle:
            axe.axline(
                (coord0x, coord0y),
                slope=np.tan(line_angle + np.pi / 2),
                linewidth=1,
                color="lightgreen",
            )
        else:
            axe.axline((coord0x, coord0y), slope=np.tan(line_angle + np.pi / 2), linewidth=1)
            axe.text(
                coord0x,
                coord0y,
                f"{round(np.rad2deg(line_angle) * 1000) / 1000}",
                rotation=np.rad2deg(line_angle - np.pi / 2),
                rotation_mode="anchor",
                transform_rotates_text=True,
            )

    save_plot(fig, "detected_lines")

    fig = Figure(figsize=(15, 6))
    axe0, axe1 = fig.subplots(1, 2, subplot_kw={"polar": True})

    axe0.set_title("Original detected angles")
    axe1.set_title("Corrected angles")

    def fill_polar(
        axe: "matplotlib.projections.polar.PolarAxes",
        points: list[tuple[np.float64, int]],
        angles: list[float],
        limits: list[tuple[float, float]],
        half: bool = False,
    ) -> None:
        axe.scatter([a for a, _ in points], [count for _, count in points])
        axe.set_theta_zero_location("N")
        axe.grid(visible=True)
        if half:
            axe.set_thetamin(-45)
            axe.set_thetamax(45)
        else:
            axe.set_thetamin(-90)
            axe.set_thetamax(90)

        for angle in angles:
            axe.axvline(angle, color="lightgreen")

        for limit_min, limit_max in limits:
            if limit_min != -np.pi / 2 and (not half or -np.pi / 4 < limit_min < np.pi / 4):
                axe.axvline(limit_min)
            if limit_max != np.pi / 2 and (not half or -np.pi / 4 < limit_max < np.pi / 4):
                axe.axvline(limit_max)

    # Keep the horizontal and the vertical contributions separate in the plot even
    # when both normals vote for the same corrected angle.
    points = [(folded[a], n) for a, n in freqs0.items() if folded[a] in freqs]
    fill_polar(axe0, list(freqs0.items()), skew_angles0, limits2)
    fill_polar(axe1, points, [] if skew_angle is None else [float(skew_angle)], limits, not angle_pm_90)

    save_plot(fig, "polar_angles")

    return None if skew_angle is None else np.rad2deg(skew_angle), debug_images


def determine_skew(
    image: ImageType,
    sigma: float = 3.0,
    num_peaks: int = 20,
    num_angles: int | None = None,
    angle_pm_90: bool = False,
    min_angle: float | None = None,
    max_angle: float | None = None,
    min_deviation: float = 1.0,
) -> np.float64 | None:
    """
    Calculate skew angle.

    Parameters
    ----------
    image: np.ndarray
        Grayscale (H, W) or (H, W, 1), grayscale with alpha, RGB or RGBA image.
        Alpha is composited onto white. Floating-point images should use the range [0, 1].
    sigma: float
        Standard deviation of Gaussian filter
    num_peaks: int
        Number of peaks to detect
    num_angles: int
        Number of angles to consider
    angle_pm_90: bool
        Consider angles in the range [-90, 90) instead of [-45, 45).
    min_angle: float
        Minimum angle to consider
    max_angle: float
        Maximum angle to consider
    min_deviation: float
        Hough grid spacing in degrees. Finer grids increase runtime and memory use.

    Returns
    -------
    float
        Skew angle in degrees, None if no skew will be found
    """
    if num_angles is not None:
        if not isinstance(num_angles, (int, np.integer)) or num_angles < 1:
            message = "num_angles must be a positive integer"
            raise ValueError(message)
        min_deviation = 180 / num_angles
        warnings.warn("num_angles is deprecated, please use min_deviation", DeprecationWarning, stacklevel=2)

    angle, _ = determine_skew_dev(
        image,
        sigma=sigma,
        num_peaks=num_peaks,
        min_angle=np.deg2rad(min_angle) if min_angle is not None else None,
        max_angle=np.deg2rad(max_angle) if max_angle is not None else None,
        min_deviation=np.deg2rad(min_deviation),
        angle_pm_90=angle_pm_90,
    )
    return None if angle is None else np.rad2deg(angle)
