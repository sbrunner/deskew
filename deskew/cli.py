# Copyright (c) 2019-2027, Stéphane Brunner

import argparse
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import numpy.typing as npt
from skimage import io
from skimage.transform import rotate
from skimage.util import img_as_float, img_as_ubyte

from deskew import ImageType, determine_skew


def _background(value: str, channels: int) -> npt.NDArray[np.float64]:
    """Parse byte values, defaulting omitted alpha to opaque."""
    formats = {1: "gray", 2: "gray[,alpha]", 3: "r,g,b", 4: "r,g,b[,alpha]"}
    message = f"Expected {formats[channels]} with values from 0 to 255"
    try:
        color = [int(component) for component in value.split(",")]
    except ValueError as exc:
        raise ValueError(message) from exc
    if any(c < 0 or c > 255 for c in color):
        raise ValueError(message)
    if channels == 1 and len(color) == 3:
        # Preserve the CLI's RGB-to-gray conversion for grayscale scans.
        color = [round(sum(color) / 3)]
    elif channels in (2, 4) and len(color) == channels - 1:
        color.append(255)
    if len(color) != channels:
        raise ValueError(message)
    return np.asarray(color, dtype=np.float64) / 255


def main() -> None:
    """Read a tilted image file and calculate the skew angle.

    Optionally saves a corrected (rotated) version of the image.
    """
    parser = argparse.ArgumentParser()

    parser.add_argument("-o", "--output", default=None, help="Output file path.")
    parser.add_argument(
        "--sigma",
        default=3.0,
        type=float,
        help=("Blur strength (Gaussian sigma). Higher values reduce noise but may miss fine details."),
    )
    parser.add_argument(
        "--num-peaks",
        default=20,
        type=int,
        help=("Number of peaks to detect. More peaks can improve accuracy but increase processing time."),
    )
    parser.add_argument(
        "--num-angles",
        default=180,
        type=int,
        help=(
            "The number of angles to check (search precision). "
            "Higher values provide better precision but are slower."
        ),
    )
    parser.add_argument(
        "--background",
        help=(
            "Background color for rotated image corners. "
            "Use gray or r,g,b (0-255). Append an optional alpha for LA or RGBA images."
        ),
    )
    parser.add_argument("input", help="Input image or scanned PDF (requires deskew[pdf]).")
    options = parser.parse_args()
    if options.num_angles < 1:
        parser.error("--num-angles must be a positive integer")

    if Path(options.input).suffix.lower() == ".pdf":
        _deskew_pdf(parser, options)
        return

    image = io.imread(options.input)
    angle = _angle(image, options)
    if options.output is None:
        print(f"Estimated angle: {angle}")
        return

    background: float | npt.NDArray[np.float64] = 0.0
    if options.background is not None:
        try:
            background = _background(options.background, 1 if image.ndim == 2 else image.shape[2])
        except ValueError as exc:
            parser.error(str(exc))
    if angle is None:
        print("No skew detected. Saving the unrotated image.", file=sys.stderr)
        if image.dtype == np.bool_:
            image = img_as_ubyte(image)  # type: ignore[no-untyped-call]
    else:
        image = _rotate(image, angle, background)
    io.imsave(options.output, image, check_contrast=False)


def _angle(image: ImageType, options: argparse.Namespace) -> np.float64 | None:
    return determine_skew(
        image,
        sigma=options.sigma,
        num_peaks=options.num_peaks,
        min_deviation=180 / options.num_angles,
    )


def _rotate(
    image: ImageType, angle: np.float64, background: float | npt.NDArray[np.float64]
) -> npt.NDArray[np.uint8]:
    # Shift the requested color to zero so constant padding also blends
    # correctly at partially covered edge pixels, without a sentinel.
    pixels = img_as_float(image)  # type: ignore[no-untyped-call]
    rotated = rotate(pixels - background, angle, resize=True, clip=False)  # type: ignore[no-untyped-call]
    return np.rint(np.clip(rotated + background, 0, 1) * 255).astype(np.uint8)


def _deskew_pdf(parser: argparse.ArgumentParser, options: argparse.Namespace) -> None:
    source = Path(options.input)
    target = Path(options.output) if options.output else None
    if target and (
        target.suffix.lower() != ".pdf"
        or target.resolve() == source.resolve()
        or (target.exists() and target.samefile(source))
    ):
        parser.error("Use a separate .pdf output path for a PDF scan")
    try:
        import pypdfium2 as pdf  # noqa: PLC0415
    except ImportError:
        parser.error('PDF input requires pip install "deskew[pdf]"')

    try:
        background = _background(options.background or "255,255,255", 3)
        with pdf.PdfDocument(source) as document, pdf.PdfDocument.new() as output:
            for index, page in enumerate(document, 1):
                with closing(page), closing(page.render(scale=2, rev_byteorder=True)) as rendered:
                    width, height = page.get_size()
                    pixels = rendered.to_numpy()
                    angle = _angle(pixels, options)
                    if target is None:
                        print(f"Page {index}: Estimated angle: {angle}")
                        continue
                    if angle is not None:
                        pixels = _rotate(pixels, angle, background)
                    rows, cols = pixels.shape[:2]
                    # Fit the expanded rotation without clipping or stretching.
                    scale = min(width / cols, height / rows)
                    w, h = cols * scale, rows * scale
                    with closing(output.new_page(width, height)) as dest:
                        obj = pdf.PdfImage.new(output)
                        with closing(pdf.PdfBitmap.new_native(cols, rows, pdf.raw.FPDFBitmap_BGR)) as bitmap:
                            bitmap.to_numpy()[:] = pixels[:, :, ::-1]
                            obj.set_bitmap(bitmap)
                        obj.set_matrix(pdf.PdfMatrix(w, 0, 0, h, (width - w) / 2, (height - h) / 2))
                        dest.insert_obj(obj)
                        dest.gen_content()
            if target is not None:
                output.save(target)
    except (pdf.PdfiumError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
