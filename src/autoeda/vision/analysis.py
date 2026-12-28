import hashlib
from pathlib import Path

import cv2
import imagehash
import numpy as np
import polars as pl
from PIL import Image, ImageDraw, ImageOps

from autoeda.vision import safe_path


def open_image(path: Path):
    if path.stat().st_size > 64 * 1024**2:
        raise ValueError("파일당 최대 64 MiB입니다.")
    with Image.open(path, formats=["JPEG", "PNG", "BMP", "TIFF", "WEBP", "GIF"]) as source:
        if source.width * source.height > 32_000_000:
            raise ValueError("픽셀 한도 초과")
        photo = ImageOps.exif_transpose(source)
        info = dict(
            width=photo.width,
            height=photo.height,
            aspect=photo.width / photo.height,
            format=source.format,
            file_bytes=path.stat().st_size,
            mode=source.mode,
            alpha="A" in photo.getbands() or "transparency" in photo.info,
        )
        if info["alpha"]:
            rgba = photo.convert("RGBA")
            photo = Image.new("RGB", rgba.size, "white")
            photo.paste(rgba, mask=rgba.getchannel("A"))
        return photo.convert("RGB"), info


def measure(photo, blur_threshold: float):
    sample = photo.copy()
    sample.thumbnail((1024, 1024))
    rgb = np.asarray(sample)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    channels = {
        c: np.histogram(arr[:, :, i], bins=32, range=(0, 180 if c == "H" else 256))[0].tolist()
        for names, arr in [("RGB", rgb), ("HSV", hsv)]
        for i, c in enumerate(names)
    }
    colors = sample.quantize(colors=5)
    palette = colors.getpalette()
    ranked = sorted(colors.getcolors() or [], reverse=True)
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return dict(
        brightness=float(gray.mean()),
        contrast=float(gray.std()),
        sharpness=sharp,
        blur=sharp < blur_threshold,
        entropy=sample.convert("L").entropy(),
        colors=", ".join("#%02x%02x%02x" % tuple(palette[i * 3 : i * 3 + 3]) for _, i in ranked),
    ), channels


def scan(
    root: Path, paths: pl.Series, *, limit: int, blur_threshold: float, detector=None, progress=None
):
    if len(paths) > limit:
        raise ValueError(f"이미지 {limit}개까지 한 번에 분석합니다. 테이블을 분할하세요.")
    rows: list[dict] = []
    hits: list[dict] = []
    hist: dict[int, dict] = {}
    exact: dict[bytes, int] = {}
    hashes: dict[int, int] = {}
    for i, name in enumerate(paths, 1):
        row: dict = {"image_id": i, "status": "정상", "duplicate_of": None, "similar_to": None}
        try:
            path = safe_path(root, str(name))
            photo, meta = open_image(path)
            with path.open("rb") as f:
                key = hashlib.file_digest(f, "sha256").digest()
            ph = int(str(imagehash.phash(photo)), 16)
            original = exact.setdefault(key, i)
            if original != i:
                row["duplicate_of"] = original
            else:
                row["similar_to"] = next(
                    (v for k, v in hashes.items() if (k ^ ph).bit_count() <= 4), None
                )
            hashes.setdefault(ph, i)
            stats, hist[i] = measure(photo, blur_threshold)
            row.update(meta, **stats)
            if detector is not None:
                try:
                    objects = detector(photo)
                    hits.extend({"image_id": i, **box} for box in objects)
                    row["objects"] = len(objects)
                except Exception as exc:
                    row["detection_error"] = type(exc).__name__
        except FileNotFoundError:
            row["status"] = "파일 없음"
        except ValueError:
            row["status"] = "경로·크기 제한"
        except (OSError, SyntaxError, Image.DecompressionBombError, cv2.error, EOFError):
            row["status"] = "손상 또는 읽기 실패"
        rows.append(row)
        if progress:
            progress(i / len(paths))
    return (
        pl.DataFrame(rows, infer_schema_length=None),
        pl.DataFrame(hits, infer_schema_length=None),
        hist,
    )


def preview(path: Path, boxes: list[dict]):
    photo, _ = open_image(path)
    size = photo.size
    photo.thumbnail((800, 600))
    draw = ImageDraw.Draw(photo)
    for index, b in enumerate(boxes, 1):
        x0, x1 = [b[k] * photo.width / size[0] for k in ("x0", "x1")]
        y0, y1 = [b[k] * photo.height / size[1] for k in ("y0", "y1")]
        draw.rectangle((x0, y0, x1, y1), outline="#ff8345", width=3)
        draw.text(
            (x0 + 3, y0 + 3),
            f"{index} {b['object']} {b['confidence']:.0%}",
            stroke_width=2,
            stroke_fill="black",
        )
    return photo
