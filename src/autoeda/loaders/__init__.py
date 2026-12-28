import csv
import hashlib
import io
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import polars as pl
import psutil

from autoeda.quality.missing import missing_codes
from autoeda.settings import Settings
from autoeda.vision import EXTS, local_root


@dataclass(frozen=True)
class Source:
    frame: pl.DataFrame
    digest: str
    description: str
    folder: Path | None = None
    contract: dict[str, str] | None = None
    origin: str = "입력 자료"
    literal_columns: frozenset[str] = frozenset()


def check_size(size: int, config: Settings) -> None:
    if size > config.max_upload_mb * 1024**2 or size * 14 > psutil.virtual_memory().available:
        raise ValueError("파일 크기 또는 사용 가능한 메모리 한도를 넘습니다. 파일을 분할하세요.")


def _literal_code(s: pl.Series) -> bool:
    """An uppercase missing marker can also be a valid member of a code system."""
    name = re.sub(r"(?<=[a-z])(?=[A-Z])", "_", s.name).casefold()
    if not re.search(
        r"(?:^|[\W_])(?:code|id|iso|region|country|continent)(?:$|[\W_])|코드$|식별자$", name
    ):
        return False
    values = s.drop_nulls().str.strip_chars().unique()
    markers = set(values.filter(values.is_in(["NA", "NAN"])).to_list())
    if not markers:
        return False
    # A literal column would also preserve other placeholders, so avoid ambiguous mixtures.
    peers = values.filter((values != "") & ~values.is_in(list(markers)))
    if (missing_codes(peers) > 0).any():
        return False
    return all(peers.str.contains(r"^[A-Z]{" + str(len(v)) + r"}$").sum() >= 3 for v in markers)


def read_csv(
    data: bytes,
    config: Settings,
    *,
    folder: Path | None = None,
    cache: Path | None = None,
    separator: str | None = None,
    encoding: str = "auto",
) -> Source:
    check_size(len(data), config)
    if not data.strip() or b"\x00" in data:
        raise ValueError("빈 파일 또는 지원하지 않는 바이너리입니다. CSV 헤더를 확인하세요.")
    codecs = ("utf-8-sig", "cp949") if encoding == "auto" else (encoding,)
    # A single-byte degree symbol followed by C or F also decodes as a Korean syllable.
    if encoding == "auto" and b"\xb0" in data and re.sub(rb"\xb0(?=[CF]\b)", b"", data).isascii():
        codecs = ("cp1252",)
    for codec in codecs:
        try:
            text = data.decode(codec)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("글자를 읽지 못했습니다. 파일을 저장할 때 사용한 인코딩을 선택하세요.")
    if not separator:
        try:
            separator = csv.Sniffer().sniff(text[:8192], delimiters=",\t;|").delimiter
        except csv.Error:
            separator = ","
    try:
        header = next(csv.reader(io.StringIO(text.lstrip("\r\n")), delimiter=separator, strict=True), [])
    except csv.Error as exc:
        raise ValueError("헤더의 크기와 큰따옴표 구성을 확인하세요.") from exc
    if not header or len(header) > config.max_columns:
        raise ValueError(f"헤더가 없거나 {config.max_columns}열 한도를 초과했습니다.")
    digest = hashlib.sha256(data).hexdigest()
    cached = cache / f"{digest}-{codec}-{ord(separator)}.parquet" if cache else None
    description = f"{codec.upper()} · {separator!r} 구분"

    def source(frame: pl.DataFrame, suffix: str = "") -> Source:
        literals = frozenset(s.name for s in frame if s.dtype == pl.String and _literal_code(s))
        return Source(frame, digest, description + suffix, folder, literal_columns=literals)

    if len(set(header)) < len(header) or not all(header):
        description += " · 중복 또는 빈 헤더에 구분자 부여"
    if cached and cached.is_file():
        try:
            return source(pl.read_parquet(cached), " · 캐시")
        except (OSError, pl.exceptions.PolarsError):
            pass
    try:
        frame = pl.read_csv(text.encode(), infer_schema=False, separator=separator, raise_if_empty=False)
    except pl.exceptions.PolarsError as exc:
        raise ValueError("CSV 구조 오류입니다. 구분자, 큰따옴표 및 열 개수를 확인하세요.") from exc
    if not frame.width:
        raise ValueError("열이 없습니다.")
    if "" in frame.columns:
        frame = frame.rename({"": fresh("column", frame.columns)})
    if cached:
        try:
            cached.parent.mkdir(exist_ok=True, parents=True)
            with tempfile.NamedTemporaryFile(dir=cached.parent, delete=False) as tmp:
                path = Path(tmp.name)
            try:
                frame.write_parquet(path)
                os.replace(path, cached)
            finally:
                path.unlink(missing_ok=True)
        except (OSError, pl.exceptions.PolarsError):
            description += " · 캐시 저장 실패, 메모리 분석"
    return source(frame)


def fresh(name: str, taken) -> str:
    if name not in taken:
        return name
    i = 2
    while f"{name}_{i}" in taken:
        i += 1
    return f"{name}_{i}"


def derived(
    frame: pl.DataFrame,
    description: str,
    folder: Path | None = None,
    *,
    contract=None,
    origin="입력 자료",
    literal_columns=frozenset(),
) -> Source:
    key = hashlib.sha256(str(frame.schema).encode() + frame.hash_rows().to_numpy().tobytes()).hexdigest()
    return Source(frame, key, description, folder, contract, origin, literal_columns)


def image_folder(path: Path, limit: int) -> Source:
    base = local_root(path)
    images: list[str] = []
    for parent, dirs, files in base.walk():
        dirs[:] = sorted(
            d for d in dirs if not (parent / d).is_junction() and not (parent / d).is_symlink()
        )
        for name in sorted(files):
            if Path(name).suffix.lower() in EXTS:
                images.append((parent / name).relative_to(base).as_posix())
                if len(images) > limit:
                    raise ValueError(f"폴더의 이미지가 {limit}개를 넘습니다. 하위 폴더를 지정하세요.")
    if not images:
        raise ValueError("지원하는 이미지가 없습니다.")
    return derived(pl.DataFrame({"image_path": images}), "이미지 폴더", base)
