"""Only ordinary files inside an explicitly selected local directory are readable."""

import os
from pathlib import Path, PureWindowsPath

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp", ".gif"}


def local_root(root: Path) -> Path:
    if not root.is_absolute() or str(root).startswith(("\\\\", "//")):
        raise ValueError("로컬 절대 경로를 지정하세요.")
    if os.name == "nt":
        import ctypes

        if ctypes.windll.kernel32.GetDriveTypeW(root.anchor) == 4:
            raise ValueError("네트워크 드라이브는 지원하지 않습니다.")
    folder = root.resolve(strict=True)
    if not folder.is_dir() or folder == folder.parent or str(folder).startswith(("\\\\", "//")):
        raise ValueError("드라이브 전체를 제외한 로컬 폴더를 지정하세요.")
    return folder


def safe_path(root: Path, value: str) -> Path:
    base = local_root(root)
    win = PureWindowsPath(value)
    if (
        "\0" in value
        or value.startswith(("\\", "//"))
        or ".." in win.parts
        or (win.drive and os.name != "nt")
        or any(
            ":" in segment or PureWindowsPath(segment).is_reserved()
            for segment in win.parts
            if segment != win.anchor
        )
    ):
        raise ValueError("허용되지 않는 이미지 경로입니다.")
    path = base / value.replace("\\", "/")
    if path.suffix.lower() not in EXTS or not path.is_relative_to(base):
        raise ValueError("폴더 안의 이미지 파일만 허용합니다.")
    cursor = base
    for part in path.relative_to(base).parts:
        cursor /= part
        if cursor.is_symlink() or cursor.is_junction():
            raise ValueError("바로가기와 링크는 허용하지 않습니다.")
    path = path.resolve(strict=True)
    if not path.is_relative_to(base) or not path.is_file():
        raise ValueError("이미지 파일을 확인하세요.")
    return path
