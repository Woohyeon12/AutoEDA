from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import polars as pl
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from autoeda.ui.image_page import _models, _tables
from autoeda.vision import local_root, safe_path
from autoeda.vision.analysis import preview, scan
from autoeda.vision.detection import Yolo, decode


@pytest.fixture
def images(tmp_path: Path) -> Path:
    Image.new("RGBA", (32, 16), (255, 0, 0, 0)).save(tmp_path / "투명.png")
    Image.new("L", (16, 16), 50).save(tmp_path / "gray.png")
    (tmp_path / "broken.jpg").write_bytes(b"invalid")
    return tmp_path


def test_scan(images: Path) -> None:
    names = pl.Series(["투명.png", "gray.png", "투명.png", "broken.jpg", "missing.png", "../out.png"])
    events: list[float] = []
    frame, boxes, hist = scan(images, names, limit=6, blur_threshold=100, progress=events.append)
    assert len(events) == 6 and events[-1] == 1
    assert frame["status"].to_list() == [
        "정상",
        "정상",
        "정상",
        "손상 또는 읽기 실패",
        "파일 없음",
        "경로·크기 제한",
    ]
    assert frame.row(0, named=True)["alpha"]
    assert frame["aspect"][0] == 2
    assert frame["brightness"].head(2).to_list() == [255, 50]
    assert frame["colors"][0] == "#ffffff"
    assert frame["blur"][1] and frame["sharpness"][1] == 0
    assert frame["duplicate_of"][2] == 1
    assert frame["similar_to"][1] == 1
    assert boxes.is_empty()
    assert set(hist[1]) == set("RGBHSV")
    assert all(sum(channel) == 512 for channel in hist[1].values())
    with pytest.raises(ValueError):
        scan(images, names, limit=5, blur_threshold=100)
    failed, _, _ = scan(
        images, names.head(1), limit=5, blur_threshold=100, detector=Mock(side_effect=ValueError)
    )
    assert failed["status"][0] == "정상" and failed["detection_error"][0] == "ValueError"


def test_local_paths(images: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("../../x.jpg", r"\\server\image.png", "https://host/x.png", "file.csv", "NUL.jpg"):
        with pytest.raises(ValueError):
            safe_path(images, name)
    with pytest.raises(ValueError):
        local_root(Path("relative"))
    monkeypatch.setattr("autoeda.ui.image_page.ROOT", images)
    assert _models() == {}
    directory = images / "models" / "yolo"
    directory.mkdir(parents=True)
    (directory / "ignore.pt").touch()
    (directory / "local.onnx").touch()
    assert list(_models()) == ["local.onnx"]


def test_yolo_and_original_columns(images: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = np.array(
        [
            [
                [16, 16, 8, 8, 0.96, 0],
                [16, 16, 8, 8, 0.8, 0],
                [16, 16, 8, 8, 0.1, 0.9],
                [1, 1, 1, 1, 0.1, 0],
            ]
        ],
        dtype=np.float32,
    ).transpose(0, 2, 1)
    session = Mock()
    session.get_inputs.return_value = [
        SimpleNamespace(name="image", shape=[1, 3, 32, 32], type="tensor(float)")
    ]
    session.get_modelmeta.return_value.custom_metadata_map = {"names": "{0: 'car', 1: 'person'}"}
    session.run.return_value = [raw]
    monkeypatch.setattr("onnxruntime.InferenceSession", Mock(return_value=session))
    detector = Yolo(images / "mock.onnx")
    source = pl.DataFrame({"path": ["투명.png"], "image_id": ["source01"], "object": ["original"]})
    features, boxes, _ = scan(images, source["path"], limit=1, blur_threshold=100, detector=detector)
    assert boxes["object"].to_list() == ["car", "person"]
    assert boxes.select("x0", "y0", "x1", "y1").row(0) == (12, 4, 20, 12)
    assert boxes.select("center_x", "center_y").row(0) == (0.5, 0.5)
    assert preview(safe_path(images, "투명.png"), boxes.to_dicts()).size == (32, 16)
    tables = _tables(source, features, boxes, images)
    assert tables["image_features"].frame["objects"][0] == 2
    linked = tables["image_objects"].frame
    assert linked["image_id"].to_list() == ["source01"] * 2
    assert linked["object_2"].to_list() == ["car", "person"]
    assert decode(raw, ["car", "person"], 1, 0, 0, 32, 16, 0.99) == []
    with pytest.raises(ValueError):
        decode(raw[0], [], 1, 0, 0, 32, 16, 0)
    session.get_modelmeta.return_value.custom_metadata_map = {}
    with pytest.raises(ValueError):
        Yolo(images / "mock.onnx")


def test_image_page(images: Path) -> None:
    app = AppTest.from_string(
        f"""
from pathlib import Path
import streamlit as st
from autoeda.loaders import image_folder
from autoeda.settings import configure
from autoeda.ui.image_page import render
src = image_folder(Path({str(images)!r}), 4)
st.session_state.added = render(src, "image_path", configure())
""",
        default_timeout=30,
    ).run()
    assert not app.exception
    app.button(key="image_run").click().run()
    assert not app.exception and not app.error
    assert app.session_state["image_result"]["valid"] == 2
    assert app.session_state["image_result"]["model"] is None
    assert not app.session_state["added"]
    app.radio(key="image_channels").set_value("HSV").run()
    app.button(key="image_add").click().run()
    assert not app.exception
    assert app.session_state["added"]["image_features"].frame.height == 3
