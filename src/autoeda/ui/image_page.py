"""Local image analysis, per-row inspection and optional object tables."""

from pathlib import Path

import plotly.graph_objects as go
import polars as pl
import streamlit as st
from PIL import Image

from autoeda.loaders import Source, derived, fresh
from autoeda.settings import ROOT, Settings
from autoeda.vision import local_root, safe_path
from autoeda.vision.analysis import preview, scan
from autoeda.vision.detection import Yolo


def _models() -> dict[str, Path]:
    base = ROOT / "models" / "yolo"
    if any(p.is_symlink() or p.is_junction() for p in (base.parent, base)):
        return {}
    return {
        p.name: p
        for p in sorted(base.glob("*.onnx"))
        if not p.is_symlink() and not p.is_junction() and p.is_file()
    }


def _tables(
    frame: pl.DataFrame, features: pl.DataFrame, boxes: pl.DataFrame, folder: Path
) -> dict[str, Source]:
    result = {}
    taken = set(frame.columns)
    names = {}
    for name in dict.fromkeys(features.columns + boxes.columns):
        names[name] = fresh(name, taken)
        taken.add(names[name])
    enriched = frame.hstack(features.rename(names, strict=False))
    result["image_features"] = derived(enriched, "이미지 특성 및 원본 행", folder)
    if not boxes.is_empty():
        key = names["image_id"]
        rows = frame.with_columns(features["image_id"].alias(key))
        detections = boxes.rename(names, strict=False).join(rows, on=key, how="left")
        result["image_objects"] = derived(detections, "탐지 객체 및 원본 행", folder)
    return result


def _detail(
    source: Source, folder: Path, column: str, boxes: pl.DataFrame, hist: dict[int, dict]
) -> None:
    if not hist:
        return
    idx = st.selectbox("이미지 확인 · 원본 데이터 행 번호", list(hist), key="image_detail")
    selection = boxes.filter(pl.col("image_id") == idx) if boxes.height else boxes
    pic, chart = st.columns(2)
    try:
        file = safe_path(folder, str(source.frame[column][idx - 1]))
        pic.image(preview(file, selection.to_dicts()), caption=file.name, width="stretch")
    except (ValueError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        pic.warning(f"미리보기를 열 수 없습니다. 다시 분석해 주세요. {exc}")
    group = chart.radio("색상 히스토그램", ["RGB", "HSV"], horizontal=True, key="image_channels")
    colors = dict(R="#C43552", G="#09855A", B="#2873CC", H="#6B46B1", S="#D9851B", V="#168796")
    fig = go.Figure()
    for ch in group:
        bins = hist[idx][ch]
        width = (180 if ch == "H" else 256) / len(bins)
        fig.add_bar(
            name=ch,
            x=[(i + 0.5) * width for i in range(len(bins))],
            y=bins,
            width=width,
            marker_color=colors[ch],
            opacity=0.68,
        )
    fig.update_layout(
        barmode="overlay",
        height=300,
        margin=dict(l=0, r=0, b=0, t=20),
        xaxis_title="채널 값",
        yaxis_title="표본 픽셀 수",
    )
    chart.plotly_chart(fig, key="image_histogram")
    st.caption(
        "원본 행 · 투명 픽셀은 흰색 배경에 합성합니다. 통계는 가로·세로 최대 1,024픽셀 표본 기준입니다."
    )
    st.dataframe(source.frame.slice(idx - 1, 1), hide_index=True)
    if selection.height:
        st.dataframe(selection, hide_index=True)


def render(source: Source, column: str, config: Settings) -> dict[str, Source]:
    state = st.session_state
    root = (
        str(source.folder)
        if source.folder
        else st.text_input(
            "이미지 기준 폴더", key="image_folder", placeholder="이미지가 있는 로컬 폴더의 절대 경로"
        ).strip()
    )
    if source.folder:
        st.text(f"이미지 기준 폴더 · {root}")
    models = _models()
    model = None
    threshold = 0.35
    if models:
        model = st.selectbox(
            "신뢰할 수 있는 로컬 YOLO 모델",
            list(models),
            index=None,
            placeholder="객체 탐지 생략",
            key="image_model",
        )
        if model:
            threshold = st.slider("탐지 신뢰도 하한", 0.05, 0.95, 0.35, key="image_threshold")
    else:
        st.caption(
            "기본 분석을 사용할 수 있습니다. 객체 탐지에는 models/yolo 폴더의 YOLO ONNX 모델이 필요합니다."
        )
    signature = (source.digest, column, root, model, threshold, config.blur_threshold, config.max_images)
    if state.get("image_signature") != signature:
        state.pop("image_scan", None)
        state.pop("image_result", None)
        state.image_signature = signature
    if source.frame.is_empty() or source.frame.height > config.max_images:
        st.info(f"이미지가 있는 1~{config.max_images:,}행의 테이블을 선택해 주세요.")
        return {}
    if st.button("이미지 분석 실행", key="image_run", type="primary", disabled=not root):
        state.pop("image_scan", None)
        state.pop("image_result", None)
        progress = st.progress(0)
        try:
            folder = local_root(Path(root))
            detector = None
            if model:
                try:
                    detector = Yolo(models[model], threshold)
                except Exception as exc:
                    st.warning(f"모델을 불러오지 못해 기본 분석만 실행합니다. {type(exc).__name__}")
            features, boxes, hist = scan(
                folder,
                source.frame[column],
                limit=config.max_images,
                blur_threshold=config.blur_threshold,
                detector=detector,
                progress=progress.progress,
            )
            state.image_scan = folder, features, boxes, hist
            state.image_result = {
                "source": source.digest,
                "column": column,
                "rows": features.height,
                "valid": len(hist),
                "status": dict(features.group_by("status").len().rows()),
                "duplicates": features["duplicate_of"].drop_nulls().len(),
                "similar": features["similar_to"].drop_nulls().len(),
                "blur": features["blur"].sum() if hist else 0,
                "model": model if detector else None,
                "threshold": threshold if detector else None,
                "objects": boxes.height,
                "classes": dict(boxes.group_by("object").len().rows()) if boxes.height else {},
            }
        except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
            st.error(f"이미지를 분석할 수 없습니다. {exc}")
        finally:
            progress.empty()
    if "image_scan" not in state or "image_result" not in state:
        return {}
    folder, features, boxes, hist = state.image_scan
    result = state.image_result
    labels = {"valid": "정상", "duplicates": "완전 중복", "similar": "유사 후보", "blur": "흐림 후보"}
    if result["model"]:
        labels["objects"] = "탐지 객체"
    for card, (metric, label) in zip(st.columns(len(labels)), labels.items(), strict=True):
        card.metric(label, f"{result[metric]:,}")
    if len(hist) < features.height:
        st.warning(
            f"분석할 수 없는 이미지가 {features.height - len(hist):,}개 있습니다. status 열을 확인하세요."
        )
    if "detection_error" in features.columns:
        st.warning("일부 이미지에서 객체 탐지에 실패했습니다. detection_error 열을 확인하세요.")
    st.caption(
        f"image_id는 1부터 시작하는 원본 행 번호입니다. 흐림 기준은 라플라시안 분산 {config.blur_threshold:g} 미만입니다. "
        "완전 중복은 파일 해시 일치, 유사 후보는 지각 해시 차이 4비트 이하입니다."
    )
    st.dataframe(features, hide_index=True)
    if boxes.height:
        with st.expander("탐지한 객체와 위치"):
            st.dataframe(boxes, hide_index=True)
    _detail(source, folder, column, boxes, hist)
    if st.button("이미지 결과를 분석 테이블로 추가", key="image_add", type="primary"):
        return _tables(source.frame, features, boxes, folder)
    return {}
