import os
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parents[2]


def home() -> Path:
    base = Path(os.getenv("LOCALAPPDATA", Path.home() / ".local" / "share"))
    folder = Path(os.environ.get("AUTOEDA_HOME", base / "AutoEDA"))
    folder.mkdir(parents=True, mode=0o700, exist_ok=True)
    return folder


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    sample_size: int = Field(ge=20, le=50000)
    max_upload_mb: int = Field(ge=1, le=2048)
    max_columns: int = Field(ge=1, le=2048)
    weights: dict[str, float]
    rare_pct: float = Field(ge=0, le=100)
    max_images: int = Field(ge=1, le=10000)
    blur_threshold: float = Field(ge=0)
    max_documents: int = Field(ge=2, le=10000)
    stopwords: list[str]
    sentiment: dict[str, float]
    thresholds: tuple[float, float, float]
    seed: int = Field(ge=0, le=2147483647)
    chart_weights: list[float] = Field(min_length=5, max_length=5)
    top_n: int = Field(ge=3, le=100)
    default_charts: int = Field(ge=3, le=5)
    max_points: int = Field(ge=50, le=50000)

    @model_validator(mode="after")
    def check_ranges(self):
        hi, mid, lo = self.thresholds
        if not 1 >= hi > mid > lo >= 0:
            raise ValueError("분류 신뢰도 구간을 내림차순으로 지정하세요.")
        if set(self.weights) != set("completeness validity uniqueness consistency integrity".split()):
            raise ValueError("품질 평가 기준을 확인하세요.")
        if (
            min(self.weights.values()) <= 0
            or min(self.chart_weights) < 0
            or abs(sum(self.chart_weights) - 1) > 1e-6
        ):
            raise ValueError("품질 가중치와 차트 가중치 합계를 확인하세요.")
        return self


def configure(path: Path = ROOT / "configs") -> Settings:
    values: dict = {}
    for name in ("analysis", "routing", "visualization"):
        values.update(yaml.safe_load((path / f"{name}.yaml").read_text(encoding="utf8")))
    return Settings(**values)
