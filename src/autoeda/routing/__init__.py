"""Apply high-specificity rules first, then classify ambiguous columns."""

import re
from pathlib import Path

from sklearn.pipeline import Pipeline

from .classifier import SEMANTICS, probabilities, train_model
from .features import FALSE, TRUE
from .literals import structured

__all__ = ["SEMANTICS", "route", "train_model"]

ORDERS = (
    {"낮음", "보통", "높음", "매우 낮음", "매우 높음"},
    {"상", "중", "하", "최상", "최하"},
    {"매우 불만족", "불만족", "보통", "만족", "매우 만족"},
    {"low", "medium", "high", "very high", "very low"},
    {"xs", "s", "m", "l", "xl", "xxl"},
)


def file_exists(root: Path, value: str) -> bool:
    from ..vision import safe_path

    try:
        return safe_path(root, value).is_file()
    except (OSError, ValueError, RuntimeError):
        return False


def _rule(
    name: str, physical: str, values: list[str], f: dict[str, float], image_root: Path | None
) -> tuple[str, float, str] | None:
    if not values:
        return "empty", 1.0, "결측값을 제외하면 값이 없습니다."
    if physical == "Binary":
        return "unknown", 0.0, "바이너리 데이터는 기본 프로필만 제공합니다."
    name = re.sub(r"(?<=[a-z])(?=[A-Z])", "_", name).lower()

    def hint(pattern: str) -> bool:
        return bool(re.search(rf"(?:^|[\W_])(?:{pattern})(?:$|[\W_])", name))

    labels = {v.lower() for v in values}
    if hint("id|uuid|guid|sku|key|code|phone|tel|mobile|zip|zipcode|postal|postcode|ssn") or re.search(
        "식별자|전화|휴대폰|연락처|번호|주민등록|우편|코드|아이디|id$",
        name if not name.isascii() else "",
    ):
        return "identifier", 0.99, "식별자 또는 연락처를 나타내는 열 이름입니다."
    if physical == "Boolean" or (
        labels <= set(TRUE + FALSE)
        and (not labels <= {"0", "1"} or hint("is|has|flag|active|boolean|여부|활성"))
    ):
        return "boolean", 1.0, "참·거짓으로 변환할 수 있는 값입니다."
    if f["url_ratio"] >= 0.8:
        return "url", f["url_ratio"], "HTTP 또는 HTTPS 주소 형식입니다."
    if f["image_path_ratio"] >= 0.7:
        if image_root and any(file_exists(image_root, v) for v in values[:10]):
            return "image", 0.99, "이미지 확장자와 지정 폴더 내 파일을 확인했습니다."
        return "image", 0.85, "이미지 확장자를 확인했지만 파일은 확인되지 않았습니다."
    if f["email_ratio"] >= 0.8:
        return "email", f["email_ratio"], "이메일 주소 형식입니다."
    if (
        physical == "Time"
        or f["time_ratio"] >= 0.8
        or (hint("time|시각|시간") and any(":" in v and len(v) <= 15 for v in values))
    ):
        return "time", 0.98, "시·분 또는 시·분·초 형식입니다."
    if (
        physical == "DateTime"
        or f["datetime_ratio"] >= 0.8
        or (
            f["date_pattern_ratio"] >= 0.5
            and (
                f["datetime_ratio"] >= 0.5
                or hint("date|datetime|timestamp|일자|날짜")
                or any(re.match(r"^\d{4}[-./년]", v) for v in values)
            )
        )
    ):
        return "datetime", max(0.75, f["datetime_ratio"]), "연월일 또는 날짜·시간 패턴이 우세합니다."
    if f["leading_zero_ratio"] or f["phone_ratio"] >= 0.8:
        return "identifier", 0.98, "선행 0 또는 전화번호·개인번호 패턴을 보존합니다."
    is_text = hint("review|comment|description|feedback|후기|리뷰|댓글|설명|내용")
    if any(v.startswith(("{", "[")) for v in values):
        types = [structured(v) for v in values]
        for kind in ("json", "list"):
            share = types.count(kind) / len(values)
            if share >= 0.8:
                return (
                    kind,
                    share,
                    f"{share:.0%}가 " + ("JSON 객체입니다." if kind == "json" else "목록입니다."),
                )
        if not is_text and types.count(None) / len(values) <= 0.85:
            return "mixed", 0.8, "구조화된 값과 다른 유형이 섞여 있습니다."
    if f["percent_ratio"] >= 0.5:
        return "percent", 0.98, "백분율 기호가 있습니다. 45%는 45로 분석합니다."
    if f["currency_ratio"] >= 0.5:
        return "currency", 0.98, "통화 기호 또는 단위가 있습니다."
    if f["numeric_ratio"] >= 0.5:
        if hint("lat|latitude|위도"):
            return "latitude", 0.98, "위도를 나타내는 열 이름과 숫자 형식입니다."
        if hint("lon|lng|longitude|경도"):
            return "longitude", 0.98, "경도를 나타내는 열 이름과 숫자 형식입니다."
        if hint("percent|pct|percentage|백분율"):
            return "percent", 0.95, "열 이름이 백분율을 나타냅니다."
        if hint("currency|krw|usd|금액|통화"):
            return "currency", 0.95, "열 이름이 금액을 나타냅니다."
    numeric = f["numeric_ratio"] + f["nonfinite_ratio"]
    if numeric >= 0.8 or physical in {"Integer", "Float"}:
        integer = f["integer_ratio"] == numeric and physical != "Float"
        return (
            ("discrete" if integer else "continuous"),
            numeric,
            ("숫자로 변환된 값이 모두 정수입니다." if integer else "실수 또는 지수 표기가 있습니다."),
        )
    if f["numeric_ratio"] >= 0.15:
        return "mixed", 0.95, "숫자와 숫자가 아닌 값이 섞여 있습니다."
    if len(labels) > 1 and any(labels <= order for order in ORDERS):
        return "ordinal", 0.98, "순서가 정의된 등급 집합과 일치합니다."
    if hint("region|city|province|country|location|지역|도시|시도|국가"):
        return "normalized", 0.94, "지명 열을 표기 정규화 대상으로 분류했습니다."
    if is_text:
        return "text", 0.94, "설명·후기를 나타내는 열 이름입니다."
    if hint("category|group|class|product|카테고리|분류|그룹|범주|상품"):
        return "categorical", 0.95, "분류·그룹을 나타내는 열 이름입니다."
    return None


def route(
    name: str,
    physical: str,
    values: list[str],
    f: dict[str, float],
    *,
    override: str | None,
    model: Pipeline | None,
    image_root: Path | None,
    thresholds: tuple[float, float, float],
) -> tuple[str, float, str, dict[str, float]]:
    if override is not None:
        if override not in SEMANTICS:
            raise ValueError(f"알 수 없는 의미 유형입니다. {override}")
        return override, 1.0, "사용자가 지정한 유형입니다.", {override: 1.0}
    rule = _rule(name, physical, values, f, image_root)
    if rule:
        label, confidence, reason = rule
        candidates = {label: confidence}
        if confidence < 1 and label != "unknown":
            alternative = {
                "image": "categorical",
                "identifier": "categorical",
                "text": "categorical",
                "normalized": "categorical",
                "categorical": "normalized",
                "mixed": "text",
                "ordinal": "categorical",
            }
            candidates[alternative.get(label, "mixed")] = 1 - confidence
    else:
        candidates = probabilities(model, f)
        label, confidence = next(iter(candidates.items()))
        reason = f"로지스틱 회귀 예측입니다. 평균 길이 {f['mean_length']:.1f}자, 고유값 비율 {f['unique_ratio']:.1%}."
    high, medium, low = thresholds
    if confidence < low:
        label = "unknown"
        reason += " 신뢰도가 낮아 유형을 확정하지 않았습니다."
    elif confidence < medium:
        reason += " 복수 유형을 검토하세요."
    elif confidence < high:
        reason += " 대안 유형도 확인하세요."
    return label, confidence, reason, candidates
