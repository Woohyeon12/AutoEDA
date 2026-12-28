"""Bounded, order-preserving samples for both fitting and inference."""

import math
import re
from collections import Counter
from datetime import datetime, time

import numpy as np

IMAGE = r"(?i)^.+\.(?:jpe?g|png|gif|bmp|tiff?|webp)$"
EMAIL = r"^[^@\s]+@[^@\s.]+(?:\.[^@\s.]+)+$"
URL = r"(?i)^https?://[^\s/]+(?:/\S*)?$"
MONEY = r"(?i)^(?:[$₩€£¥]|USD|KRW|EUR|GBP|JPY)\s*|\s*(?:원|USD|KRW|EUR|GBP|JPY)$"
GROUPED = r"^[+-]?[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?$"
PHONE = r"^(?:(?:\+82[- ]?|0)\d{1,2}[- ]?\d{3,4}[- ]?\d{4}|\d{6}-?[1-8]\d{6}|\d{3}-\d{3}|\d{5}-\d{4})$"
DATE = r"^(?:\d{4}-\d{2}|\d{4}[-./년]\s*\d{1,2}[-./월]\s*\d{1,2}일?(?:[T ].*)?|\d{8}|\d{14})$"
TIME = r"^\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?$"
TRUE = ("true", "yes", "y", "참", "예", "네", "1")
FALSE = ("false", "no", "n", "거짓", "아니오", "아니요", "0")


def is_date(value: str) -> bool:
    if not re.fullmatch(DATE, value):
        return False
    if len(value) == 7:
        value += "-01"
    if len(value) == 14 and value.isdigit():
        value = value[:8] + "T" + value[8:]
    parts = re.match(r"^(\d{4})[-./년]\s*(\d{1,2})[-./월]\s*(\d{1,2})일?(.*)", value)
    if parts:
        year, month, day, rest = parts.groups()
        value = f"{year}-{month:0>2}-{day:0>2}{rest}"
    try:
        datetime.fromisoformat(value)
        return True
    except ValueError:
        return False


def is_time(value: str) -> bool:
    if not re.fullmatch(TIME, value):
        return False
    try:
        time.fromisoformat(value.zfill(len(value) + (value[1] == ":")))
        return True
    except ValueError:
        return False


def features(values: list[str]) -> dict[str, float]:
    """Use nonmissing strings. Caller replaces null/unique ratios with full counts."""
    frequencies = Counter(values)
    n = len(values) or 1
    lengths = [len(v) for v in values]
    char_count = sum(lengths) or 1
    numbers: list[float] = []
    for value in values:
        if "," in value and re.fullmatch(GROUPED, value):
            value = value.replace(",", "")
        if "_" not in value:
            try:
                x = float(value)
                if math.isfinite(x):
                    numbers.append(x)
            except ValueError:
                pass
    monotone = outliers = 0.0
    if len(numbers) > 1:
        steps = np.diff(numbers)
        monotone = float(max(np.mean(steps >= 0), np.mean(steps <= 0)))
        if len(numbers) >= 4:
            q1, q3 = np.percentile(numbers, [25, 75])
            fence = 1.5 * (q3 - q1)
            outliers = float(np.mean((numbers < q1 - fence) | (numbers > q3 + fence)))

    def ratio(pattern: str) -> float:
        match = re.compile(pattern).search
        return sum(count for v, count in frequencies.items() if match(v)) / n

    return {
        "null_ratio": 0.0,
        "unique_ratio": len(frequencies) / n,
        "numeric_ratio": len(numbers) / n,
        "nonfinite_ratio": ratio(r"(?i)^[+-]?inf(?:inity)?$"),
        "datetime_ratio": sum(c for v, c in frequencies.items() if is_date(v)) / n,
        "time_ratio": sum(c for v, c in frequencies.items() if is_time(v)) / n,
        "mean_length": sum(lengths) / n,
        "length_std": float(np.std(lengths)) if values else 0.0,
        "whitespace_ratio": ratio(r"\s"),
        "special_char_ratio": sum(len(re.findall(r"[^\w\s]", v)) * c for v, c in frequencies.items())
        / char_count,
        "digit_ratio": sum(len(re.findall(r"\d", v)) * c for v, c in frequencies.items()) / char_count,
        "entropy": -sum(c / n * math.log2(c / n) for c in frequencies.values()),
        "monotonic_ratio": monotone,
        "image_path_ratio": ratio(IMAGE),
        "repetition_ratio": 1 - len(frequencies) / n if values else 0.0,
        "leading_zero_ratio": ratio(r"^0\d+$"),
        "token_count_mean": sum(len(v.split()) * c for v, c in frequencies.items()) / n,
        "outlier_ratio": outliers,
        "integer_ratio": ratio(r"^[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)$"),
        "code_ratio": ratio(r"^(?:[A-Za-z]+[-_]?\d+|\d+[-_]?[A-Za-z]+)$"),
        "phone_ratio": ratio(PHONE),
        "date_pattern_ratio": ratio(DATE),
        "currency_ratio": ratio(
            r"(?i)^(?:[$₩€£¥]|USD|KRW|EUR|GBP|JPY)\s*[+-]?\d|\d\s*(?:원|USD|KRW|EUR|GBP|JPY)$"
        ),
        "percent_ratio": ratio(r"%$"),
        "url_ratio": ratio(URL),
        "email_ratio": ratio(EMAIL),
    }
