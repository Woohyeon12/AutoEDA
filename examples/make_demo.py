"""Recreate the bundled offline order, customer and product examples."""

import csv
import random
from datetime import date, timedelta
from pathlib import Path


def write(name, header, rows):
    with Path(__file__).with_name(name + ".csv").open("w", encoding="utf-8-sig", newline="") as f:
        table = csv.writer(f)
        table.writerow(header.split())
        table.writerows(rows)


if __name__ == "__main__":
    rnd = random.Random(421)
    product_names = ["드립 커피", "머그컵", "원두", "필터 세트", "콜드브루", "드리퍼"]
    price = [13200, 18500, 16000, 4500, 8900, 24100]
    write(
        "products",
        "product_id product_name price",
        [(f"P{i:02}", v, price[i]) for i, v in enumerate(product_names)],
    )
    areas = "서울 부산 대전 광주 인천 대구".split()
    customers = [(f"C{i:04}", rnd.choice(areas), rnd.randint(18, 74)) for i in range(1, 241)]
    write("customers", "customer_id region age", customers)
    rows = []
    for i in range(180):
        day = date(2025, 1, 1) + timedelta(i)
        for _ in range(rnd.randint(5, 13) + i // 18 + (4 if day.weekday() == 5 else 0)):
            j = len(rows) + 1
            c, region, _ = rnd.choice(customers)
            p = rnd.choices(range(6), [25, 13, 33, 8, 16, 5])[0]
            n = rnd.choice([1, 1, 1, 1, 2, 2, 3, 4, 5] if j % 191 else [24])
            rows.append(
                [
                    f"O{j:05}",
                    day,
                    c if j % 419 else "C9999",
                    f"P{p:02}",
                    product_names[p],
                    region if j % 43 else "",
                    n,
                    price[p] * n,
                    "" if j % 11 == 0 else rnd.choice([3, 4, 4, 5, 5]),
                ]
            )
    write(
        "orders",
        "order_id 주문일 customer_id product_id 상품 지역 quantity 주문금액 평점",
        rows + rows[-3:],
    )
