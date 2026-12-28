from autoeda.loaders import read_csv
from autoeda.settings import ROOT


def examples(config):
    return {
        name: read_csv((ROOT / "examples" / (name + ".csv")).read_bytes(), config)
        for name in ("orders", "customers", "products", "reviews")
    }
