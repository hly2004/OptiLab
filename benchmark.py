"""Three-run medians. Run from the repository root."""

import csv
from pathlib import Path

from optilab.lab import PROBLEMS, comparison


def main():
    rows = []
    for name in PROBLEMS:
        data = comparison(name, repeats=3)
        for result in data["results"]:
            row = {k: v for k, v in result.items() if k != "trace"}
            rows.append(
                dict(
                    problem=name,
                    alpha_gd=data["alpha"],
                    tol=data["tol"],
                    limit=data["limit"],
                    **row,
                )
            )
    target = Path(__file__).parent / "assets" / "benchmark.csv"
    with target.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(target)


if __name__ == "__main__":
    main()
