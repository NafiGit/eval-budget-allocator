#!/usr/bin/env python3
"""Split a fixed budget of repeat runs across benchmark items (Neyman allocation).

The benchmark mean is the unweighted average of per-item pass rates. With n_i
independent runs of item i, its estimated run-to-run variance is
(1 / N^2) * sum(var_i / n_i), where var_i = p_i * (1 - p_i).
"""

import argparse
import csv
import heapq
import json
import math
import sys

MAX_BUDGET = 1_000_000_000
MAX_VARIANCE = 0.25  # largest possible variance of a score in [0, 1]


class AllocationError(ValueError):
    """Bad input; the message is meant to be shown to the user."""


def _parse_number(text, column, line, upper):
    text = (text or "").strip()
    try:
        value = float(text)
    except ValueError:
        raise AllocationError(f"line {line}: {column} {text!r} is not a number") from None
    if not 0.0 <= value <= upper:  # also rejects nan
        raise AllocationError(f"line {line}: {column} {text} is outside 0..{upper:g}")
    return value


def read_items(lines):
    """Parse CSV text lines into dicts with keys item, pass_rate, variance."""
    reader = csv.DictReader(lines, skipinitialspace=True)
    if reader.fieldnames is None:
        raise AllocationError("input is empty")
    reader.fieldnames = [name.strip().lstrip("\ufeff") for name in reader.fieldnames]
    fields = reader.fieldnames
    if "item" not in fields:
        raise AllocationError("missing column: item")
    present = [c for c in ("pass_rate", "variance") if c in fields]
    if not present:
        raise AllocationError("missing column: need pass_rate or variance")
    if len(present) == 2:
        raise AllocationError("give either a pass_rate or a variance column, not both")
    column = present[0]
    if len(set(fields)) != len(fields):
        raise AllocationError("duplicate column names in header")

    items, seen = [], set()
    for row in reader:
        line = reader.line_num
        name = (row["item"] or "").strip()
        if not name:
            raise AllocationError(f"line {line}: empty item name")
        if name in seen:
            raise AllocationError(f"line {line}: duplicate item {name!r}")
        if None in row:
            raise AllocationError(f"line {line}: more values than header columns")
        seen.add(name)
        if column == "pass_rate":
            p = _parse_number(row[column], column, line, 1.0)
            variance = p * (1.0 - p)
        else:
            p = None
            variance = _parse_number(row[column], column, line, MAX_VARIANCE)
        items.append({"item": name, "pass_rate": p, "variance": variance})
    if not items:
        raise AllocationError("no items found below the header")
    return items


def check_budget(n_items, budget, min_per_item):
    if n_items < 1:
        raise AllocationError("need at least one item")
    if min_per_item < 1:
        raise AllocationError("min-per-item must be at least 1 (an item with 0 runs has no estimate)")
    if budget > MAX_BUDGET:
        raise AllocationError(f"budget must be at most {MAX_BUDGET}")
    needed = min_per_item * n_items
    if budget < needed:
        raise AllocationError(
            f"budget {budget} is below min-per-item x items = {min_per_item} x {n_items} = {needed}"
        )


def uniform_allocation(n_items, budget):
    """Equal split; leftover runs go to the first items in input order."""
    base, extra = divmod(budget, n_items)
    return [base + (1 if i < extra else 0) for i in range(n_items)]


def neyman_allocation(variances, budget, min_per_item=1):
    """Integer runs minimising sum(var_i / n_i), with sum == budget and n_i >= min.

    Away from the minimum this is n_i proportional to sqrt(var_i). Rounding is
    done by marginal gain: run n+1 of an item lowers the sum by var / (n(n+1)),
    so the best integer plan takes the largest such gains first. A bisection
    finds most of them at once, so the cost does not grow with the budget.
    """
    check_budget(len(variances), budget, min_per_item)
    stds = [math.sqrt(v) for v in variances]
    positive = [s for s in stds if s > 0]
    if not positive:  # every item is deterministic: any split gives variance 0
        return uniform_allocation(len(variances), budget)

    def runs_at(scale):
        """Runs per item after taking every gain larger than 1 / scale^2."""
        runs = []
        for s in stds:
            x = (scale * s) * (scale * s)
            n = budget + 1 if x >= (budget + 1) ** 2 else math.ceil(math.sqrt(x + 0.25) - 0.5)
            runs.append(max(min_per_item, n))
        return runs

    low, high = 0.0, (budget + 1) / min(positive)
    for _ in range(2000):
        mid = (low + high) / 2
        if mid <= low or mid >= high:
            break
        if sum(runs_at(mid)) <= budget:
            low = mid
        else:
            high = mid

    runs = runs_at(low)
    heap = [(-v / (n * (n + 1)), i) for i, (v, n) in enumerate(zip(variances, runs))]
    heapq.heapify(heap)
    for _ in range(budget - sum(runs)):  # only tied gains remain
        _, i = heapq.heappop(heap)
        runs[i] += 1
        heapq.heappush(heap, (-variances[i] / (runs[i] * (runs[i] + 1)), i))
    return runs


def mean_variance(variances, runs):
    """Estimated variance of the unweighted mean of per-item pass rates."""
    return sum(v / n for v, n in zip(variances, runs)) / len(variances) ** 2


def plan(items, budget, min_per_item=1):
    """Return {"items": [...], "summary": {...}} for both allocations."""
    check_budget(len(items), budget, min_per_item)
    variances = [it["variance"] for it in items]
    uniform = uniform_allocation(len(items), budget)
    neyman = neyman_allocation(variances, budget, min_per_item)
    var_u = mean_variance(variances, uniform)
    var_n = mean_variance(variances, neyman)
    rows = [
        {
            "item": it["item"],
            "pass_rate": it["pass_rate"],
            "std": math.sqrt(it["variance"]),
            "uniform_runs": u,
            "neyman_runs": n,
        }
        for it, u, n in zip(items, uniform, neyman)
    ]
    summary = {
        "items": len(items),
        "budget": budget,
        "min_per_item": min_per_item,
        "variance_uniform": var_u,
        "variance_neyman": var_n,
        "percent_reduction": 100.0 * (var_u - var_n) / var_u if var_u > 0 else 0.0,
    }
    return {"items": rows, "summary": summary}


COLUMNS = ["item", "pass_rate", "std", "uniform_runs", "neyman_runs"]


def _summary_lines(s):
    lines = [
        f"items: {s['items']}  budget: {s['budget']}  min per item: {s['min_per_item']}",
        f"estimated variance of mean, uniform: {s['variance_uniform']:.6g}",
        f"estimated variance of mean, neyman:  {s['variance_neyman']:.6g}",
        f"variance reduction: {s['percent_reduction']:.2f}%",
    ]
    if s["variance_uniform"] == 0:
        lines.append("note: every item has zero estimated variance, so there is nothing to optimise")
    return lines


def format_table(result):
    def cell(row, col):
        value = row[col]
        if value is None:
            return "-"
        return f"{value:.4f}" if col in ("pass_rate", "std") else str(value)

    table = [COLUMNS] + [[cell(r, c) for c in COLUMNS] for r in result["items"]]
    widths = [max(len(row[i]) for row in table) for i in range(len(COLUMNS))]
    lines = [
        "  ".join(v.ljust(w) if i == 0 else v.rjust(w) for i, (v, w) in enumerate(zip(row, widths)))
        for row in table
    ]
    return "\n".join(lines + [""] + _summary_lines(result["summary"]))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Allocate a fixed budget of repeat runs across benchmark items."
    )
    parser.add_argument("input", help="CSV with columns item and pass_rate (or variance); - for stdin")
    parser.add_argument("--budget", type=int, required=True, help="total number of runs")
    parser.add_argument("--min-per-item", type=int, default=1, help="fewest runs per item (default 1)")
    parser.add_argument("--format", choices=["table", "json", "csv"], default="table")
    args = parser.parse_args(argv)

    try:
        if args.input == "-":
            items = read_items(sys.stdin)
        else:
            with open(args.input, newline="", encoding="utf-8-sig") as handle:
                items = read_items(handle)
        result = plan(items, args.budget, args.min_per_item)
    except (AllocationError, OSError, UnicodeDecodeError, csv.Error) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    if args.format == "json":
        print(json.dumps(result, indent=2))
    elif args.format == "csv":
        writer = csv.DictWriter(sys.stdout, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(result["items"])
        print("\n".join(_summary_lines(result["summary"])), file=sys.stderr)  # keep stdout pure CSV
    else:
        print(format_table(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
