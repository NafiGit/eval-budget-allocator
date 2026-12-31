# eval-budget-allocator

## The problem

Model outputs vary between runs, so benchmarks repeat each item and average. The usual plan gives every item the same number of repeats. But an item that passes 99% of the time barely changes from run to run, while a coin-flip item changes a lot. With a fixed budget, equal repeats spend too much on the first kind and too little on the second.

This tool splits the budget using **Neyman allocation**: runs proportional to `sqrt(p(1-p))`, where `p` is your estimated pass rate for the item. It then shows the estimated variance of the benchmark mean under both plans.

Python standard library only. `index.html` is the same calculator as a single offline page: open it in a browser.

## Usage

Input is a CSV with a header. `demo_items.csv` is **made-up demo data**, not measurements of any model or benchmark.

```sh
python3 eval_allocator.py demo_items.csv --budget 200
```

```
item                pass_rate     std  uniform_runs  neyman_runs
demo-arithmetic        0.9800  0.1400            20            8
demo-date-parsing      0.9500  0.2179            20           13
demo-json-output       0.9000  0.3000            20           18
demo-code-fix          0.5500  0.4975            20           29
demo-multi-hop-qa      0.5000  0.5000            20           29
demo-tool-choice       0.7000  0.4583            20           27
demo-long-context      0.3500  0.4770            20           28
demo-refusal-check     0.9900  0.0995            20            6
demo-sql-query         0.8000  0.4000            20           24
demo-proof-step        0.1000  0.3000            20           18

items: 10  budget: 200  min per item: 1
estimated variance of mean, uniform: 0.000676
estimated variance of mean, neyman:  0.000574785
variance reduction: 14.97%
```

```sh
# guarantee at least 10 runs per item
python3 eval_allocator.py demo_items.csv --budget 200 --min-per-item 10

# machine-readable output
python3 eval_allocator.py demo_items.csv --budget 200 --format json
python3 eval_allocator.py demo_items.csv --budget 200 --format csv > plan.csv   # summary goes to stderr

# read from stdin, giving per-run variance instead of pass rate
printf 'item,variance\na,0.25\nb,0.04\n' | python3 eval_allocator.py - --budget 50
```

| Flag | Meaning |
|---|---|
| `--budget` | total runs, required (at most 1,000,000,000) |
| `--min-per-item` | fewest runs per item, default 1 |
| `--format` | `table` (default), `json` or `csv` |

The CSV needs an `item` column and either `pass_rate` (0 to 1) or `variance` (0 to 0.25, the maximum for a score between 0 and 1), not both. Other columns are ignored. Item names must be unique. With `variance` input, `pass_rate` is shown as empty. Bad input prints `error: ...` and exits with status 2.

The web page takes only `item,pass_rate` lines and splits each at the last comma. It does not handle CSV quoting.

## How the math works

For `N` items, the benchmark score is the unweighted mean of the per-item pass rates. If item `i` gets `n_i` independent runs, the variance of that score over repeated experiments is

```
Var = (1 / N^2) * sum( p_i (1 - p_i) / n_i )
```

Minimising this with `sum(n_i) = budget` gives `n_i` proportional to `sqrt(p_i (1 - p_i))`.

Runs must be whole numbers and at least the minimum. One more run for an item with `n` runs lowers its term by `p(1-p) / (n (n+1))`, and these gains shrink as `n` grows. So taking the largest gains first gives the best integer plan under that formula. The code finds most of them by bisection, so large budgets are fast. Items held at the minimum get exactly the minimum, and the rest stay roughly proportional to their standard deviation.

Uniform means `budget // N` runs each, with leftover runs going to the first items in input order. The reported reduction is `100 * (Var_uniform - Var_neyman) / Var_uniform`.

**Scoring afterwards:** average each item's runs first, then average the items. Pooling all runs would give uncertain items more weight and change what you are measuring.

## Limits

- **The estimates are only as good as your pass-rate guesses.** Both variance figures are computed from the guesses. With wrong guesses, this plan can be *worse* than uniform. For two items and 40 runs, guessing 0.99 and 0.5 when both are really 0.5 gives a 7 / 33 split, with true variance 0.0108 against 0.0063 for uniform.
- A guess of exactly 0 or 1 says the item never varies, so it gets only the minimum. From a small pilot, that is rarely safe: raise `--min-per-item`, or move guesses away from 0 and 1.
- This is plain Neyman allocation. It is **not** MMNA and uses no item response theory (IRT). It does not model item difficulty, model ability or correlation between items.
- It assumes runs are independent.
- It covers only run-to-run noise on these items, not the uncertainty from which items are in the benchmark.
- It allocates once. It does not update the plan as results arrive.

## Tests

```sh
python3 -m unittest -v
```

The tests include a comparison with exhaustive search on small cases. If `node` is installed, they also check that the JavaScript in `index.html` gives the same plans as the Python.

## Screenshots

The page before allocating. The pass rates are demo data.

![Eval budget allocator before allocating, with demo pass rates and a 200 run budget](shots/01-before-allocate.png)

After clicking Allocate. Neyman runs go to the uncertain items and the estimated variance of the mean falls.

![Eval budget allocator after allocating, showing uniform and Neyman runs per item and a 14.97 percent variance reduction on demo data](shots/02-after-allocate.png)

## Screenshots

The browser tool with its built-in demo data (made-up pass rates, not a real benchmark). Budget 200 runs:

![Browser tool after clicking Allocate with a 200 run budget, showing uniform and Neyman variance cards and a per item table](screenshots/after.png)

Same demo data with a tighter budget of 80 runs:

![Browser tool after clicking Allocate with an 80 run budget](screenshots/after-80.png)

## Screenshots

![Demo page before allocating](screenshot-before.png)

![Demo page after allocating 200 runs, showing the Neyman plan and a 14.97% estimated variance reduction on the labelled demo data](screenshot-after.png)

![Demo page with a tight budget of 40 runs](screenshot-budget40.png)

The pass rates in these screenshots are made-up demo data. They show how the allocator works, not results for any real benchmark.

## Screenshots

![Demo page before allocating, with demo data loaded](screenshots/before-allocate.png)

![Demo page after clicking Allocate, showing the Neyman plan and variance comparison](screenshots/after-allocate.png)

Screenshots show the bundled demo data only.
