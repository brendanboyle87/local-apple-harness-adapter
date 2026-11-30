"""Draw standalone memory and runtime figures from recorded medians."""

from html import escape
from pathlib import Path
from statistics import median

from .workload import read

RESULTS = Path(__file__).resolve().parent / "results"
CASES = ("short", "median", "upper")
METHODS = (
    ("checkpointed", "Dense checkpointed, matched fallback", "#646b77"),
    ("native", "Dense checkpointed, native", "#8095a8"),
    ("unsegmented", "Cached autodiff", "#22678a"),
    ("slab_views", "Shared KV replay", "#aa571f"),
    ("slab_depth", "Shared KV + layer checkpointing", "#10796a"),
    ("cached_depth", "Cached + layer checkpointing (upper)", "#6a4d8a"),
)


def values(field, scale):
    rows = []
    for case in CASES:
        record = read(RESULTS / f"{case}.json")
        runs = record["runs"]
        native = read(RESULTS / f"{case}-native.json")["runs"]
        extra = read(RESULTS / "upper-cached-depth.json")["runs"] if case == "upper" else []
        medians = []
        for method, _, _ in METHODS:
            source, name = (native, "checkpointed") if method == "native" else (runs, method)
            if method == "cached_depth":
                source = extra
            observed = [run[name]["stats"][field] / scale for run in source if name in run]
            medians.append(median(observed) if observed else None)
        s = record["settings"]
        rows.append((f"{case.capitalize()} · {s['prompt']:,} / {s['completion']}", medians))
    return rows


def plot(filename, title, units, rows, tick, threshold=None):
    limit_values = [value for _, group in rows for value in group if value is not None]
    upper = (int(max([*limit_values, threshold or 0]) / tick) + 1) * tick
    width, height, left, right = 1000, 610, 225, 935
    top, bottom = 116, 480

    def x(value):
        return left + (right - left) * value / upper

    def label(xx, yy, value, *, size=15, anchor="start", weight=400):
        return (
            f'<text x="{xx}" y="{yy}" text-anchor="{anchor}" font-size="{size}" '
            f'font-weight="{weight}">{escape(str(value))}</text>'
        )

    markup = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">',
        f'<rect width="{width}" height="{height}" fill="#fff"/>',
        '<g font-family="system-ui, sans-serif" fill="#172330">',
        label(32, 45, title, size=23, weight=650),
        label(32, 73, "Archived LFM3 · rank 32 · medians of warmed repetitions", size=15),
    ]
    for mark in range(0, upper + 1, tick):
        xx = x(mark)
        markup.extend(
            (
                f'<line x1="{xx}" y1="{top}" x2="{xx}" y2="{bottom}" stroke="#e2e8ee"/>',
                label(xx, bottom + 23, mark, size=13, anchor="middle"),
            )
        )
    markup.append(label((left + right) / 2, bottom + 46, units, anchor="middle"))
    for group_index, (name, numbers) in enumerate(rows):
        top_y = top + group_index * 123
        markup.append(label(32, top_y + 53, name, size=15, weight=550))
        for index, (_, _, color) in enumerate(METHODS):
            y = top_y + index * 17
            value = numbers[index]
            if value is not None:
                markup.extend(
                    (
                        f'<rect x="{left}" y="{y}" width="{x(value) - left:.2f}" height="13" fill="{color}"/>',
                        label(x(value) + 7, y + 11, f"{value:.2f}", size=12),
                    )
                )
    if threshold is not None:
        xx = x(threshold)
        markup.extend(
            (
                f'<line x1="{xx}" y1="{top - 7}" x2="{xx}" y2="{bottom}" '
                'stroke="#bec5ce" stroke-dasharray="4 4"/>',
                label(xx, top - 16, "Historical envelope 35.464 GiB", size=12, anchor="middle"),
            )
        )
    for index, (_, name, color) in enumerate(METHODS):
        xx, yy = 32 + (index % 3) * 320, 550 + (index // 3) * 25
        markup.extend(
            (
                f'<rect x="{xx}" y="{yy - 11}" width="13" height="13" fill="{color}"/>',
                label(xx + 20, yy, name, size=13),
            )
        )
    markup.append("</g></svg>")
    (RESULTS / filename).write_text("\n".join(markup) + "\n")


if __name__ == "__main__":
    plot(
        "memory.svg",
        "Gradient step peak allocator memory",
        "Peak active MLX allocation (GiB)",
        values("peak_mlx_bytes", 2**30),
        5,
        35.464,
    )
    plot(
        "runtime.svg",
        "Gradient step runtime",
        "Synchronized forward + backward (seconds)",
        values("total_seconds", 1),
        5,
    )
