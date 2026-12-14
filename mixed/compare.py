"""Сравнивает сохранённые предсказания двух моделей на одних и тех же снимках."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent / "results"


def read_predictions(arm, split):
    path = RESULTS / arm / f"{split}_predictions.csv"
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def pair_predictions(split):
    """По каждому снимку отмечает, какие модели дали верный ответ."""
    control = read_predictions("control", split)
    mixed = read_predictions("mixed", split)
    pairs = []
    for baseline, candidate in zip(control, mixed, strict=True):
        if any(baseline.get(key) != candidate.get(key) for key in ("file", "true_label", "source")):
            raise ValueError(f"Different evaluation examples at {baseline['file']}")
        label = baseline["true_label"]
        pairs.append(
            {
                "source": baseline.get("source", "legacy"),
                "true_label": label,
                "control_correct": baseline["predicted_label"] == label,
                "mixed_correct": candidate["predicted_label"] == label,
            }
        )
    return pairs


def group_examples(split, pairs):
    groups = {"all": pairs}
    if split != "legacy_test":
        for source in ("EuroSAT", "BigEarthNet"):
            groups[source] = [pair for pair in pairs if pair["source"] == source]
        # Отдельный расчёт показывает влияние неоднозначной разметки рек.
        groups["BigEarthNet_without_River"] = [
            pair for pair in groups["BigEarthNet"] if pair["true_label"] != "River"
        ]
    return groups


def score_group(split, source, label, pairs):
    count = len(pairs)
    control_correct = sum(pair["control_correct"] for pair in pairs)
    mixed_correct = sum(pair["mixed_correct"] for pair in pairs)
    both = sum(pair["control_correct"] and pair["mixed_correct"] for pair in pairs)
    control_only = control_correct - both
    mixed_only = mixed_correct - both
    return {
        "split": split,
        "source": source,
        "label": label,
        "count": count,
        "control_correct": control_correct,
        "mixed_correct": mixed_correct,
        "both_correct": both,
        "control_only": control_only,
        "mixed_only": mixed_only,
        "both_wrong": count - both - mixed_only - control_only,
        "delta_pp": 100 * (mixed_only - control_only) / count,
    }


def paired_scores(split):
    pairs = pair_predictions(split)
    for source, examples in group_examples(split, pairs).items():
        yield score_group(split, source, "all", examples)
        if source == "BigEarthNet_without_River":
            continue
        labels = sorted({pair["true_label"] for pair in examples})
        for label in labels:
            subset = [pair for pair in examples if pair["true_label"] == label]
            yield score_group(split, source, label, subset)


def plot(rows):
    test = {(r["split"], r["source"]): r for r in rows if r["label"] == "all"}
    items = [test["test", s] for s in ("all", "EuroSAT", "BigEarthNet")] + [
        test["legacy_test", "all"]
    ]
    names = ["Смешанный тест", "Из него EuroSAT", "Из него BigEarthNet", "Прежний внешний тест"]
    fig, axis = plt.subplots(figsize=(10.5, 4.5), layout="constrained")
    for offset, key, title, color in [
        (-0.17, "control_correct", "Обучение на EuroSAT", "#536881"),
        (0.17, "mixed_correct", "Обучение на смеси", "#087b73"),
    ]:
        values = [100 * r[key] / r["count"] for r in items]
        bars = axis.barh(
            [i + offset for i in range(len(values))], values, 0.30, label=title, color=color
        )
        axis.bar_label(bars, labels=[f"{v:.2f}%" for v in values], padding=5, fontsize=10)
    axis.set_yticks(
        range(len(names)), [f"{name}  (n = {r['count']})" for name, r in zip(names, items)]
    )
    axis.invert_yaxis()
    axis.set(xlim=(0, 112), xticks=range(0, 101, 20), xlabel="Доля верных ответов, %")
    axis.set_axisbelow(True)
    axis.grid(axis="x", alpha=0.2)
    axis.spines[:].set_visible(False)
    axis.tick_params(length=0)
    axis.legend(loc="lower center", bbox_to_anchor=(0.45, 1.01), ncol=2, frameon=False)
    fig.savefig(RESULTS / "comparison.png", dpi=165)
    plt.close(fig)


def main():
    rows = []
    for split in ("val", "test", "legacy_test"):
        rows.extend(paired_scores(split))
    with (RESULTS / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    plot(rows)


if __name__ == "__main__":
    main()
