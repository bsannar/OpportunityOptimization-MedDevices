from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np

from Surrogate_Model.specialty_data import SpecialtyUseDatabase


def plot_specialty_use_heatmap(
    specialty_use_database: SpecialtyUseDatabase,
    metric_name: str,
    title: str | None = None,
) -> None:
    """
    Plot a specialty/use-case heatmap from a SpecialtyUseDatabase instance.

    Expected metric_name values:
        - "average_feasibility"
        - "average_research_alignment"
        - "average_global_health_potential"
        - "average_alternative_effectiveness"

    Behavior:
        - rows = medical specialty
        - columns = use case
        - missing cells are shown in black
        - for average_alternative_effectiveness, low values are better,
          so the colormap is reversed
    """
    specialties = sorted(specialty_use_database.specialties.keys())

    all_use_cases = sorted({
        use_case_name
        for specialty_bucket in specialty_use_database.specialties.values()
        for use_case_name in specialty_bucket.use_cases.keys()
    })

    values = np.full((len(specialties), len(all_use_cases)), np.nan, dtype=float)

    for row_index, specialty_name in enumerate(specialties):
        specialty_bucket = specialty_use_database.specialties[specialty_name]

        for col_index, use_case_name in enumerate(all_use_cases):
            if use_case_name not in specialty_bucket.use_cases:
                continue

            use_case_bucket = specialty_bucket.use_cases[use_case_name]
            metric_value = getattr(use_case_bucket, metric_name)
            values[row_index, col_index] = float(metric_value)

    cmap_name = "viridis_r" if metric_name == "average_alternative_effectiveness" else "viridis"
    cmap = mpl.colormaps[cmap_name].copy()
    cmap.set_bad(color="black")

    fig, ax = plt.subplots(figsize=(12, 10))
    image = ax.imshow(values, aspect="auto", cmap=cmap)

    ax.set_xticks(range(len(all_use_cases)))
    ax.set_xticklabels(all_use_cases, rotation=45, ha="right")

    ax.set_yticks(range(len(specialties)))
    ax.set_yticklabels(specialties)

    if title is None:
        title = metric_name.replace("_", " ").title()
    ax.set_title(title)

    valid_values = values[~np.isnan(values)]
    threshold = 0.0 if valid_values.size == 0 else (valid_values.min() + valid_values.max()) / 2.0

    for row_index in range(values.shape[0]):
        for col_index in range(values.shape[1]):
            value = values[row_index, col_index]

            if np.isnan(value):
                ax.text(
                    col_index,
                    row_index,
                    "—",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=8,
                )
                continue

            text_color = "white" if value < threshold else "black"
            ax.text(
                col_index,
                row_index,
                f"{value:.2f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=8,
            )

    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label(title)

    fig.tight_layout()
    plt.show()