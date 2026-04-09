from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config


REQUIRED_COLUMNS = [
    "product_name",
    "price_average",
    "feasibility",
    "research_alignment",
    "global_health_potential",
]


def score_lower_better(value: float, lower_full: float, upper_zero: float) -> float:
    if value <= lower_full:
        return 1.0
    if value >= upper_zero:
        return 0.0
    return (upper_zero - value) / (upper_zero - lower_full)


def score_higher_better(value: float, lower_zero: float, upper_full: float) -> float:
    if value <= lower_zero:
        return 0.0
    if value >= upper_full:
        return 1.0
    return (value - lower_zero) / (upper_full - lower_zero)


def load_input_data(input_path: Path) -> pd.DataFrame:
    dataframe = pd.read_csv(input_path)

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in dataframe.columns]
    if missing_columns:
        raise ValueError(
            "The input file is missing required columns: " + ", ".join(missing_columns)
        )

    return dataframe


def add_metric_scores(dataframe: pd.DataFrame) -> pd.DataFrame:
    scored_dataframe = dataframe.copy()

    scored_dataframe["price_score"] = scored_dataframe["price_average"].apply(
        lambda value: score_lower_better(
            value=value,
            lower_full=config.PRICE_LOWER_FULL,
            upper_zero=config.PRICE_UPPER_ZERO,
        )
    )

    scored_dataframe["feasibility_score"] = scored_dataframe["feasibility"].apply(
        lambda value: score_higher_better(
            value=value,
            lower_zero=config.FEASIBILITY_LOWER_ZERO,
            upper_full=config.FEASIBILITY_UPPER_FULL,
        )
    )

    scored_dataframe["research_alignment_score"] = scored_dataframe["research_alignment"].apply(
        lambda value: score_higher_better(
            value=value,
            lower_zero=config.RESEARCH_ALIGNMENT_LOWER_ZERO,
            upper_full=config.RESEARCH_ALIGNMENT_UPPER_FULL,
        )
    )

    scored_dataframe["global_health_potential_score"] = scored_dataframe[
        "global_health_potential"
    ].apply(
        lambda value: score_higher_better(
            value=value,
            lower_zero=config.GLOBAL_HEALTH_POTENTIAL_LOWER_ZERO,
            upper_full=config.GLOBAL_HEALTH_POTENTIAL_UPPER_FULL,
        )
    )

    return scored_dataframe


def compute_composite_score(dataframe: pd.DataFrame) -> pd.DataFrame:
    scored_dataframe = dataframe.copy()

    scored_dataframe["composite_score"] = (
        config.COMPOSITE_WEIGHTS["price_average"] * scored_dataframe["price_score"]
        + config.COMPOSITE_WEIGHTS["feasibility"] * scored_dataframe["feasibility_score"]
        + config.COMPOSITE_WEIGHTS["research_alignment"]
        * scored_dataframe["research_alignment_score"]
        + config.COMPOSITE_WEIGHTS["global_health_potential"]
        * scored_dataframe["global_health_potential_score"]
    )

    return scored_dataframe


def compute_grouped_objectives(dataframe: pd.DataFrame) -> pd.DataFrame:
    grouped_dataframe = dataframe.copy()

    grouped_dataframe["execution_objective"] = (
        config.EXECUTION_WEIGHTS["price_average"] * grouped_dataframe["price_score"]
        + config.EXECUTION_WEIGHTS["feasibility"] * grouped_dataframe["feasibility_score"]
    )

    grouped_dataframe["mission_objective"] = (
        config.MISSION_WEIGHTS["research_alignment"]
        * grouped_dataframe["research_alignment_score"]
        + config.MISSION_WEIGHTS["global_health_potential"]
        * grouped_dataframe["global_health_potential_score"]
    )

    return grouped_dataframe


def dominates(point_a: np.ndarray, point_b: np.ndarray) -> bool:
    is_at_least_as_good_in_all_objectives = np.all(point_a >= point_b)
    is_strictly_better_in_at_least_one_objective = np.any(point_a > point_b)
    return bool(
        is_at_least_as_good_in_all_objectives
        and is_strictly_better_in_at_least_one_objective
    )


def find_pareto_front(objective_matrix: np.ndarray) -> np.ndarray:
    number_of_points = objective_matrix.shape[0]
    is_pareto = np.ones(number_of_points, dtype=bool)

    for point_index in range(number_of_points):
        if not is_pareto[point_index]:
            continue

        for comparison_index in range(number_of_points):
            if point_index == comparison_index:
                continue

            if dominates(
                point_a=objective_matrix[comparison_index],
                point_b=objective_matrix[point_index],
            ):
                is_pareto[point_index] = False
                break

    return is_pareto


def plot_pareto_front(dataframe: pd.DataFrame, output_figure_path: Path) -> None:
    objective_matrix = dataframe[["execution_objective", "mission_objective"]].to_numpy(
        dtype=float
    )
    pareto_mask = find_pareto_front(objective_matrix)

    plt.figure(figsize=(9, 7))
    plt.scatter(
        dataframe["execution_objective"],
        dataframe["mission_objective"],
        alpha=0.7,
        label="All devices",
    )
    plt.scatter(
        dataframe.loc[pareto_mask, "execution_objective"],
        dataframe.loc[pareto_mask, "mission_objective"],
        s=90,
        marker="x",
        label="Pareto front",
    )

    for _, row in dataframe.loc[pareto_mask].iterrows():
        plt.annotate(
            row["product_name"],
            (row["execution_objective"], row["mission_objective"]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8,
        )

    plt.xlabel("Execution objective")
    plt.ylabel("Mission objective")
    plt.title("Pareto Front for Simulated Medical Device Concepts")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_figure_path, dpi=200)
    plt.close()


def validate_score_ranges(dataframe: pd.DataFrame) -> None:
    score_columns = [
        "price_score",
        "feasibility_score",
        "research_alignment_score",
        "global_health_potential_score",
        "composite_score",
        "execution_objective",
        "mission_objective",
    ]

    for column_name in score_columns:
        minimum_value = dataframe[column_name].min()
        maximum_value = dataframe[column_name].max()

        if minimum_value < 0.0 or maximum_value > 1.0:
            raise ValueError(
                f"Column '{column_name}' is outside the expected [0, 1] range. "
                f"Observed min={minimum_value}, max={maximum_value}."
            )


def main() -> None:
    project_directory = Path(__file__).resolve().parent
    input_path = project_directory / config.INPUT_FILENAME
    output_path = project_directory / config.OUTPUT_FILENAME
    output_figure_path = project_directory / config.OUTPUT_FIGURE_FILENAME

    dataframe = load_input_data(input_path)
    dataframe = add_metric_scores(dataframe)
    dataframe = compute_composite_score(dataframe)
    dataframe = compute_grouped_objectives(dataframe)

    pareto_mask = find_pareto_front(
        dataframe[["execution_objective", "mission_objective"]].to_numpy(dtype=float)
    )
    dataframe["is_pareto"] = pareto_mask

    validate_score_ranges(dataframe)

    ranked_dataframe = dataframe.sort_values(
        by=["is_pareto", "composite_score"],
        ascending=[False, False],
    )
    ranked_dataframe.to_csv(output_path, index=False)

    plot_pareto_front(ranked_dataframe, output_figure_path)

    print(f"Loaded {len(dataframe)} devices from {input_path.name}.")
    print(f"Saved scored results to {output_path.name}.")
    print(f"Saved Pareto plot to {output_figure_path.name}.")
    print()
    print("Top 5 devices by composite score:")
    display_columns = [
        "product_name",
        "composite_score",
        "execution_objective",
        "mission_objective",
        "is_pareto",
    ]
    print(ranked_dataframe[display_columns].head(5).to_string(index=False))


if __name__ == "__main__":
    main()
