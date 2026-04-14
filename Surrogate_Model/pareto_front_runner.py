from __future__ import annotations

from dataclasses import dataclass
import math

from typing import Iterable

from data_utilities.data_config import include_only
from data_utilities.data_source_factory import create_device_data_source

from Surrogate_Model.objective_function import (
    DeviceObjectivePoint,
    dominates,
    satisfies_constraints,
)


NUM_DEVICES = 2206

REQUESTED_COLUMNS = [
    "product_name",
    "medical_specialty",
    "intended_use",
    "feasibility",
    "research_alignment",
    "global_health_potential",
    "alternative_effectiveness",
    "fda_class",
    "price_average",
    "fda_listings",
    "fda_clearances_approvals",
    "complexity",
]

@dataclass(frozen=True)
class IdealPoint:
    feasibility: float
    research_alignment: float
    global_health_potential: float
    alternative_effectiveness: float

USER_DEFINED_IDEAL_POINT = IdealPoint(
    feasibility=5.0,
    research_alignment=12.0,
    global_health_potential=5.0,
    alternative_effectiveness=1.0,
)


def collect_device_points() -> list[DeviceObjectivePoint]:
    include_only(*REQUESTED_COLUMNS)
    data_source = create_device_data_source()

    points: list[DeviceObjectivePoint] = []

    print("\n[START] Collecting device objective points...")

    for device_id in range(1, NUM_DEVICES + 1):
        if device_id % 100 == 0:
            print(f"  Checked up to id={device_id}")

        try:
            row = data_source.get_datapoints_by_id(device_id)
        except ValueError:
            continue

        if not row:
            continue

        point = DeviceObjectivePoint(
            device_id=device_id,
            product_name=str(row["product_name"]).strip(),
            medical_specialty=str(row["medical_specialty"]).strip(),
            intended_use=str(row["intended_use"]).strip(),
            feasibility=float(row["feasibility"]),
            research_alignment=float(row["research_alignment"]),
            global_health_potential=float(row["global_health_potential"]),
            alternative_effectiveness=float(row["alternative_effectiveness"]),
            fda_class=float(row["fda_class"]),
            price_average=float(row["price_average"]),
            fda_listings=float(row["fda_listings"]),
            fda_clearances_approvals=float(row["fda_clearances_approvals"]),
            complexity=float(row["complexity"]),
        )

        points.append(point)

    print(f"[DONE] Collected {len(points)} device points")
    return points


def filter_feasible_points(points: Iterable[DeviceObjectivePoint]) -> list[DeviceObjectivePoint]:
    feasible_points = [point for point in points if satisfies_constraints(point)]
    print(f"[DONE] Feasible points: {len(feasible_points)}")
    return feasible_points


def compute_pareto_front(points: list[DeviceObjectivePoint]) -> list[DeviceObjectivePoint]:
    print("\n[START] Computing Pareto frontier...")

    pareto_points: list[DeviceObjectivePoint] = []

    for candidate_index, candidate in enumerate(points):
        if candidate_index % 100 == 0:
            print(f"  Evaluated {candidate_index}/{len(points)} candidates")

        is_dominated = False

        for challenger in points:
            if challenger is candidate:
                continue

            if dominates(challenger, candidate):
                is_dominated = True
                break

        if not is_dominated:
            pareto_points.append(candidate)

    print(f"[DONE] Pareto-optimal points: {len(pareto_points)}")
    return pareto_points


def sort_pareto_points(points: list[DeviceObjectivePoint]) -> list[DeviceObjectivePoint]:
    return sorted(
        points,
        key=lambda point: (
            -point.feasibility,
            -point.research_alignment,
            -point.global_health_potential,
            point.alternative_effectiveness,
            point.price_average,
            point.fda_listings,
            point.fda_clearances_approvals,
        ),
    )

def compute_normalized_distance_to_ideal(
    point: DeviceObjectivePoint,
    ideal_point: IdealPoint,
) -> float:
    """
    Compute Euclidean distance in normalized objective space.

    Maximize objectives are normalized so that ideal corresponds to 1.
    The minimize objective is normalized so that ideal corresponds to 1
    when the point matches the ideal minimum.
    """
    normalized_feasibility_gap = (ideal_point.feasibility - point.feasibility) / 4.0
    normalized_alignment_gap = (
        ideal_point.research_alignment - point.research_alignment
    ) / 12.0
    normalized_health_gap = (
        ideal_point.global_health_potential - point.global_health_potential
    ) / 4.0
    normalized_alternative_gap = (
        point.alternative_effectiveness - ideal_point.alternative_effectiveness
    ) / 4.0

    return math.sqrt(
        normalized_feasibility_gap ** 2
        + normalized_alignment_gap ** 2
        + normalized_health_gap ** 2
        + normalized_alternative_gap ** 2
    )


def score_pareto_points_against_ideal(
    points: list[DeviceObjectivePoint],
    ideal_point: IdealPoint,
) -> list[dict[str, float | int | str]]:
    """
    Score Pareto points on [0, 1] using inverse normalized distance from
    the ideal point.

    Closest Pareto point gets score 1.0.
    Farthest Pareto point gets score 0.0.
    """
    if not points:
        return []

    scored_rows: list[dict[str, float | int | str]] = []

    for point in points:
        distance = compute_normalized_distance_to_ideal(point, ideal_point)
        scored_rows.append(
            {
                "device_id": point.device_id,
                "product_name": point.product_name,
                "medical_specialty": point.medical_specialty,
                "intended_use": point.intended_use,
                "feasibility": point.feasibility,
                "research_alignment": point.research_alignment,
                "global_health_potential": point.global_health_potential,
                "alternative_effectiveness": point.alternative_effectiveness,
                "fda_class": point.fda_class,
                "price_average": point.price_average,
                "fda_listings": point.fda_listings,
                "fda_clearances_approvals": point.fda_clearances_approvals,
                "complexity": point.complexity,
                "distance_to_ideal": distance,
            }
        )

    distances = [row["distance_to_ideal"] for row in scored_rows]
    min_distance = min(distances)
    max_distance = max(distances)

    for row in scored_rows:
        distance = row["distance_to_ideal"]

        if max_distance == min_distance:
            inverse_normalized_score = 1.0
        else:
            inverse_normalized_score = 1.0 - (
                (distance - min_distance) / (max_distance - min_distance)
            )

        row["ideal_score"] = inverse_normalized_score

    scored_rows.sort(
        key=lambda row: (
            -row["ideal_score"],
            row["distance_to_ideal"],
            -row["feasibility"],
            -row["research_alignment"],
            -row["global_health_potential"],
            row["alternative_effectiveness"],
        )
    )

    return scored_rows


def print_pareto_front(points: list[DeviceObjectivePoint]) -> None:
    if not points:
        print("No Pareto-optimal feasible points found.")
        return

    product_width = max(len("Product Name"), max(len(point.product_name) for point in points))
    specialty_width = max(len("Medical Specialty"), max(len(point.medical_specialty) for point in points))
    use_width = max(len("Use Case"), max(len(point.intended_use) for point in points))

    header = (
        f"{'ID':>4} | "
        f"{'Product Name':<{product_width}} | "
        f"{'Medical Specialty':<{specialty_width}} | "
        f"{'Use Case':<{use_width}} | "
        f"{'Feas':>5} | "
        f"{'Align':>5} | "
        f"{'Health':>6} | "
        f"{'Alt Eff':>7} | "
        f"{'FDA':>3} | "
        f"{'Price':>8} | "
        f"{'Listings':>8} | "
        f"{'Approvals':>9} | "
        f"{'Complex':>7}"
    )

    print("\nPareto Frontier:\n")
    print(header)
    print("-" * len(header))

    for point in points:
        print(
            f"{point.device_id:>4} | "
            f"{point.product_name:<{product_width}} | "
            f"{point.medical_specialty:<{specialty_width}} | "
            f"{point.intended_use:<{use_width}} | "
            f"{point.feasibility:>5.2f} | "
            f"{point.research_alignment:>5.2f} | "
            f"{point.global_health_potential:>6.2f} | "
            f"{point.alternative_effectiveness:>7.2f} | "
            f"{point.fda_class:>3.0f} | "
            f"{point.price_average:>8.2f} | "
            f"{point.fda_listings:>8.0f} | "
            f"{point.fda_clearances_approvals:>9.0f} | "
            f"{point.complexity:>7.2f}"
        )

def print_scored_feasible_points(
    scored_rows: list[dict[str, float | int | str]],
    ideal_point: IdealPoint,
) -> None:
    if not scored_rows:
        print("\nNo scored feasible points found.")
        return

    product_width = max(len("Product Name"), max(len(str(row["product_name"])) for row in scored_rows))
    specialty_width = max(len("Medical Specialty"), max(len(str(row["medical_specialty"])) for row in scored_rows))
    use_width = max(len("Use Case"), max(len(str(row["intended_use"])) for row in scored_rows))

    print("\nIdeal Point:\n")
    print(
        f"Feasibility={ideal_point.feasibility:.2f}, "
        f"Research Alignment={ideal_point.research_alignment:.2f}, "
        f"Global Health Potential={ideal_point.global_health_potential:.2f}, "
        f"Alternative Effectiveness={ideal_point.alternative_effectiveness:.2f}"
    )

    header = (
        f"{'ID':>4} | "
        f"{'Product Name':<{product_width}} | "
        f"{'Medical Specialty':<{specialty_width}} | "
        f"{'Use Case':<{use_width}} | "
        f"{'Feas':>5} | "
        f"{'Align':>5} | "
        f"{'Health':>6} | "
        f"{'Alt Eff':>7} | "
        f"{'Distance':>8} | "
        f"{'Ideal Score':>11}"
    )

    print("\nScored Pareto Candidates:\n")
    print(header)
    print("-" * len(header))

    for row in scored_rows:
        print(
            f"{int(row['device_id']):>4} | "
            f"{str(row['product_name']):<{product_width}} | "
            f"{str(row['medical_specialty']):<{specialty_width}} | "
            f"{str(row['intended_use']):<{use_width}} | "
            f"{float(row['feasibility']):>5.2f} | "
            f"{float(row['research_alignment']):>5.2f} | "
            f"{float(row['global_health_potential']):>6.2f} | "
            f"{float(row['alternative_effectiveness']):>7.2f} | "
            f"{float(row['distance_to_ideal']):>8.4f} | "
            f"{float(row['ideal_score']):>11.4f}"
        )


def print_constraint_funnel(points: list[DeviceObjectivePoint]) -> None:
    checks = [
        ("feasibility >= 3", lambda p: p.feasibility >= 3),
        ("research_alignment >= 6", lambda p: p.research_alignment >= 6),
        ("global_health_potential >= 3", lambda p: p.global_health_potential >= 3),
        ("fda_class < 3", lambda p: p.fda_class < 3),
        ("price_average < 1000", lambda p: p.price_average < 1000),
        ("fda_listings < 30", lambda p: p.fda_listings < 30),
        ("fda_clearances_approvals <= 2", lambda p: p.fda_clearances_approvals <= 2),
        ("complexity >= 2", lambda p: p.complexity >= 2),
        ("complexity <= 4", lambda p: p.complexity <= 4),
    ]

    print("\nConstraint Funnel:\n")

    current_points = list(points)
    for name, check in checks:
        current_points = [point for point in current_points if check(point)]
        print(f"{name:<35} {len(current_points)}")


def main() -> None:
    all_points = collect_device_points()
    print_constraint_funnel(all_points)

    feasible_points = filter_feasible_points(all_points)
    pareto_points = compute_pareto_front(feasible_points)
    pareto_points = sort_pareto_points(pareto_points)

    print_pareto_front(pareto_points)

    scored_feasible_rows = score_pareto_points_against_ideal(
        points=feasible_points,
        ideal_point=USER_DEFINED_IDEAL_POINT,
    )
    print_scored_feasible_points(
        scored_rows=scored_feasible_rows,
        ideal_point=USER_DEFINED_IDEAL_POINT,
    )


if __name__ == "__main__":
    main()