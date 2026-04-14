from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from data_utilities.data_config import include_only
from data_utilities.data_source_factory import create_device_data_source
from pulp import (
    LpBinary,
    LpMaximize,
    LpMinimize,
    LpProblem,
    LpStatus,
    LpVariable,
    PULP_CBC_CMD,
    lpSum,
    value,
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
class DeviceObjectivePoint:
    device_id: int
    product_name: str
    medical_specialty: str
    intended_use: str

    feasibility: float
    research_alignment: float
    global_health_potential: float
    alternative_effectiveness: float

    fda_class: float
    price_average: float
    fda_listings: float
    fda_clearances_approvals: float
    complexity: float


@dataclass(frozen=True)
class IdealPoint:
    feasibility: float
    research_alignment: float
    global_health_potential: float
    alternative_effectiveness: float


@dataclass(frozen=True)
class DesignSelection:
    selected_points: list[DeviceObjectivePoint]
    total_ideal_score: float
    used_specialties: list[str]
    used_use_cases: list[str]
    specialty_count: int
    use_case_count: int
    objective_value: float


USER_DEFINED_IDEAL_POINT = IdealPoint(
    feasibility=5.0,
    research_alignment=12.0,
    global_health_potential=5.0,
    alternative_effectiveness=1.0,
)


def satisfies_constraints(point: DeviceObjectivePoint) -> bool:
    return (
        point.feasibility >= 3
        and point.research_alignment >= 6
        and point.global_health_potential >= 3
        and point.fda_class < 3
        and point.price_average < 1000
        and point.fda_listings < 30
        and point.fda_clearances_approvals <= 2
        and point.complexity >= 2
        and point.complexity <= 4
    )


def compute_normalized_distance_to_ideal(
    point: DeviceObjectivePoint,
    ideal_point: IdealPoint,
) -> float:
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

    return (
        normalized_feasibility_gap ** 2
        + normalized_alignment_gap ** 2
        + normalized_health_gap ** 2
        + normalized_alternative_gap ** 2
    ) ** 0.5


def score_feasible_points_against_ideal(
    points: Iterable[DeviceObjectivePoint],
    ideal_point: IdealPoint,
) -> list[dict[str, float | int | str]]:
    points = list(points)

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

    distances = [float(row["distance_to_ideal"]) for row in scored_rows]
    min_distance = min(distances)
    max_distance = max(distances)

    for row in scored_rows:
        distance = float(row["distance_to_ideal"])

        if max_distance == min_distance:
            inverse_normalized_score = 1.0
        else:
            inverse_normalized_score = 1.0 - (
                (distance - min_distance) / (max_distance - min_distance)
            )

        row["ideal_score"] = inverse_normalized_score

    scored_rows.sort(
        key=lambda row: (
            -float(row["ideal_score"]),
            float(row["distance_to_ideal"]),
            -float(row["feasibility"]),
            -float(row["research_alignment"]),
            -float(row["global_health_potential"]),
            float(row["alternative_effectiveness"]),
        )
    )

    return scored_rows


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


def build_concentrated_design_space(
    feasible_points: list[DeviceObjectivePoint],
    ideal_point: IdealPoint,
    selection_size: int,
    specialty_penalty_weight: float = 0.15,
    use_case_penalty_weight: float = 0.10,
    solver_msg: bool = False,
) -> DesignSelection:
    if selection_size <= 0:
        raise ValueError("selection_size must be positive.")

    if selection_size > len(feasible_points):
        raise ValueError(
            f"selection_size={selection_size} exceeds number of feasible points={len(feasible_points)}."
        )

    scored_rows = score_feasible_points_against_ideal(feasible_points, ideal_point)
    point_by_id = {point.device_id: point for point in feasible_points}
    ideal_score_by_id = {
        int(row["device_id"]): float(row["ideal_score"])
        for row in scored_rows
    }

    specialties = sorted({point.medical_specialty for point in feasible_points})
    use_cases = sorted({point.intended_use for point in feasible_points})

    problem = LpProblem("Concentrated_Design_Space", LpMaximize)

    x = {
        point.device_id: LpVariable(f"x_{point.device_id}", cat=LpBinary)
        for point in feasible_points
    }
    y = {
        specialty: LpVariable(
            f"y_{sanitize_name(specialty)}",
            cat=LpBinary,
        )
        for specialty in specialties
    }
    z = {
        use_case: LpVariable(
            f"z_{sanitize_name(use_case)}",
            cat=LpBinary,
        )
        for use_case in use_cases
    }

    problem += (
        lpSum(ideal_score_by_id[point.device_id] * x[point.device_id] for point in feasible_points)
        - specialty_penalty_weight * lpSum(y[specialty] for specialty in specialties)
        - use_case_penalty_weight * lpSum(z[use_case] for use_case in use_cases)
    )

    problem += lpSum(x[point.device_id] for point in feasible_points) == selection_size

    for point in feasible_points:
        problem += x[point.device_id] <= y[point.medical_specialty]
        problem += x[point.device_id] <= z[point.intended_use]

    solver = PULP_CBC_CMD(msg=solver_msg)
    problem.solve(solver)

    if LpStatus[problem.status] != "Optimal":
        raise RuntimeError(f"Optimization failed with status: {LpStatus[problem.status]}")

    selected_points = [
        point
        for point in feasible_points
        if value(x[point.device_id]) is not None and value(x[point.device_id]) > 0.5
    ]

    used_specialties = sorted({
        point.medical_specialty
        for point in selected_points
    })
    used_use_cases = sorted({
        point.intended_use
        for point in selected_points
    })

    total_ideal_score = sum(ideal_score_by_id[point.device_id] for point in selected_points)
    objective_value = float(value(problem.objective))

    return DesignSelection(
        selected_points=sorted(
            selected_points,
            key=lambda point: (
                -ideal_score_by_id[point.device_id],
                -point.feasibility,
                -point.research_alignment,
                -point.global_health_potential,
                point.alternative_effectiveness,
            ),
        ),
        total_ideal_score=total_ideal_score,
        used_specialties=used_specialties,
        used_use_cases=used_use_cases,
        specialty_count=len(used_specialties),
        use_case_count=len(used_use_cases),
        objective_value=objective_value,
    )


def build_concentrated_design_space_lexicographic(
    feasible_points: list[DeviceObjectivePoint],
    ideal_point: IdealPoint,
    selection_size: int,
    alpha: float = 0.98,
    solver_msg: bool = False,
) -> DesignSelection:
    if selection_size <= 0:
        raise ValueError("selection_size must be positive.")

    if selection_size > len(feasible_points):
        raise ValueError(
            f"selection_size={selection_size} exceeds number of feasible points={len(feasible_points)}."
        )

    if not (0.0 < alpha <= 1.0):
        raise ValueError("alpha must be in the interval (0, 1].")

    scored_rows = score_feasible_points_against_ideal(feasible_points, ideal_point)
    ideal_score_by_id = {
        int(row["device_id"]): float(row["ideal_score"])
        for row in scored_rows
    }

    specialties = sorted({point.medical_specialty for point in feasible_points})
    use_cases = sorted({point.intended_use for point in feasible_points})

    # Stage 1: maximize total ideal score
    stage_1 = LpProblem("Design_Space_Stage_1", LpMaximize)
    x1 = {
        point.device_id: LpVariable(f"x1_{point.device_id}", cat=LpBinary)
        for point in feasible_points
    }

    stage_1 += lpSum(ideal_score_by_id[point.device_id] * x1[point.device_id] for point in feasible_points)
    stage_1 += lpSum(x1[point.device_id] for point in feasible_points) == selection_size

    solver = PULP_CBC_CMD(msg=solver_msg)
    stage_1.solve(solver)

    if LpStatus[stage_1.status] != "Optimal":
        raise RuntimeError(f"Stage 1 optimization failed with status: {LpStatus[stage_1.status]}")

    best_total_score = float(value(stage_1.objective))

    # Stage 2: stay near-optimal in score, then minimize categories
    stage_2 = LpProblem("Design_Space_Stage_2", LpMinimize)

    x2 = {
        point.device_id: LpVariable(f"x2_{point.device_id}", cat=LpBinary)
        for point in feasible_points
    }
    y2 = {
        specialty: LpVariable(f"y2_{sanitize_name(specialty)}", cat=LpBinary)
        for specialty in specialties
    }
    z2 = {
        use_case: LpVariable(f"z2_{sanitize_name(use_case)}", cat=LpBinary)
        for use_case in use_cases
    }

    stage_2 += lpSum(y2[specialty] for specialty in specialties) + lpSum(z2[use_case] for use_case in use_cases)

    stage_2 += lpSum(x2[point.device_id] for point in feasible_points) == selection_size
    stage_2 += (
        lpSum(ideal_score_by_id[point.device_id] * x2[point.device_id] for point in feasible_points)
        >= alpha * best_total_score
    )

    for point in feasible_points:
        stage_2 += x2[point.device_id] <= y2[point.medical_specialty]
        stage_2 += x2[point.device_id] <= z2[point.intended_use]

    stage_2.solve(solver)

    if LpStatus[stage_2.status] != "Optimal":
        raise RuntimeError(f"Stage 2 optimization failed with status: {LpStatus[stage_2.status]}")

    selected_points = [
        point
        for point in feasible_points
        if value(x2[point.device_id]) is not None and value(x2[point.device_id]) > 0.5
    ]

    used_specialties = sorted({
        point.medical_specialty
        for point in selected_points
    })
    used_use_cases = sorted({
        point.intended_use
        for point in selected_points
    })

    total_ideal_score = sum(ideal_score_by_id[point.device_id] for point in selected_points)
    objective_value = float(value(stage_2.objective))

    return DesignSelection(
        selected_points=sorted(
            selected_points,
            key=lambda point: (
                -ideal_score_by_id[point.device_id],
                -point.feasibility,
                -point.research_alignment,
                -point.global_health_potential,
                point.alternative_effectiveness,
            ),
        ),
        total_ideal_score=total_ideal_score,
        used_specialties=used_specialties,
        used_use_cases=used_use_cases,
        specialty_count=len(used_specialties),
        use_case_count=len(used_use_cases),
        objective_value=objective_value,
    )


def print_design_selection(
    selection: DesignSelection,
    ideal_point: IdealPoint,
    feasible_points: list[DeviceObjectivePoint],
) -> None:
    scored_feasible_rows = score_feasible_points_against_ideal(feasible_points, ideal_point)
    score_lookup = {
        int(row["device_id"]): float(row["ideal_score"])
        for row in scored_feasible_rows
    }

    print("\nDesign Space Selection Summary:\n")
    print(f"Selected points:   {len(selection.selected_points)}")
    print(f"Total ideal score: {selection.total_ideal_score:.4f}")
    print(f"Used specialties:  {selection.specialty_count} -> {selection.used_specialties}")
    print(f"Used use cases:    {selection.use_case_count} -> {selection.used_use_cases}")
    print(f"Objective value:   {selection.objective_value:.4f}")

    if not selection.selected_points:
        print("\nNo points selected.")
        return

    product_width = max(len("Product Name"), max(len(point.product_name) for point in selection.selected_points))
    specialty_width = max(len("Medical Specialty"), max(len(point.medical_specialty) for point in selection.selected_points))
    use_width = max(len("Use Case"), max(len(point.intended_use) for point in selection.selected_points))

    header = (
        f"{'ID':>4} | "
        f"{'Product Name':<{product_width}} | "
        f"{'Medical Specialty':<{specialty_width}} | "
        f"{'Use Case':<{use_width}} | "
        f"{'Ideal Score':>11} | "
        f"{'Feas':>5} | "
        f"{'Align':>5} | "
        f"{'Health':>6} | "
        f"{'Alt Eff':>7}"
    )

    print("\nSelected Points:\n")
    print(header)
    print("-" * len(header))

    for point in selection.selected_points:
        print(
            f"{point.device_id:>4} | "
            f"{point.product_name:<{product_width}} | "
            f"{point.medical_specialty:<{specialty_width}} | "
            f"{point.intended_use:<{use_width}} | "
            f"{score_lookup[point.device_id]:>11.4f} | "
            f"{point.feasibility:>5.2f} | "
            f"{point.research_alignment:>5.2f} | "
            f"{point.global_health_potential:>6.2f} | "
            f"{point.alternative_effectiveness:>7.2f}"
        )


def sanitize_name(raw_name: str) -> str:
    sanitized = "".join(
        character if character.isalnum() else "_"
        for character in raw_name
    )
    while "__" in sanitized:
        sanitized = sanitized.replace("__", "_")
    return sanitized.strip("_")


def main() -> None:
    all_points = collect_device_points()
    feasible_points = filter_feasible_points(all_points)

    if not feasible_points:
        print("No feasible points found.")
        return

    selection_size = 12

    if True:
        weighted_selection = build_concentrated_design_space(
            feasible_points=feasible_points,
            ideal_point=USER_DEFINED_IDEAL_POINT,
            selection_size=selection_size,
            specialty_penalty_weight=0.30,
            use_case_penalty_weight=0.10,
            solver_msg=False,
        )
        print_design_selection(
            selection=weighted_selection,
            ideal_point=USER_DEFINED_IDEAL_POINT,
            feasible_points=feasible_points,
        )

    if False:
        lexicographic_selection = build_concentrated_design_space_lexicographic(
            feasible_points=feasible_points,
            ideal_point=USER_DEFINED_IDEAL_POINT,
            selection_size=selection_size,
            alpha=0.98,
            solver_msg=False,
        )
        print_design_selection(
            selection=lexicographic_selection,
            ideal_point=USER_DEFINED_IDEAL_POINT,
            feasible_points=feasible_points,
        )


if __name__ == "__main__":
    main()