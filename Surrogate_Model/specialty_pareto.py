from __future__ import annotations

from Surrogate_Model.specialty_data import SpecialtyUseDatabase


def get_pareto_front(
    specialty_use_database: SpecialtyUseDatabase,
) -> list[dict[str, float | str | int]]:
    """
    Compute the Pareto front over specialty/use combinations using
    bucket-average scores.

    Maximize:
        - average_feasibility
        - average_research_alignment
        - average_global_health_potential

    Minimize:
        - average_alternative_effectiveness
    """
    combinations: list[dict[str, float | str | int]] = []

    for specialty_name in sorted(specialty_use_database.specialties):
        specialty_bucket = specialty_use_database.specialties[specialty_name]

        for use_case_name in sorted(specialty_bucket.use_cases):
            use_case_bucket = specialty_bucket.use_cases[use_case_name]

            if use_case_bucket.count == 0:
                continue

            combinations.append(
                {
                    "medical_specialty": specialty_name,
                    "use_case": use_case_name,
                    "count": use_case_bucket.count,
                    "average_feasibility": use_case_bucket.average_feasibility,
                    "average_research_alignment": use_case_bucket.average_research_alignment,
                    "average_global_health_potential": use_case_bucket.average_global_health_potential,
                    "average_alternative_effectiveness": use_case_bucket.average_alternative_effectiveness,
                }
            )

    def dominates(a: dict[str, float | str | int], b: dict[str, float | str | int]) -> bool:
        not_worse_in_all = (
            a["average_feasibility"] >= b["average_feasibility"]
            and a["average_research_alignment"] >= b["average_research_alignment"]
            and a["average_global_health_potential"] >= b["average_global_health_potential"]
            and a["average_alternative_effectiveness"] <= b["average_alternative_effectiveness"]
        )

        strictly_better_in_one = (
            a["average_feasibility"] > b["average_feasibility"]
            or a["average_research_alignment"] > b["average_research_alignment"]
            or a["average_global_health_potential"] > b["average_global_health_potential"]
            or a["average_alternative_effectiveness"] < b["average_alternative_effectiveness"]
        )

        return not_worse_in_all and strictly_better_in_one

    pareto_front: list[dict[str, float | str | int]] = []

    for candidate in combinations:
        is_dominated = False

        for challenger in combinations:
            if challenger is candidate:
                continue

            if dominates(challenger, candidate):
                is_dominated = True
                break

        if not is_dominated:
            pareto_front.append(candidate)

    return pareto_front


def print_pareto_front(
    specialty_use_database: SpecialtyUseDatabase,
) -> None:
    pareto_front = get_pareto_front(specialty_use_database)

    if not pareto_front:
        print("No Pareto-optimal specialty/use combinations were found.")
        return

    specialty_width = max(len("Medical Specialty"), max(len(row["medical_specialty"]) for row in pareto_front))
    use_case_width = max(len("Use Case"), max(len(row["use_case"]) for row in pareto_front))
    count_width = max(len("Count"), max(len(str(row["count"])) for row in pareto_front))
    feasibility_width = len("Avg Feas")
    alignment_width = len("Avg Align")
    health_width = len("Avg Health")
    alternative_width = len("Avg Alt Eff")

    header = (
        f"{'Medical Specialty':<{specialty_width}} | "
        f"{'Use Case':<{use_case_width}} | "
        f"{'Count':>{count_width}} | "
        f"{'Avg Feas':>{feasibility_width}} | "
        f"{'Avg Align':>{alignment_width}} | "
        f"{'Avg Health':>{health_width}} | "
        f"{'Avg Alt Eff':>{alternative_width}}"
    )

    separator = (
        f"{'-' * specialty_width}-+-"
        f"{'-' * use_case_width}-+-"
        f"{'-' * count_width}-+-"
        f"{'-' * feasibility_width}-+-"
        f"{'-' * alignment_width}-+-"
        f"{'-' * health_width}-+-"
        f"{'-' * alternative_width}"
    )

    print("\nPareto Front:\n")
    print(header)
    print(separator)

    pareto_front_sorted = sorted(
        pareto_front,
        key=lambda row: (
            -row["average_feasibility"],
            -row["average_research_alignment"],
            -row["average_global_health_potential"],
            row["average_alternative_effectiveness"],
        ),
    )

    for row in pareto_front_sorted:
        print(
            f"{row['medical_specialty']:<{specialty_width}} | "
            f"{row['use_case']:<{use_case_width}} | "
            f"{row['count']:>{count_width}} | "
            f"{row['average_feasibility']:>{feasibility_width}.2f} | "
            f"{row['average_research_alignment']:>{alignment_width}.2f} | "
            f"{row['average_global_health_potential']:>{health_width}.2f} | "
            f"{row['average_alternative_effectiveness']:>{alternative_width}.2f}"
        )