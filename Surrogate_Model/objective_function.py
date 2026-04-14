from __future__ import annotations

from dataclasses import dataclass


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


def dominates(a: DeviceObjectivePoint, b: DeviceObjectivePoint) -> bool:
    """
    Pareto dominance for this problem.

    Maximize:
        - feasibility
        - research_alignment
        - global_health_potential

    Minimize:
        - alternative_effectiveness
    """
    not_worse_in_all = (
        a.feasibility >= b.feasibility
        and a.research_alignment >= b.research_alignment
        and a.global_health_potential >= b.global_health_potential
        and a.alternative_effectiveness <= b.alternative_effectiveness
    )

    strictly_better_in_one = (
        a.feasibility > b.feasibility
        or a.research_alignment > b.research_alignment
        or a.global_health_potential > b.global_health_potential
        or a.alternative_effectiveness < b.alternative_effectiveness
    )

    return not_worse_in_all and strictly_better_in_one