from __future__ import annotations

from Surrogate_Model.specialty_data import SpecialtyUseDatabase
from Surrogate_Model.specialty_heatmaps import plot_specialty_use_heatmap
from Surrogate_Model.specialty_pareto import print_pareto_front


def main() -> None:
    specialty_use_database = SpecialtyUseDatabase()

    print("\nHierarchy:\n")
    specialty_use_database.print_hierarchy()

    print("\nCombination Grid:\n")
    specialty_use_database.print_combination_grid()

    if True:
        plot_specialty_use_heatmap(
            specialty_use_database=specialty_use_database,
            metric_name="average_feasibility",
            title="Average Feasibility",
        )

        plot_specialty_use_heatmap(
            specialty_use_database=specialty_use_database,
            metric_name="average_alternative_effectiveness",
            title="Average Alternative Effectiveness",
        )

        plot_specialty_use_heatmap(
            specialty_use_database=specialty_use_database,
            metric_name="average_research_alignment",
            title="Average Research Alignment",
        )

        plot_specialty_use_heatmap(
            specialty_use_database=specialty_use_database,
            metric_name="average_global_health_potential",
            title="Average Global Health Potential",
        )

    if True:
        print_pareto_front(specialty_use_database)


if __name__ == "__main__":
    main()