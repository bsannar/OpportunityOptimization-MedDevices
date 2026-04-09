from __future__ import annotations

PRICE_LOWER_FULL = 10.0
PRICE_UPPER_ZERO = 500.0

FEASIBILITY_LOWER_ZERO = 1.0
FEASIBILITY_UPPER_FULL = 5.0

RESEARCH_ALIGNMENT_LOWER_ZERO = 1.0
RESEARCH_ALIGNMENT_UPPER_FULL = 8.0

GLOBAL_HEALTH_POTENTIAL_LOWER_ZERO = 1.0
GLOBAL_HEALTH_POTENTIAL_UPPER_FULL = 5.0

COMPOSITE_WEIGHTS = {
    "price_average": 0.30,
    "feasibility": 0.25,
    "research_alignment": 0.20,
    "global_health_potential": 0.25,
}

EXECUTION_WEIGHTS = {
    "price_average": 0.40,
    "feasibility": 0.60,
}

MISSION_WEIGHTS = {
    "research_alignment": 0.40,
    "global_health_potential": 0.60,
}

INPUT_FILENAME = "simulated_data.csv"
OUTPUT_FILENAME = "scored_simulated_data.csv"
OUTPUT_FIGURE_FILENAME = "pareto_front.png"
