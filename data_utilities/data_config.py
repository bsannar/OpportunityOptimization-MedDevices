from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


USE_SUPABASE = False
SUPABASE_TABLE_NAME = "MedicalDeviceSurvey"
LOCAL_CSV_PATH = Path("data") / "MedicalDeviceSurvey.csv"


@dataclass
class ColumnSelection:
    include_id: bool = False
    include_product_name: bool = False
    include_medical_specialty: bool = False
    include_intended_use: bool = False
    include_fda_device_type: bool = False
    include_fda_class: bool = True
    include_global_yearly_revenue_average: bool = False
    include_units_sold_average: bool = False
    include_fda_listings: bool = True
    include_fda_clearances_approvals: bool = True
    include_hhi: bool = False
    include_complexity: bool = True
    include_feasibility: bool = True
    include_research_alignment: bool = True
    include_global_health_potential: bool = True
    include_verified: bool = False
    include_price_average: bool = True
    include_price_range: bool = False
    include_units_sold_range: bool = False
    include_global_yearly_revenue_range: bool = False
    include_fda_regulation_number: bool = False
    include_verifier_initials: bool = False
    include_device_purpose: bool = False
    include_low_resource_alternative: bool = False
    include_alternative_effectiveness: bool = True


COLUMN_SELECTION = ColumnSelection()


def enable_all_columns() -> None:
    for field_name in COLUMN_SELECTION.__dataclass_fields__:
        setattr(COLUMN_SELECTION, field_name, True)


def disable_all_columns() -> None:
    for field_name in COLUMN_SELECTION.__dataclass_fields__:
        setattr(COLUMN_SELECTION, field_name, False)


def set_column(column_name: str, include: bool) -> None:
    attribute_name = f"include_{column_name}"

    if not hasattr(COLUMN_SELECTION, attribute_name):
        raise ValueError(f"Unknown column: {column_name}")

    setattr(COLUMN_SELECTION, attribute_name, include)


def include_only(*column_names: str) -> None:
    disable_all_columns()

    for column_name in column_names:
        set_column(column_name, True)


def include_columns(*column_names: str) -> None:
    for column_name in column_names:
        set_column(column_name, True)


def exclude_columns(*column_names: str) -> None:
    for column_name in column_names:
        set_column(column_name, False)


def reset_column_selection() -> None:
    global COLUMN_SELECTION
    COLUMN_SELECTION = ColumnSelection()


def get_selected_column_names() -> list[str]:
    selected_columns: list[str] = []

    for field_name in COLUMN_SELECTION.__dataclass_fields__:
        if not getattr(COLUMN_SELECTION, field_name):
            continue

        if not field_name.startswith("include_"):
            continue

        column_name = field_name.removeprefix("include_")
        selected_columns.append(column_name)

    return selected_columns