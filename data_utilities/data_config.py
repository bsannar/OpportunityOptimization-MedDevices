from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


USE_SUPABASE = True
SUPABASE_TABLE_NAME = "MedicalDeviceSurvey"
LOCAL_CSV_PATH = Path("data") / "MedicalDeviceSurvey.csv"


@dataclass(frozen=True)
class ColumnSelection:
    include_id: bool = True
    include_product_name: bool = True
    include_medical_specialty: bool = True
    include_intended_use: bool = True
    include_fda_device_type: bool = True
    include_fda_class: bool = True
    include_global_yearly_revenue_average: bool = True
    include_units_sold_average: bool = True
    include_fda_listings: bool = True
    include_fda_clearances_approvals: bool = True
    include_hhi: bool = True
    include_complexity: bool = True
    include_feasibility: bool = True
    include_research_alignment: bool = True
    include_global_health_potential: bool = True
    include_verified: bool = True
    include_price_average: bool = True
    include_price_range: bool = True
    include_units_sold_range: bool = True
    include_global_yearly_revenue_range: bool = True
    include_fda_regulation_number: bool = True
    include_verifier_initials: bool = True
    include_device_purpose: bool = True
    include_low_resource_alternative: bool = True
    include_alternative_effectiveness: bool = True


COLUMN_SELECTION = ColumnSelection()