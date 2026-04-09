from __future__ import annotations

from typing import Any

from . import supabase_getter
from .data_access import AbstractDeviceDataSource
from .data_config import COLUMN_SELECTION, SUPABASE_TABLE_NAME, USE_SUPABASE


class SupabaseDeviceDataSource(AbstractDeviceDataSource):
    def get_datapoints_by_id(self, device_id: int) -> list[Any]:
        if not USE_SUPABASE:
            raise RuntimeError("Supabase access is disabled in configuration.")

        row = supabase_getter.get_row_by_id(
            table_name=SUPABASE_TABLE_NAME,
            row_id=device_id,
        )

        if row is None:
            raise ValueError(f"No row found for id={device_id}.")

        ordered_datapoints: list[Any] = []

        if COLUMN_SELECTION.include_id:
            ordered_datapoints.append(row["id"])

        if COLUMN_SELECTION.include_product_name:
            ordered_datapoints.append(row["product_name"])

        if COLUMN_SELECTION.include_medical_specialty:
            ordered_datapoints.append(row["medical_specialty"])

        if COLUMN_SELECTION.include_intended_use:
            ordered_datapoints.append(row["intended_use"])

        if COLUMN_SELECTION.include_fda_device_type:
            ordered_datapoints.append(row["fda_device_type"])

        if COLUMN_SELECTION.include_fda_class:
            ordered_datapoints.append(row["fda_class"])

        if COLUMN_SELECTION.include_global_yearly_revenue_average:
            ordered_datapoints.append(row["global_yearly_revenue_average"])

        if COLUMN_SELECTION.include_units_sold_average:
            ordered_datapoints.append(row["units_sold_average"])

        if COLUMN_SELECTION.include_fda_listings:
            ordered_datapoints.append(row["fda_listings"])

        if COLUMN_SELECTION.include_fda_clearances_approvals:
            ordered_datapoints.append(row["fda_clearances_approvals"])

        if COLUMN_SELECTION.include_hhi:
            ordered_datapoints.append(row["hhi"])

        if COLUMN_SELECTION.include_complexity:
            ordered_datapoints.append(row["complexity"])

        if COLUMN_SELECTION.include_feasibility:
            ordered_datapoints.append(row["feasibility"])

        if COLUMN_SELECTION.include_research_alignment:
            ordered_datapoints.append(row["research_alignment"])

        if COLUMN_SELECTION.include_global_health_potential:
            ordered_datapoints.append(row["global_health_potential"])

        if COLUMN_SELECTION.include_verified:
            ordered_datapoints.append(row["verified"])

        if COLUMN_SELECTION.include_price_average:
            ordered_datapoints.append(row["price_average"])

        if COLUMN_SELECTION.include_price_range:
            ordered_datapoints.append(row["price_range"])

        if COLUMN_SELECTION.include_units_sold_range:
            ordered_datapoints.append(row["units_sold_range"])

        if COLUMN_SELECTION.include_global_yearly_revenue_range:
            ordered_datapoints.append(row["global_yearly_revenue_range"])

        if COLUMN_SELECTION.include_fda_regulation_number:
            ordered_datapoints.append(row["fda_regulation_number"])

        if COLUMN_SELECTION.include_verifier_initials:
            ordered_datapoints.append(row["verifier_initials"])

        if COLUMN_SELECTION.include_device_purpose:
            ordered_datapoints.append(row["device_purpose"])

        if COLUMN_SELECTION.include_low_resource_alternative:
            ordered_datapoints.append(row["low_resource_alternative"])

        if COLUMN_SELECTION.include_alternative_effectiveness:
            ordered_datapoints.append(row["alternative_effectiveness"])

        return ordered_datapoints