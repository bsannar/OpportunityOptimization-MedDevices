from __future__ import annotations

from typing import Any

from . import supabase_getter
from .data_access import AbstractDeviceDataSource
from .data_config import SUPABASE_TABLE_NAME, USE_SUPABASE, get_selected_column_names


class SupabaseDeviceDataSource(AbstractDeviceDataSource):
    def get_datapoints_by_id(self, device_id: int) -> dict[str, Any]:
        if not USE_SUPABASE:
            raise RuntimeError("Supabase access is disabled in configuration.")

        selected_columns = get_selected_column_names()
        selected_columns_csv = ",".join(selected_columns)

        row = supabase_getter.get_row_by_id(
            table_name=SUPABASE_TABLE_NAME,
            row_id=device_id,
            selected_columns=selected_columns_csv,
        )

        if row is None:
            raise ValueError(f"No row found for id={device_id}.")

        return {column_name: row[column_name] for column_name in selected_columns}