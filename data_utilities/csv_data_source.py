from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .data_access import AbstractDeviceDataSource
from .data_config import LOCAL_CSV_PATH, get_selected_column_names


class CsvDeviceDataSource(AbstractDeviceDataSource):
    def __init__(self, csv_path: Path | None = None) -> None:
        self.csv_path = csv_path if csv_path is not None else LOCAL_CSV_PATH

    def get_datapoints_by_id(self, device_id: int) -> dict[str, Any]:
        row = self._get_row_by_id(device_id)

        if row is None:
            raise ValueError(f"No row found for id={device_id} in {self.csv_path}.")

        selected_columns = get_selected_column_names()
        parsed_row: dict[str, Any] = {}

        for column_name in selected_columns:
            parsed_row[column_name] = self._parse_column_value(row, column_name)

        return parsed_row

    def _get_row_by_id(self, device_id: int) -> dict[str, str] | None:
        with self.csv_path.open(mode="r", encoding="utf-8-sig", newline="") as csv_file:
            csv_reader = csv.DictReader(csv_file)

            for row in csv_reader:
                row_id = self._parse_int(row["id"])
                if row_id == device_id:
                    return row

        return None

    def _parse_column_value(self, row: dict[str, str], column_name: str) -> Any:
        if column_name == "id":
            return self._parse_int(row["id"])

        if column_name in {
            "product_name",
            "medical_specialty",
            "intended_use",
            "fda_device_type",
            "fda_regulation_number",
            "verifier_initials",
            "device_purpose",
            "low_resource_alternative",
        }:
            return row[column_name]

        if column_name in {
            "fda_class",
            "global_yearly_revenue_average",
            "units_sold_average",
            "fda_listings",
            "fda_clearances_approvals",
            "hhi",
            "complexity",
            "feasibility",
            "research_alignment",
            "global_health_potential",
            "price_average",
            "alternative_effectiveness",
        }:
            return self._parse_int(row[column_name])

        if column_name == "verified":
            return self._parse_bool(row["verified"])

        if column_name in {
            "price_range",
            "units_sold_range",
            "global_yearly_revenue_range",
        }:
            return self._parse_json_value(row[column_name])

        raise ValueError(f"Unsupported column requested: {column_name}")

    @staticmethod
    def _parse_int(value: str) -> int:
        return int(value)

    @staticmethod
    def _parse_bool(value: str) -> bool:
        normalized_value = value.strip().lower()
        return normalized_value == "true"

    @staticmethod
    def _parse_json_value(value: str) -> Any:
        stripped_value = value.strip()

        if not stripped_value:
            return None

        return json.loads(stripped_value)