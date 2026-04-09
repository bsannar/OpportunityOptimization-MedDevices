from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .data_access import AbstractDeviceDataSource
from .data_config import COLUMN_SELECTION, LOCAL_CSV_PATH


class CsvDeviceDataSource(AbstractDeviceDataSource):
    def __init__(self, csv_path: Path | None = None) -> None:
        self.csv_path = csv_path if csv_path is not None else LOCAL_CSV_PATH

    def get_datapoints_by_id(self, device_id: int) -> list[Any]:
        row = self._get_row_by_id(device_id)

        if row is None:
            raise ValueError(f"No row found for id={device_id} in {self.csv_path}.")

        ordered_datapoints: list[Any] = []

        if COLUMN_SELECTION.include_id:
            ordered_datapoints.append(self._parse_int(row["id"]))

        if COLUMN_SELECTION.include_product_name:
            ordered_datapoints.append(row["product_name"])

        if COLUMN_SELECTION.include_medical_specialty:
            ordered_datapoints.append(row["medical_specialty"])

        if COLUMN_SELECTION.include_intended_use:
            ordered_datapoints.append(row["intended_use"])

        if COLUMN_SELECTION.include_fda_device_type:
            ordered_datapoints.append(row["fda_device_type"])

        if COLUMN_SELECTION.include_fda_class:
            ordered_datapoints.append(self._parse_int(row["fda_class"]))

        if COLUMN_SELECTION.include_global_yearly_revenue_average:
            ordered_datapoints.append(self._parse_int(row["global_yearly_revenue_average"]))

        if COLUMN_SELECTION.include_units_sold_average:
            ordered_datapoints.append(self._parse_int(row["units_sold_average"]))

        if COLUMN_SELECTION.include_fda_listings:
            ordered_datapoints.append(self._parse_int(row["fda_listings"]))

        if COLUMN_SELECTION.include_fda_clearances_approvals:
            ordered_datapoints.append(self._parse_int(row["fda_clearances_approvals"]))

        if COLUMN_SELECTION.include_hhi:
            ordered_datapoints.append(self._parse_int(row["hhi"]))

        if COLUMN_SELECTION.include_complexity:
            ordered_datapoints.append(self._parse_int(row["complexity"]))

        if COLUMN_SELECTION.include_feasibility:
            ordered_datapoints.append(self._parse_int(row["feasibility"]))

        if COLUMN_SELECTION.include_research_alignment:
            ordered_datapoints.append(self._parse_int(row["research_alignment"]))

        if COLUMN_SELECTION.include_global_health_potential:
            ordered_datapoints.append(self._parse_int(row["global_health_potential"]))

        if COLUMN_SELECTION.include_verified:
            ordered_datapoints.append(self._parse_bool(row["verified"]))

        if COLUMN_SELECTION.include_price_average:
            ordered_datapoints.append(self._parse_int(row["price_average"]))

        if COLUMN_SELECTION.include_price_range:
            ordered_datapoints.append(self._parse_json_value(row["price_range"]))

        if COLUMN_SELECTION.include_units_sold_range:
            ordered_datapoints.append(self._parse_json_value(row["units_sold_range"]))

        if COLUMN_SELECTION.include_global_yearly_revenue_range:
            ordered_datapoints.append(self._parse_json_value(row["global_yearly_revenue_range"]))

        if COLUMN_SELECTION.include_fda_regulation_number:
            ordered_datapoints.append(row["fda_regulation_number"])

        if COLUMN_SELECTION.include_verifier_initials:
            ordered_datapoints.append(row["verifier_initials"])

        if COLUMN_SELECTION.include_device_purpose:
            ordered_datapoints.append(row["device_purpose"])

        if COLUMN_SELECTION.include_low_resource_alternative:
            ordered_datapoints.append(row["low_resource_alternative"])

        if COLUMN_SELECTION.include_alternative_effectiveness:
            ordered_datapoints.append(self._parse_int(row["alternative_effectiveness"]))

        return ordered_datapoints

    def _get_row_by_id(self, device_id: int) -> dict[str, str] | None:
        with self.csv_path.open(mode="r", encoding="utf-8-sig", newline="") as csv_file:
            csv_reader = csv.DictReader(csv_file)

            for row in csv_reader:
                row_id = self._parse_int(row["id"])
                if row_id == device_id:
                    return row

        return None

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