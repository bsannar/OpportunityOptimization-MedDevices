from __future__ import annotations

from .csv_data_source import CsvDeviceDataSource
from .data_access import AbstractDeviceDataSource
from .data_config import USE_SUPABASE
from .supabase_data_source import SupabaseDeviceDataSource


def create_device_data_source() -> AbstractDeviceDataSource:
    if USE_SUPABASE:
        return SupabaseDeviceDataSource()

    return CsvDeviceDataSource()