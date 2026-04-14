from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class AbstractDeviceDataSource(ABC):
    @abstractmethod
    def get_datapoints_by_id(self, device_id: int) -> dict[str, Any]:
        raise NotImplementedError