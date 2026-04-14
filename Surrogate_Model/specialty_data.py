from __future__ import annotations

from dataclasses import dataclass, field

from data_utilities.data_config import include_only
from data_utilities.data_source_factory import create_device_data_source


NUM_DEVICES = 2206

DATASOURCE_ORDER = [
    "medical_specialty",
    "intended_use",
    "feasibility",
    "research_alignment",
    "global_health_potential",
    "alternative_effectiveness",
]


@dataclass
class DeviceScoreEntry:
    device_id: int
    feasibility: float
    research_alignment: float
    global_health_potential: float
    alternative_effectiveness: float


@dataclass
class UseCaseBucket:
    name: str
    entries: list[DeviceScoreEntry] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.entries)

    @property
    def average_feasibility(self) -> float:
        if not self.entries:
            return 0.0
        return sum(entry.feasibility for entry in self.entries) / len(self.entries)

    @property
    def average_research_alignment(self) -> float:
        if not self.entries:
            return 0.0
        return sum(entry.research_alignment for entry in self.entries) / len(self.entries)

    @property
    def average_global_health_potential(self) -> float:
        if not self.entries:
            return 0.0
        return sum(entry.global_health_potential for entry in self.entries) / len(self.entries)

    @property
    def average_alternative_effectiveness(self) -> float:
        if not self.entries:
            return 0.0
        return sum(entry.alternative_effectiveness for entry in self.entries) / len(self.entries)


@dataclass
class MedicalSpecialtyBucket:
    name: str
    use_cases: dict[str, UseCaseBucket] = field(default_factory=dict)

    def add_entry(self, use_case_name: str, entry: DeviceScoreEntry) -> None:
        if use_case_name not in self.use_cases:
            self.use_cases[use_case_name] = UseCaseBucket(name=use_case_name)

        self.use_cases[use_case_name].entries.append(entry)


@dataclass
class SpecialtyUseDatabase:
    num_devices: int = NUM_DEVICES
    specialties: dict[str, MedicalSpecialtyBucket] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._populate()

    def _populate(self) -> None:
        include_only(*DATASOURCE_ORDER)
        data_source = create_device_data_source()

        for device_id in range(1, self.num_devices + 1):
            try:
                row = data_source.get_datapoints_by_id(device_id)
            except ValueError:
                continue

            medical_specialty = str(row["medical_specialty"]).strip()
            intended_use = str(row["intended_use"]).strip()

            if not medical_specialty or not intended_use:
                continue

            entry = DeviceScoreEntry(
                device_id=device_id,
                feasibility=float(row["feasibility"]),
                research_alignment=float(row["research_alignment"]),
                global_health_potential=float(row["global_health_potential"]),
                alternative_effectiveness=float(row["alternative_effectiveness"]),
            )

            if medical_specialty not in self.specialties:
                self.specialties[medical_specialty] = MedicalSpecialtyBucket(
                    name=medical_specialty
                )

            self.specialties[medical_specialty].add_entry(
                use_case_name=intended_use,
                entry=entry,
            )

    def print_hierarchy(self) -> None:
        for specialty_name in sorted(self.specialties):
            specialty_bucket = self.specialties[specialty_name]
            print(specialty_bucket.name)

            for use_case_name in sorted(specialty_bucket.use_cases):
                use_case_bucket = specialty_bucket.use_cases[use_case_name]
                print(f"  |_ {use_case_bucket.name} ({use_case_bucket.count})")

    def print_combination_grid(self) -> None:
        rows: list[tuple[str, str, int, float, float, float, float]] = []

        for specialty_name in sorted(self.specialties):
            specialty_bucket = self.specialties[specialty_name]

            for use_case_name in sorted(specialty_bucket.use_cases):
                use_case_bucket = specialty_bucket.use_cases[use_case_name]

                if use_case_bucket.count > 0:
                    rows.append(
                        (
                            specialty_name,
                            use_case_name,
                            use_case_bucket.count,
                            use_case_bucket.average_feasibility,
                            use_case_bucket.average_research_alignment,
                            use_case_bucket.average_global_health_potential,
                            use_case_bucket.average_alternative_effectiveness,
                        )
                    )

        if not rows:
            print("No specialty/use combinations with entries were found.")
            return

        specialty_width = max(len("Medical Specialty"), max(len(row[0]) for row in rows))
        use_case_width = max(len("Use Case"), max(len(row[1]) for row in rows))
        count_width = max(len("Count"), max(len(str(row[2])) for row in rows))
        feasibility_width = len("Avg Feas")
        alignment_width = len("Avg Align")
        health_width = len("Avg Health")
        alternative_width = len("Avg Alt Eff")

        header = (
            f"{'Medical Specialty':<{specialty_width}} | "
            f"{'Use Case':<{use_case_width}} | "
            f"{'Count':>{count_width}} | "
            f"{'Avg Feas':>{feasibility_width}} | "
            f"{'Avg Align':>{alignment_width}} | "
            f"{'Avg Health':>{health_width}} | "
            f"{'Avg Alt Eff':>{alternative_width}}"
        )

        separator = (
            f"{'-' * specialty_width}-+-"
            f"{'-' * use_case_width}-+-"
            f"{'-' * count_width}-+-"
            f"{'-' * feasibility_width}-+-"
            f"{'-' * alignment_width}-+-"
            f"{'-' * health_width}-+-"
            f"{'-' * alternative_width}"
        )

        print(header)
        print(separator)

        for (
            specialty_name,
            use_case_name,
            count,
            avg_feasibility,
            avg_alignment,
            avg_health,
            avg_alternative,
        ) in rows:
            print(
                f"{specialty_name:<{specialty_width}} | "
                f"{use_case_name:<{use_case_width}} | "
                f"{count:>{count_width}} | "
                f"{avg_feasibility:>{feasibility_width}.2f} | "
                f"{avg_alignment:>{alignment_width}.2f} | "
                f"{avg_health:>{health_width}.2f} | "
                f"{avg_alternative:>{alternative_width}.2f}"
            )