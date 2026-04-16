from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re


BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE_PATH = BASE_DIR / "viable_candidates.txt"
OUTPUT_FILE_PATH = BASE_DIR / "word_cards_output.txt"


@dataclass
class DeviceRecord:
    record_id: str
    product_name: str
    medical_specialty: str
    use_case: str
    feasibility: str
    alignment: str
    health: str
    alt_effectiveness: str
    distance: str
    ideal_score: str


def read_text_file(file_path: Path) -> str:
    return file_path.read_text(encoding="utf-8")


def extract_data_lines(file_text: str) -> list[str]:
    lines = file_text.splitlines()

    data_lines: list[str] = []
    for line in lines:
        stripped_line = line.rstrip()
        if not stripped_line:
            continue
        if stripped_line.startswith("---"):
            continue
        if "Product Name" in stripped_line and "Medical Specialty" in stripped_line:
            continue
        if re.match(r"^\s*\d+\s+\|", stripped_line):
            data_lines.append(stripped_line)

    return data_lines


def parse_data_line(data_line: str) -> DeviceRecord:
    columns = [column.strip() for column in data_line.split("|")]

    if len(columns) != 10:
        raise ValueError(
            f"Expected 10 columns after splitting by '|', but found {len(columns)}.\n"
            f"Problem line:\n{data_line}"
        )

    return DeviceRecord(
        record_id=columns[0],
        product_name=columns[1],
        medical_specialty=columns[2],
        use_case=columns[3],
        feasibility=columns[4],
        alignment=columns[5],
        health=columns[6],
        alt_effectiveness=columns[7],
        distance=columns[8],
        ideal_score=columns[9],
    )


def format_card(record: DeviceRecord, card_number: int) -> str:
    return (
        f'### Card {card_number} — {record.product_name}\n'
        f"Medical Specialty: {record.medical_specialty}\n"
        f"Use Case: {record.use_case.capitalize()}\n\n"
        f"Scores\n"
        f"- Feasibility: {record.feasibility}\n"
        f"- Research Alignment: {record.alignment}\n"
        f"- Global Health Impact: {record.health}\n"
        f"- Alt. Effectiveness: {record.alt_effectiveness}\n\n"
        f"Performance Metrics\n"
        f"- Distance: {record.distance}\n"
        f"- Ideal Score: {record.ideal_score}\n\n"
        f"Record ID: {record.record_id}\n"
    )


def build_output_text(records: list[DeviceRecord]) -> str:
    card_blocks: list[str] = [
        "MEDICAL DEVICE OPPORTUNITY CARDS",
        "",
    ]

    for card_number, record in enumerate(records, start=1):
        card_blocks.append(format_card(record, card_number))
        card_blocks.append("-" * 60)
        card_blocks.append("")

    return "\n".join(card_blocks).rstrip() + "\n"


def write_text_file(file_path: Path, content: str) -> None:
    file_path.write_text(content, encoding="utf-8")


def main() -> None:
    file_text = read_text_file(INPUT_FILE_PATH)
    data_lines = extract_data_lines(file_text)
    records = [parse_data_line(data_line) for data_line in data_lines]
    output_text = build_output_text(records)
    write_text_file(OUTPUT_FILE_PATH, output_text)

    print(f"Parsed {len(records)} records.")
    print(f"Wrote output to: {OUTPUT_FILE_PATH.resolve()}")


if __name__ == "__main__":
    main()