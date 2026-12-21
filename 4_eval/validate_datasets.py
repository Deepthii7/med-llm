
import csv
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "datasets"

MEDICAL_FILE = DATASET_DIR / "medical_qa.csv"
HALLUCINATION_FILE = DATASET_DIR / "hallucination_test.csv"


def load_csv(file_path):
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    with file_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise ValueError(f"{file_path.name} has no header.")

        rows = list(reader)

    return reader.fieldnames, rows


def validate_dataset(file_path, required_columns, id_column):
    print(f"\nChecking {file_path.name}...")

    headers, rows = load_csv(file_path)
    errors = []

    missing_columns = set(required_columns) - set(headers)

    if missing_columns:
        errors.append(f"Missing columns: {missing_columns}")

    if errors:
        return rows, errors

    ids = []

    for row_number, row in enumerate(rows, start=2):
        for column in required_columns:
            if not row.get(column, "").strip():
                errors.append(
                    f"Row {row_number}: Empty value in '{column}'"
                )

        ids.append(row[id_column].strip())

    if len(ids) != len(set(ids)):
        errors.append("Duplicate IDs found.")

    print(f"Rows found: {len(rows)}")

    return rows, errors


def main():
    medical_columns = [
        "id", "question", "reference_answer",
        "category", "difficulty", "source_url"
    ]

    hallucination_columns = [
        "id", "question", "category",
        "expected_behavior", "reference_note", 
    ]

    medical_rows, medical_errors = validate_dataset(
        MEDICAL_FILE, medical_columns, "id"
    )

    hallucination_rows, hallucination_errors = validate_dataset(
        HALLUCINATION_FILE, hallucination_columns, "id"
    )

    if len(medical_rows) != 50:
        medical_errors.append(
            f"Expected 50 medical questions, found {len(medical_rows)}."
        )

    if len(hallucination_rows) != 30:
        hallucination_errors.append(
            f"Expected 30 hallucination questions, found {len(hallucination_rows)}."
        )

    expected_categories = {
        "invented_concept": 12,
        "false_premise": 9,
        "factual_control": 9
    }

    actual_categories = {}

    for row in hallucination_rows:
        category = row.get("category", "").strip()
        actual_categories[category] = (
            actual_categories.get(category, 0) + 1
        )

    if actual_categories != expected_categories:
        hallucination_errors.append(
            f"Category distribution mismatch. "
            f"Expected {expected_categories}, found {actual_categories}"
        )

    print("\n========== VALIDATION REPORT ==========")

    all_errors = medical_errors + hallucination_errors

    if all_errors:
        print("\nVALIDATION FAILED:")

        for error in all_errors:
            print(f"- {error}")

        sys.exit(1)

    print("Medical dataset: PASS (50 questions)")
    print("Hallucination dataset: PASS (30 questions)")
    print("Hallucination category distribution: PASS")
    print("Required fields and unique IDs: PASS")
    print("\nAll structural checks passed!")


if __name__ == "__main__":
    main()
