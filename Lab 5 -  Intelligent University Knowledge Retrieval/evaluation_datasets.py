import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EvaluationDataset:
    dataset_id: str
    filename: str
    path: Path


def save_evaluation_dataset(
    directory: Path,
    filename: str,
    content: bytes,
) -> EvaluationDataset:
    display_name = Path(filename).name
    if not display_name or Path(display_name).suffix.casefold() != ".csv":
        raise ValueError("Evaluation datasets must be CSV files.")

    directory.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    digest.update(display_name.encode("utf-8"))
    digest.update(b"\0")
    digest.update(content)
    dataset_id = digest.hexdigest()
    csv_path = directory / f"{dataset_id}.csv"
    metadata_path = directory / f"{dataset_id}.json"

    if not csv_path.exists():
        csv_path.write_bytes(content)
    if not metadata_path.exists():
        metadata_path.write_text(
            json.dumps({"filename": display_name}),
            encoding="utf-8",
        )

    return EvaluationDataset(dataset_id, display_name, csv_path)


def load_evaluation_datasets(directory: Path) -> list[EvaluationDataset]:
    if not directory.exists():
        return []

    datasets = []
    for csv_path in directory.glob("*.csv"):
        dataset_id = csv_path.stem
        if not re.fullmatch(r"[a-f0-9]{64}", dataset_id):
            raise ValueError(f"Unexpected evaluation dataset file: {csv_path.name}")

        metadata_path = directory / f"{dataset_id}.json"
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            filename = metadata.get("filename") if isinstance(metadata, dict) else None
            if (
                not isinstance(filename, str)
                or not filename
                or Path(filename).name != filename
                or Path(filename).suffix.casefold() != ".csv"
            ):
                raise ValueError(f"Invalid metadata for evaluation dataset: {csv_path.name}")
        else:
            filename = csv_path.name

        datasets.append(EvaluationDataset(dataset_id, filename, csv_path))

    return sorted(datasets, key=lambda dataset: (dataset.filename.casefold(), dataset.dataset_id))


def delete_evaluation_dataset(directory: Path, dataset_id: str) -> None:
    if not re.fullmatch(r"[a-f0-9]{64}", dataset_id):
        raise ValueError("Invalid evaluation dataset identifier.")

    csv_path = directory / f"{dataset_id}.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Evaluation dataset not found: {dataset_id}")

    csv_path.unlink()
    metadata_path = directory / f"{dataset_id}.json"
    if metadata_path.exists():
        metadata_path.unlink()
