import csv
import shutil
import datetime
from pathlib import Path
from typing import Any, Dict, List


class TrainingLogger:
    """记录训练日志到 CSV。"""

    def __init__(self, log_path: Path, log_metrics: List[str]):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_metrics = log_metrics
        self.rows: List[Dict[str, Any]] = []

        if not self.log_path.exists():
            self._write_header()
        else:
            with self.log_path.open("r", encoding="utf-8", newline="") as handle:
                header = next(csv.reader(handle), [])
            if header != ["epoch"] + self.log_metrics:
                raise ValueError("Existing CSV header differs from this protocol; use a new case_name")

    def _write_header(self) -> None:
        fieldnames = ["epoch"] + self.log_metrics
        with open(self.log_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

    def log(self, epoch: int, metrics: Dict[str, Any]) -> None:
        history = self.get_history()
        if history and epoch <= int(history[-1]["epoch"]):
            raise ValueError("Epoch would repeat or move backwards in the existing log; use a new case_name")
        row = {"epoch": epoch}
        for key in self.log_metrics:
            row[key] = metrics.get(key, "")

        self.rows.append(row)

        fieldnames = ["epoch"] + self.log_metrics
        with open(self.log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writerow(row)

    def get_history(self) -> List[Dict[str, Any]]:
        if self.log_path.exists():
            with open(self.log_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                return list(reader)
        return self.rows

    def reconcile_checkpoint(self, epoch: int, metrics: Dict[str, Any] = None) -> None:
        """The restored weights define committed history; preserve discarded rows."""
        history = self.get_history()
        committed = [row for row in history if int(row["epoch"]) <= epoch]
        if len(committed) != len(history):
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            backup = self.log_path.with_name(self.log_path.name + ".pre_resume_" + stamp + ".bak")
            shutil.copy2(self.log_path, backup)
            temporary = self.log_path.with_suffix(self.log_path.suffix + ".tmp")
            with temporary.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["epoch"] + self.log_metrics)
                writer.writeheader()
                writer.writerows(committed)
            temporary.replace(self.log_path)
        if metrics is not None and (not committed or int(committed[-1]["epoch"]) < epoch):
            self.log(epoch, metrics)
