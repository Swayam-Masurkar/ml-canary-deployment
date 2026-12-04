
import csv
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = PROJECT_ROOT / "logs"
LOG_FILE = LOG_DIR / "rollback_history.csv"


class RollbackLogger:

    def __init__(self):
        LOG_DIR.mkdir(parents=True, exist_ok=True)

    def get_next_event_id(self):

        if not LOG_FILE.exists():
            return 1

        with open(LOG_FILE, "r", newline="") as file:
            records = list(csv.DictReader(file))

        if not records:
            return 1

        return int(records[-1]["event_id"]) + 1

    def log_rollback(
        self,
        drift_score,
        precision,
        recall,
        false_positive_rate,
        reasons,
        traffic_before,
        traffic_after
    ):

        event = {
            "event_id": self.get_next_event_id(),
            "timestamp": datetime.now().astimezone().isoformat(
                timespec="seconds"
            ),
            "decision": "ROLLBACK",
            "drift_score": drift_score,
            "precision": precision,
            "recall": recall,
            "false_positive_rate": false_positive_rate,
            "traffic_before": (
                f"Model A: {traffic_before['A']}%, "
                f"Model B: {traffic_before['B']}%"
            ),
            "traffic_after": (
                f"Model A: {traffic_after['A']}%, "
                f"Model B: {traffic_after['B']}%"
            ),
            "reason": "; ".join(reasons)
        }

        file_exists = LOG_FILE.exists()

        with open(LOG_FILE, "a", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=event.keys()
            )

            if not file_exists:
                writer.writeheader()

            writer.writerow(event)

        print("Rollback event logged successfully.")
        print("Event ID:", event["event_id"])
        print("Log file:", LOG_FILE)


if __name__ == "__main__":

    logger = RollbackLogger()

    logger.log_rollback(
        drift_score=0.20,
        precision=0.40,
        recall=0.60,
        false_positive_rate=0.03,
        reasons=[
            "Drift score exceeded",
            "Precision below limit",
            "Recall below limit",
            "False positive rate exceeded"
        ],
        traffic_before={
            "A": 90,
            "B": 10
        },
        traffic_after={
            "A": 100,
            "B": 0
        }
    )
