import sys
import os
from datetime import datetime

class DualLogger:
    def __init__(self, log_dir="train_logs"):
        os.makedirs(log_dir, exist_ok=True)
        self.timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.log_path = f"{log_dir}/train_log_{self.timestamp}.txt"

        self.terminal = sys.__stdout__
        self.log = open(self.log_path, "w", buffering=1)

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def start(self):
        sys.stdout = self
        sys.stderr = self
        print(f"[INFO] Logging started -> {self.log_path}")
        return self.log_path
