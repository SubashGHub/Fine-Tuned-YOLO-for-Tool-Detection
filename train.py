import yaml
from ultralytics import YOLO
from utils.logger import DualLogger
from utils.metadata import save_train_setup

# -------------------------
# Paths
# -------------------------
MODEL_PATH = "models/best.pt"
DATA_YAML = "configs/data.yaml"
HYP_YAML = "configs/hyp.yaml"

# -------------------------
# Logger
# -------------------------
logger = DualLogger()
log_file = logger.start()
timestamp = logger.timestamp

# -------------------------
# Load YAMLs
# -------------------------
with open(DATA_YAML, "r") as f:
    data_yaml = yaml.safe_load(f)

with open(HYP_YAML, "r") as f:
    hyp_yaml = yaml.safe_load(f)

# -------------------------
# Save Training Metadata
# -------------------------
setup_file = save_train_setup(
    timestamp=timestamp,
    model_path=MODEL_PATH,
    data_yaml_path=DATA_YAML,
    hyp_yaml_path=HYP_YAML,
    data_yaml_content=data_yaml,
    hyp_yaml_content=hyp_yaml,
    notes="""
    Continuing YOLO11m fine-tuning from previous best.pt.
    Added 3 new tool classes:
    - Wrench 6mm
    - Wrench 7mm
    - Wrench 8mm
    Hyperparameters tuned for lighting variation and fine-grained geometry.
    Expect improved mAP for subtle tool differences.
    """
)

# -------------------------
# Train
# -------------------------
model = YOLO(MODEL_PATH)

results = model.train(
    data=DATA_YAML,
    **hyp_yaml,
    epochs=80,
    imgsz=960,
    patience=20,
    optimizer='AdamW',
    batch=8,
    freeze=0,
    workers=2,
    verbose=True,
    val=True,
    save=True,
    pretrained=True,
    # save_period = 5,
    device=0,  # Use GPU in Colab
    project="train_model/train",
    name=f"yolo11m_v5_{timestamp}",
    plots=True,
)

print("[INFO] Training complete ✅")

# -------------------------
# Save Metrics
# -------------------------
try:
    metrics = results.results_dict

    with open(setup_file, "r") as f:
        setup_data = yaml.safe_load(f)

    setup_data["results"] = {
        "mAP50": metrics.get("metrics/mAP50(B)"),
        "mAP50-95": metrics.get("metrics/mAP50-95(B)"),
        "precision": metrics.get("metrics/precision(B)"),
        "recall": metrics.get("metrics/recall(B)")
    }

    with open(setup_file, "w") as f:
        yaml.dump(setup_data, f, sort_keys=False)

    print("[INFO] Metrics appended to setup YAML")

except Exception as e:
    print(f"[WARNING] Failed to log metrics: {e}")
