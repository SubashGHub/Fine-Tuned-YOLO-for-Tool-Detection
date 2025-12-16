import os
import yaml

def save_train_setup(
    timestamp,
    model_path,
    data_yaml_path,
    hyp_yaml_path,
    data_yaml_content,
    hyp_yaml_content,
    notes,
    output_dir="train_logs"
):
    os.makedirs(output_dir, exist_ok=True)

    setup_info = {
        "timestamp": timestamp,
        "model_start_from": model_path,
        "data_yaml_path": data_yaml_path,
        "hyp_yaml_path": hyp_yaml_path,
        "epochs": 150,
        "imgsz": 960,
        "batch": 8,
        "optimizer": "AdamW",
        "freeze": 0,
        "lr0": hyp_yaml_content.get("lr0"),
        "data_yaml": data_yaml_content,
        "hyp_yaml": hyp_yaml_content,
        "notes": notes.strip(),
    }

    setup_file = f"{output_dir}/train_setup_{timestamp}.yaml"
    with open(setup_file, "w") as f:
        yaml.dump(setup_info, f, sort_keys=False)

    print(f"[INFO] Training setup saved -> {setup_file}")
    return setup_file
