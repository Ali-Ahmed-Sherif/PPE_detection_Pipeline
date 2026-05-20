from pathlib import Path
import fiftyone as fo

ROOT = Path(__file__).resolve().parent
print(f"Root directory: {ROOT}")
TRAIN_DIR = ROOT / "data"

DATASET_NAME = "ppe_train_inspection"


if fo.dataset_exists(DATASET_NAME):
    fo.delete_dataset(DATASET_NAME)

dataset = fo.Dataset.from_dir(
    dataset_type=fo.types.COCODetectionDataset,
    data_path=str(TRAIN_DIR / "images"),
    labels_path=str(TRAIN_DIR / "_annotations.fixed.coco.json"),
    name=DATASET_NAME,
)

dataset.compute_metadata()

print(dataset)

detection_fields = []

for field_name, field in dataset.get_field_schema().items():
    if "Detections" in str(field):
        detection_fields.append(field_name)

print("\nDetected detection fields:")
print(detection_fields)

if not detection_fields:
    raise RuntimeError("No detection label field found.")

label_field = detection_fields[0]

print("\nUsing label field:", label_field)

print("\nClass counts:")
print(dataset.count_values(f"{label_field}.detections.label"))

session = fo.launch_app(dataset, port=5152, auto=False)
print("\nOpen FiftyOne here: http://localhost:5152")
session.wait()