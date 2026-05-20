import os
import json
import cv2
import random
import numpy as np

# Set a random seed so your results are reproducible every time you run it
random.seed(42)

# Configuration Paths
JSON_PATH = os.path.join("data", "_annotations2.coco.json")
IMAGE_DIR = os.path.join("data", "images")

AUG_IMG_DIR = os.path.join("data", "augmented_dataset", "images")
AUG_LBL_DIR = os.path.join("data", "augmented_dataset", "labels")
os.makedirs(AUG_IMG_DIR, exist_ok=True)
os.makedirs(AUG_LBL_DIR, exist_ok=True)

# Correct Class Mapping: 2=Helmet, 3=Person
HELMET_ID = 2
PERSON_ID = 3

with open(JSON_PATH, 'r') as f:
    coco_data = json.load(f)

# Group annotations by image_id
img_annotations = {}
for ann in coco_data['annotations']:
    img_id = ann['image_id']
    img_annotations.setdefault(img_id, []).append(ann)

# Step 1: Find ALL images that qualify (have both person and helmet)
qualifying_images = []
for img_meta in coco_data['images']:
    img_id = img_meta['id']
    anns = img_annotations.get(img_id, [])
    cat_ids = [ann['category_id'] for ann in anns]
    
    if HELMET_ID in cat_ids and PERSON_ID in cat_ids:
        qualifying_images.append(img_meta)

total_qualifying = len(qualifying_images)
# Step 2: Calculate 25% of that pool
target_sample_size = int(total_qualifying * 0.25)

print(f"📊 Total images matching criteria: {total_qualifying}")
print(f"🎲 Randomly selecting exactly 25% ({target_sample_size} images) to process...")

# Step 3: Randomly pick 25% of the images
sampled_images = random.sample(qualifying_images, target_sample_size)

# Step 4: Run the padded cropping zoom ONLY on the sampled quarter
processed_count = 0

for img_meta in sampled_images:
    img_id = img_meta['id']
    file_name = img_meta['file_name']
    img_path = os.path.join(IMAGE_DIR, file_name)
    
    if not os.path.exists(img_path):
        continue
        
    img = cv2.imread(img_path)
    if img is None:
        continue
    h_img, w_img, _ = img.shape
    anns = img_annotations.get(img_id, [])
    
    for idx, ann in enumerate(anns):
        if ann['category_id'] != HELMET_ID:
            continue
            
        # 🌟 FIX: Force data type casting to float to stop the TypeError
        try:
            bx = float(ann['bbox'][0])
            by = float(ann['bbox'][1])
            bw = float(ann['bbox'][2])
            bh = float(ann['bbox'][3])
        except (ValueError, TypeError):
            continue  # Skip if coordinates are completely corrupt
        
        # 3x spatial padding window to retain body/vest context
        padding_w = bw * 1.0 
        padding_h = bh * 1.5
        
        x1 = max(0, int(bx - padding_w))
        y1 = max(0, int(by - padding_h))
        x2 = min(w_img, int(bx + bw + padding_w))
        y2 = min(h_img, int(by + bh + padding_h))
        
        crop_w = x2 - x1
        crop_h = y2 - y1
        
        if crop_w < 50 or crop_h < 50:
            continue
            
        cropped_img = img[y1:y2, x1:x2]
        new_yolo_labels = []
        
        for check_ann in anns:
            try:
                cx = float(check_ann['bbox'][0])
                cy = float(check_ann['bbox'][1])
                cw = float(check_ann['bbox'][2])
                ch = float(check_ann['bbox'][3])
            except (ValueError, TypeError):
                continue
            
            ix1 = max(x1, cx)
            iy1 = max(y1, cy)
            ix2 = min(x2, cx + cw)
            iy2 = min(y2, cy + ch)
            
            iw = ix2 - ix1
            ih = iy2 - iy1
            
            if iw > 5 and ih > 5:
                new_cx = ix1 - x1
                new_cy = iy1 - y1
                
                yolo_x_center = (new_cx + (iw / 2.0)) / crop_w
                yolo_y_center = (new_cy + (ih / 2.0)) / crop_h
                yolo_width = iw / crop_w
                yolo_height = ih / crop_h
                
                # Mapping to your clean 4 classes (0: Helmet, 1: Person, 2: Vest, 3: Boots)
                class_mapping = {2: 0, 3: 1, 4: 2, 1: 3}
                yolo_class = class_mapping.get(check_ann['category_id'], None)
                
                if yolo_class is not None:
                    new_yolo_labels.append(f"{yolo_class} {yolo_x_center:.6f} {yolo_y_center:.6f} {yolo_width:.6f} {yolo_height:.6f}")
        
        if new_yolo_labels:
            base_name = os.path.splitext(file_name)[0]
            new_name = f"aug_quarter_{base_name}_crop_{idx}"
            
            cv2.imwrite(os.path.join(AUG_IMG_DIR, f"{new_name}.jpg"), cropped_img)
            with open(os.path.join(AUG_LBL_DIR, f"{new_name}.txt"), "w") as lbl_f:
                lbl_f.write("\n".join(new_yolo_labels))
                
            processed_count += 1

print(f"🎉 Complete! Added exactly {processed_count} targeted zoom images to your dataset.")