import os
import cv2
from ultralytics import YOLO

# Global hardcoded configuration mapping your exact class indices to names
CLASS_NAMES = {
    0: "Boots", 
    1: "Helmet",  
    2: "Person",    
    3: "Vest"   
}

WEIGHTS_PATH = "best.pt"
IMAGE_INPUT_DIR = "images" 

def draw_custom_bounding_boxes(frame, boxes):
    """
    Parses YOLO boxes and applies OpenCV overlays using hardcoded global class mappings.
    """
    # Color mapping for classes: 0=Helmet (Green), 1=Person (Red), 2=Vest (Yellow), 3=Boots (Magenta)
    class_colors = {
        0: (0, 255, 0),    
        1: (0, 0, 255),    
        2: (0, 255, 255),  
        3: (255, 0, 255)   
    }

    h_img, w_img, _ = frame.shape
    
    # Calculate adaptive line thickness and font scale based on frame width
    box_thickness = max(2, int(w_img * 0.005))
    font_scale = max(0.5, w_img * 0.0012)
    font_thickness = max(1, int(w_img * 0.002))

    xyxy_list = boxes.xyxy.int().tolist()
    conf_list = boxes.conf.tolist()
    cls_list = boxes.cls.int().tolist()

    for xyxy, conf, cls_id in zip(xyxy_list, conf_list, cls_list):
        x1, y1, x2, y2 = xyxy
        
        # Pull directly from your hardcoded global dictionary configuration
        name = CLASS_NAMES.get(cls_id, f"Class {cls_id}")
        confidence_percentage = int(conf * 100)
        label_text = f"{name} {confidence_percentage}%"

        color = class_colors.get(cls_id, (255, 255, 255))

        # Draw bounding box rectangle
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, box_thickness)

        # Draw label background tab
        (text_width, text_height), baseline = cv2.getTextSize(
            label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
        )
        text_y1 = max(y1 - text_height - 10, 0)
        text_x2 = x1 + text_width + 6
        text_y2 = text_y1 + text_height + baseline + 6
        
        cv2.rectangle(frame, (x1, text_y1), (text_x2, text_y2), color, -1)

        # Render high-visibility text string
        cv2.putText(
            frame, 
            label_text, 
            (x1 + 4, text_y1 + text_height + 2), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            font_scale, 
            (0, 0, 0), 
            font_thickness, 
            cv2.LINE_AA
        )
    return frame

def main():
    print("Loading custom trained PPE model (best.pt)...")
    if not os.path.exists(WEIGHTS_PATH):
        print(f"Error: Could not find model weights file at '{WEIGHTS_PATH}'")
        return
        
    model = YOLO(WEIGHTS_PATH)
    
    if not os.path.exists(IMAGE_INPUT_DIR):
        os.makedirs(IMAGE_INPUT_DIR)
        print(f"Created empty directory '{IMAGE_INPUT_DIR}'. Add some images to it and rerun!")
        return

    image_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".JPEG", ".PNG")
    image_files = [f for f in os.listdir(IMAGE_INPUT_DIR) if f.endswith(image_extensions)]

    if not image_files:
        print(f"No valid images found inside '{IMAGE_INPUT_DIR}' folder.")
        return

    print(f"Found {len(image_files)} images for prediction processing.")
    print("Press ANY KEY inside the window to move to the next image. Press 'Q' to exit early.\n")

    window_name = "PPE Image Inference Test Bed"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 800, 600)

    for idx, img_name in enumerate(image_files, start=1):
        img_path = os.path.join(IMAGE_INPUT_DIR, img_name)
        
        results = model.predict(
            source=img_path,
            conf=0.40,
            save=False,
            save_txt=False,
            show=False
        )
        
        r = results[0]
        detected_classes = r.boxes.cls.int().tolist()
        
        # Aggregate statistics based completely on hardcoded classes
        counts = {}
        for cls_id in detected_classes:
            name = CLASS_NAMES.get(cls_id, f"Unknown({cls_id})")
            counts[name] = counts.get(name, 0) + 1
            
        count_str = ", ".join([f"{v} {k}" for k, v in counts.items()]) if counts else "Clear (No Objects)"
        print(f"Image {idx}/{len(image_files)}: {img_name} | Found: {count_str}")
        
        current_img = r.orig_img.copy()
        annotated_img = draw_custom_bounding_boxes(current_img, r.boxes)
        
        cv2.imshow(window_name, annotated_img)
        
        key = cv2.waitKey(0) & 0xFF
        if key == ord('q'):
            print("Inference interrupted by user.")
            break
            
    cv2.destroyAllWindows()
    print("\nProcessing pipeline closed cleanly.")

if __name__ == '__main__':
    main()