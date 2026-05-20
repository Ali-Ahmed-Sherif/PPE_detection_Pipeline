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

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.path.join(SCRIPT_DIR, "..", "best.engine") if not os.path.exists(os.path.join(SCRIPT_DIR, "best.engine")) else os.path.join(SCRIPT_DIR, "best.engine")
VIDEO_INPUT = os.path.join(SCRIPT_DIR, "videos", "video3.mp4")

# WEIGHTS_PATH = os.path.join(SCRIPT_DIR, "..", "best.pt") if not os.path.exists(os.path.join(SCRIPT_DIR, "best.pt")) else os.path.join(SCRIPT_DIR, "best.pt")
# VIDEO_INPUT = os.path.join(SCRIPT_DIR, "videos", "video3.mp4")

def draw_custom_bounding_boxes(frame, boxes):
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
        
        # Use the global hardcoded dictionary for label names
        name = CLASS_NAMES.get(cls_id, f"Class {cls_id}")
        confidence_percentage = int(conf * 100)
        label_text = f"{name} {confidence_percentage}%"

        color = class_colors.get(cls_id, (255, 255, 255))

        # Draw the main bounding box with dynamic thickness
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, box_thickness)

        # Get size of the text string to dynamically size the background tab
        (text_width, text_height), baseline = cv2.getTextSize(
            label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
        )
        
        # Calculate background box placement ensuring it doesn't clip past the top boundary
        text_y1 = max(y1 - text_height - 10, 0)
        text_x2 = x1 + text_width + 6
        text_y2 = text_y1 + text_height + baseline + 6
        
        cv2.rectangle(frame, (x1, text_y1), (text_x2, text_y2), color, -1)

        # Render the crisp high-visibility text label string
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
    
    if not os.path.exists(VIDEO_INPUT):
        print(f"Error: Could not find video at '{VIDEO_INPUT}'")
        return

    print(f"Displaying custom video window for: {VIDEO_INPUT}")
    print("Real-time inference started. Press 'Q' inside the window to close.\n")
    
    results = model.predict(
        source=VIDEO_INPUT,
        conf=0.40,        
        save=False,       
        save_txt=False,   
        show=False,       
        stream=True       
    )
    
    window_name = "PPE Pipeline Real-Time Inspection Feed"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 600, 900)
    
    for frame_idx, r in enumerate(results, start=1):
        preprocess_time = r.speed.get('preprocess', 0.0)
        inference_time = r.speed.get('inference', 0.0)
        postprocess_time = r.speed.get('postprocess', 0.0)
        
        total_time_ms = preprocess_time + inference_time + postprocess_time
        fps = 1000.0 / total_time_ms if total_time_ms > 0 else 0.0
        
        detected_classes = r.boxes.cls.int().tolist()
        
        # Aggregate statistics based completely on the hardcoded global dictionary
        counts = {}
        for cls_id in detected_classes:
            name = CLASS_NAMES.get(cls_id, f"Unknown({cls_id})")
            counts[name] = counts.get(name, 0) + 1
            
        count_str = ", ".join([f"{v} {k}" for k, v in counts.items()]) if counts else "Clear (No Objects)"
        print(f"Frame {frame_idx} | Speed: {inference_time:.1f}ms ({fps:.1f} FPS) | Found: {count_str}")
        
        current_frame = r.orig_img.copy()
        
        # Removed r.names parameter dependency to process purely from hardcoded configurations
        annotated_frame = draw_custom_bounding_boxes(current_frame, r.boxes)
        
        cv2.imshow(window_name, annotated_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Inference interrupted by user keypress.")
            break
            
    cv2.destroyAllWindows()
    print("\nInference complete! The stream has closed cleanly without saving any files.")

if __name__ == '__main__':
    main()