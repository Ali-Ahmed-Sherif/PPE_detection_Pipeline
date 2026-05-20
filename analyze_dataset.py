import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Define paths relative to the project root
JSON_PATH = os.path.join("data", "_annotations2.coco.json")

def load_coco_data(json_path):
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Could not find the COCO file at: {json_path}")
    with open(json_path, 'r') as f:
        return json.load(f)

def main():
    print("🔄 Loading and parsing COCO dataset annotations...")
    coco_data = load_coco_data(JSON_PATH)
    
    # 1. Map Category IDs to Names
    categories = {cat['id']: cat['name'] for cat in coco_data['categories']}
    print(f"✅ Detected Class Mappings: {categories}")
    
    # 2. Extract DataFrames
    df_images = pd.DataFrame(coco_data['images'])
    df_annotations = pd.DataFrame(coco_data['annotations'])
    
    # Map class names to annotations
    df_annotations['class_name'] = df_annotations['category_id'].map(categories)
    
    # 3. Extract Bounding Box dimensions safely (COCO format: [x_min, y_min, width, height])
    df_annotations['bbox_width'] = df_annotations['bbox'].apply(lambda x: x[2])
    df_annotations['bbox_height'] = df_annotations['bbox'].apply(lambda x: x[3])
    
    # 🌟 FIX: Force numeric conversion to stop the "can't multiply sequence" TypeError
    df_annotations['bbox_width'] = pd.to_numeric(df_annotations['bbox_width'], errors='coerce')
    df_annotations['bbox_height'] = pd.to_numeric(df_annotations['bbox_height'], errors='coerce')
    
    # Drop any corrupt/empty annotations that failed conversion
    df_annotations = df_annotations.dropna(subset=['bbox_width', 'bbox_height'])
    
    # Calculate Area now that columns are explicitly floats
    df_annotations['bbox_area'] = df_annotations['bbox_width'] * df_annotations['bbox_height']
    
    # 4. Calculate Annotations per Image metrics
    ann_per_img = df_annotations['image_id'].value_counts()
    max_ann_single_img = ann_per_img.max()
    max_ann_img_id = ann_per_img.idxmax()
    
    # Find the file name of the image with max annotations
    max_ann_file = df_images[df_images['id'] == max_ann_img_id]['file_name'].values[0]
    
    # --- TEXT STATISTICS OUTLET ---
    print("\n" + "="*40)
    print("       DATASET SUMMARY STATISTICS      ")
    print("="*40)
    print(f"Total Unique Images:         {len(df_images)}")
    print(f"Total Annotations:           {len(df_annotations)}")
    print(f"Max Annotations in 1 Image:  {max_ann_single_img} boxes (Image: {max_ann_file})")
    print(f"Average Annotations / Image: {ann_per_img.mean():.2f}")
    
    print("\n--- Mean Dimensions & Area per Class ---")
    mean_dims = df_annotations.groupby('class_name')[['bbox_width', 'bbox_height', 'bbox_area']].mean()
    print(mean_dims.round(2))
    
    print("\n--- Total Annotations per Class ---")
    class_counts = df_annotations['class_name'].value_counts()
    print(class_counts)
    print("="*40 + "\n")
    
    # --- GENERATING CHARTS & VISUALIZATIONS ---
    print("📊 Generating figures and charts...")
    sns.set_theme(style="whitegrid")
    
    # Create a 2x2 grid subplot canvas
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Chart 1: Total Annotation Counts Per Class (Bar Graph)
    sns.barplot(ax=axes[0,0], x=class_counts.values, y=class_counts.index, palette="viridis")
    axes[0,0].set_title("Total Annotations Count Per Class", fontsize=13, fontweight='bold')
    axes[0,0].set_xlabel("Number of Bounding Boxes")
    axes[0,0].set_ylabel("Class Name")
    for i, v in enumerate(class_counts.values):
        axes[0,0].text(v + (max(class_counts.values)*0.01), i, str(v), va='center', fontweight='bold')

    # Chart 2: Histogram of Annotation Density Per Image
    sns.histplot(ax=axes[0,1], data=ann_per_img, bins=range(1, max_ann_single_img + 2), kde=True, color="crimson")
    axes[0,1].set_title("Distribution of Annotation Density Per Image", fontsize=13, fontweight='bold')
    axes[0,1].set_xlabel("Number of Bounding Boxes in a Single Image")
    axes[0,1].set_ylabel("Count of Images")
    
    # Chart 3: Mean Bounding Box Width vs Height Comparison
    df_melted = mean_dims.reset_index().melt(id_vars='class_name', value_vars=['bbox_width', 'bbox_height'], 
                                            var_name='Dimension', value_name='Pixels')
    sns.barplot(ax=axes[1,0], data=df_melted, x='class_name', y='Pixels', hue='Dimension', palette="muted")
    axes[1,0].set_title("Mean Bounding Box Dimensions (Width vs Height)", fontsize=13, fontweight='bold')
    axes[1,0].set_xlabel("Class Name")
    axes[1,0].set_ylabel("Dimension Scale (Pixels)")
    axes[1,0].tick_params(axis='x', rotation=15)

    # Chart 4: Boxplot distribution of Bounding Box Area (Scale variations)
    sns.boxplot(ax=axes[1,1], data=df_annotations, x='class_name', y='bbox_area', palette="Set2")
    axes[1,1].set_yscale('log')  # Log scale to account for tiny boots vs massive person profiles
    axes[1,1].set_title("Bounding Box Area Variance Profile (Log Scale)", fontsize=13, fontweight='bold')
    axes[1,1].set_xlabel("Class Name")
    axes[1,1].set_ylabel("Area (Pixels^2)")
    axes[1,1].tick_params(axis='x', rotation=15)

    img_w = int(df_images['width'].mean()) if 'width' in df_images.columns else 640
    img_h = int(df_images['height'].mean()) if 'height' in df_images.columns else 640
    plt.suptitle(f"Exploratory Data Analysis (EDA) Summary Profile\nDataset Native Resolution Root: {img_w}x{img_h}", 
                 fontsize=16, fontweight='bold', y=0.98)
    
    plt.tight_layout()
    
    # Save chart package cleanly as an asset image
    output_chart = "screenshots/dataset_eda_summary.png"
    plt.savefig(output_chart, dpi=300)
    print(f"🎉 Success! Comprehensive visual report saved as '{output_chart}' in your folder root.")
    plt.show()

if __name__ == "__main__":
    main()