import os
import shutil
import cv2
import json
import random
import math
from pathlib import Path
from collections import defaultdict

# --- 1. Define Paths ---
base_dir = Path('/Users/ray/Documents/MIT/2026/Spring 2026/6.S058/Final Project')

# Input directories
images_dir = base_dir / 'CUB_200_2011/CUB_200_2011/images'
text_dir = base_dir / 'birds/text'
bbox_path = base_dir / 'CUB_200_2011/CUB_200_2011/bounding_boxes.txt'
images_txt_path = base_dir / 'CUB_200_2011/CUB_200_2011/images.txt'

# Output base directory
output_base_dir = base_dir / 'NEW_DATA/datasets'

# Dataset configuration
DATASETS = [
    'bird_species_none', 
    'bird_species_box', 
    'bird_species_coords',
    'bird_description_none', 
    'bird_description_box', 
    'bird_description_coords'
]
SPLITS = ['train', 'test']

def main():
    # --- 2. Create Output Folders and Initialize JSON Data Stores ---
    print(f"Creating output directories in: {output_base_dir}")
    json_data = {dataset: {split: [] for split in SPLITS} for dataset in DATASETS}

    for dataset in DATASETS:
        for split in SPLITS:
            (output_base_dir / dataset / split / 'source').mkdir(parents=True, exist_ok=True)
            (output_base_dir / dataset / split / 'target').mkdir(parents=True, exist_ok=True)

    # --- 3. Load CUB-200 Mappings (IDs to Filenames to Bboxes) ---
    print("Loading image IDs and bounding boxes...")
    name_to_id = {}
    with open(images_txt_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                img_id = parts[0]
                filename = parts[1].split('/')[-1] 
                name_to_id[filename] = img_id
                
    id_to_bbox = {}
    with open(bbox_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                img_id = parts[0]
                x, y, w, h = map(float, parts[1:5])
                id_to_bbox[img_id] = (x, y, w, h)

    # --- 4. Group Images by Species ---
    print("Grouping images by species...")
    species_to_images = defaultdict(list)
    image_paths = list(images_dir.rglob('*.jpg'))
    
    for img_path in image_paths:
        species_folder = img_path.parent.name
        species_to_images[species_folder].append(img_path)

    print(f"Found {len(image_paths)} images across {len(species_to_images)} species.")

    # --- 5. Process Images with 80/20 Split ---
    for species_folder, imgs in species_to_images.items():
        species_name = species_folder.split('.')[-1].replace('_', ' ')
        
        # Shuffle images for random train/test distribution
        random.shuffle(imgs)
        
        # Calculate 80% split (rounded up)
        split_idx = math.ceil(len(imgs) * 0.8)
        train_imgs = imgs[:split_idx]
        test_imgs = imgs[split_idx:]

        for split, img_list in [('train', train_imgs), ('test', test_imgs)]:
            for img_path in img_list:
                filename = img_path.name
                file_stem = img_path.stem
                txt_path = text_dir / species_folder / f"{file_stem}.txt"
                
                # Validation Checks
                if not txt_path.exists():
                    continue
                
                with open(txt_path, 'r', encoding='utf-8') as f:
                    captions = [line.strip() for line in f.readlines() if line.strip()]
                if not captions:
                    continue
                    
                img_id = name_to_id.get(filename)
                if not img_id or img_id not in id_to_bbox:
                    print(f"Warning: No bounding box found for {filename}. Skipping.")
                    continue

                # --- Extract BBox and Description ---
                x, y, w, h = id_to_bbox[img_id]
                chosen_caption = random.choice(captions)

                # --- Formulate Prompts ---
                prompt_species = species_name
                prompt_desc = f"{species_name}, {chosen_caption}"
                bbox_text = f" Bounding box coordinates are x: {x}, y: {y}, width: {w}, height: {h}."

                prompts = {
                    'bird_species_none': prompt_species,
                    'bird_species_box': prompt_species,
                    'bird_species_coords': prompt_species + bbox_text,
                    'bird_description_none': prompt_desc,
                    'bird_description_box': prompt_desc,
                    'bird_description_coords': prompt_desc + bbox_text
                }

                # --- Create Conditioning Images ---
                img = cv2.imread(str(img_path))
                
                # 1. Standard Canny
                edges_none = cv2.Canny(img, 100, 200)
                
                # 2. Canny + Red Bounding Box
                edges_box = cv2.cvtColor(edges_none, cv2.COLOR_GRAY2BGR)
                cv2.rectangle(edges_box, (int(x), int(y)), (int(x + w), int(y + h)), (0, 0, 255), 2)

                source_images = {
                    'bird_species_none': edges_none,
                    'bird_species_box': edges_box,
                    'bird_species_coords': edges_none,
                    'bird_description_none': edges_none,
                    'bird_description_box': edges_box,
                    'bird_description_coords': edges_none
                }

                # --- Save to Respective Folders ---
                for dataset_name in DATASETS:
                    ds_dir = output_base_dir / dataset_name / split
                    
                    # Target Image (Original)
                    shutil.copy(img_path, ds_dir / 'target' / filename)
                    
                    # Source Image (Conditioning)
                    cv2.imwrite(str(ds_dir / 'source' / filename), source_images[dataset_name])

                    # Append to JSON list
                    json_data[dataset_name][split].append({
                        "source": f"source/{filename}",
                        "target": f"target/{filename}",
                        "prompt": prompts[dataset_name]
                    })

    # --- 6. Save prompt.json files (JSON Lines format) ---
    print("Writing prompt.json files in JSON Lines format...")
    for dataset in DATASETS:
        for split in SPLITS:
            json_out_path = output_base_dir / dataset / split / 'prompt.json'
            
            with open(json_out_path, 'w', encoding='utf-8') as f:
                for item in json_data[dataset][split]:
                    f.write(json.dumps(item) + '\n')
                    
            print(f"Saved {dataset}/{split} with {len(json_data[dataset][split])} records.")

    print("\nSuccess! All 6 datasets generated.")

if __name__ == "__main__":
    main()