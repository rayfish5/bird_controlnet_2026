import os
import shutil
import cv2
import json
import random
import math
import time
from pathlib import Path
from collections import defaultdict
from PIL import Image
import google.generativeai as genai
import concurrent.futures
from threading import Lock

# --- 1. API Configuration ---
api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY environment variable not set.")

genai.configure(api_key=api_key)
model = genai.GenerativeModel('gemini-3-flash-preview')
GEMINI_PROMPT = 'Complete the description: "A bird _". The _ must start with a verb. Only write one sentence. Do not write anything else.'

# --- 2. Define Paths ---
base_dir = Path('/Users/ray/Documents/MIT/2026/Spring 2026/6.S058/Final Project')
images_dir = base_dir / 'CUB_200_2011/CUB_200_2011/images'
bbox_path = base_dir / 'CUB_200_2011/CUB_200_2011/bounding_boxes.txt'
images_txt_path = base_dir / 'CUB_200_2011/CUB_200_2011/images.txt'
output_base_dir = base_dir / 'NEW_DATA/datasets'

DATASETS = ['bird_aidesc_none', 'bird_aidesc_box', 'bird_aidesc_coords']
SPLITS = ['train', 'test']

# Thread-safe lock for printing progress
print_lock = Lock()
processed_count = 0

def process_single_image(task_data):
    """Worker function to process a single image concurrently."""
    global processed_count
    
    img_path, filename, split, species_name, x, y, w, h = task_data
    
    parsed_desc = ""
    max_retries = 3
    
    # API Call Logic with Retries
    for attempt in range(max_retries):
        try:
            pil_img = Image.open(img_path)
            # Resize image locally to speed up network upload (optional but recommended)
            pil_img.thumbnail((512, 512)) 
            
            response = model.generate_content([pil_img, GEMINI_PROMPT])
            ai_text = response.text.strip()
            
            idx = ai_text.find("A bird")
            if idx != -1:
                parsed_desc = ai_text[idx + len("A bird"):].strip()
                if parsed_desc.startswith(','):
                    parsed_desc = parsed_desc[1:].strip()
            break
            
        except Exception as e:
            if attempt == max_retries - 1:
                with print_lock:
                    print(f"API Error processing {filename} after {max_retries} attempts: {e}")
            else:
                time.sleep(1)

    # Formulate Prompts
    base_caption = f"{species_name}, {parsed_desc}" if parsed_desc else species_name
    bbox_text = f" Bounding box coordinates are x: {x}, y: {y}, width: {w}, height: {h}."

    prompts = {
        'bird_aidesc_none': base_caption,
        'bird_aidesc_box': base_caption,
        'bird_aidesc_coords': base_caption + bbox_text
    }

    # Image Processing (Canny & BBox)
    img = cv2.imread(str(img_path))
    edges_none = cv2.Canny(img, 100, 200)
    edges_box = cv2.cvtColor(edges_none, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(edges_box, (int(x), int(y)), (int(x + w), int(y + h)), (0, 0, 255), 2)

    source_images = {
        'bird_aidesc_none': edges_none,
        'bird_aidesc_box': edges_box,
        'bird_aidesc_coords': edges_none
    }

    results = []
    
    # Save files and build JSON data dicts
    for dataset_name in DATASETS:
        ds_dir = output_base_dir / dataset_name / split
        
        # Target
        shutil.copy(img_path, ds_dir / 'target' / filename)
        # Source
        cv2.imwrite(str(ds_dir / 'source' / filename), source_images[dataset_name])

        results.append({
            "dataset": dataset_name,
            "split": split,
            "data": {
                "source": f"source/{filename}",
                "target": f"target/{filename}",
                "prompt": prompts[dataset_name]
            }
        })
        
    with print_lock:
        processed_count += 1
        if processed_count % 100 == 0:
            print(f"Processed {processed_count} images...")

    return results

def main():
    print(f"Creating output directories in: {output_base_dir}")
    json_data = {dataset: {split: [] for split in SPLITS} for dataset in DATASETS}

    for dataset in DATASETS:
        for split in SPLITS:
            (output_base_dir / dataset / split / 'source').mkdir(parents=True, exist_ok=True)
            (output_base_dir / dataset / split / 'target').mkdir(parents=True, exist_ok=True)

    print("Loading image IDs and bounding boxes...")
    name_to_id = {}
    with open(images_txt_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                name_to_id[parts[1].split('/')[-1]] = parts[0]
                
    id_to_bbox = {}
    with open(bbox_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                id_to_bbox[parts[0]] = tuple(map(float, parts[1:5]))

    print("Grouping images by species...")
    species_to_images = defaultdict(list)
    image_paths = list(images_dir.rglob('*.jpg'))
    image_paths.sort() 
    
    for img_path in image_paths:
        species_folder = img_path.parent.name
        species_to_images[species_folder].append(img_path)

    random.seed(42) 

    # --- Build Task List ---
    print("Building task list...")
    tasks = []
    
    for species_folder, imgs in species_to_images.items():
        species_name = species_folder.split('.')[-1].replace('_', ' ')
        random.shuffle(imgs)
        split_idx = math.ceil(len(imgs) * 0.8)
        
        for split, img_list in [('train', imgs[:split_idx]), ('test', imgs[split_idx:])]:
            for img_path in img_list:
                filename = img_path.name
                img_id = name_to_id.get(filename)
                
                if not img_id or img_id not in id_to_bbox:
                    continue
                    
                x, y, w, h = id_to_bbox[img_id]
                # Append to task list: (path, filename, split, species, x, y, w, h)
                tasks.append((img_path, filename, split, species_name, x, y, w, h))

    print(f"Starting execution of {len(tasks)} tasks with ThreadPoolExecutor...")
    
    # --- Execute Tasks Concurrently ---
    # Adjust max_workers based on your specific tier limits. 15 is usually a safe sweet spot.
    MAX_WORKERS = 15 
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # executor.map maintains the results as they finish
        future_results = executor.map(process_single_image, tasks)
        
        for task_results in future_results:
            if task_results:
                for res in task_results:
                    json_data[res['dataset']][res['split']].append(res['data'])

    # --- Save prompt.json files ---
    print("\nWriting prompt.json files...")
    for dataset in DATASETS:
        for split in SPLITS:
            json_out_path = output_base_dir / dataset / split / 'prompt.json'
            with open(json_out_path, 'w', encoding='utf-8') as f:
                for item in json_data[dataset][split]:
                    f.write(json.dumps(item) + '\n')
            print(f"Saved {dataset}/{split} with {len(json_data[dataset][split])} records.")

    print("\nSuccess! Multi-threaded processing complete.")

if __name__ == "__main__":
    main()