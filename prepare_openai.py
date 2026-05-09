import os
import shutil
import cv2
import json
import random
import math
import time
import base64
from pathlib import Path
from collections import defaultdict
from io import BytesIO
from PIL import Image
import concurrent.futures
from threading import Lock
from openai import OpenAI

# --- 1. API Configuration ---
api_key = os.environ.get("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY environment variable not set. Please run: export OPENAI_API_KEY='your_key'")

client = OpenAI(api_key=api_key)

OPENAI_PROMPT = 'Complete the description: "A bird _". The _ must start with a verb. Only write one sentence. Do not write anything else.'
# Updated to your requested model
MODEL_NAME = "gpt-5.4-mini"

# --- 2. Rate Limiting Configuration ---
# Targeting ~450 RPM (1 request every 0.134 seconds) to safely stay under the 500 RPM limit.
MIN_REQUEST_INTERVAL = 0.134 
rate_limit_lock = Lock()
last_request_time = 0.0

# Thread-safe lock for printing progress
print_lock = Lock()
processed_count = 0

# --- 3. Define Paths ---
base_dir = Path('/Users/ray/Documents/MIT/2026/Spring 2026/6.S058/Final Project')
images_dir = base_dir / 'CUB_200_2011/CUB_200_2011/images'
bbox_path = base_dir / 'CUB_200_2011/CUB_200_2011/bounding_boxes.txt'
images_txt_path = base_dir / 'CUB_200_2011/CUB_200_2011/images.txt'
output_base_dir = base_dir / 'NEW_DATA/datasets'

DATASETS = ['bird_aidesc_none', 'bird_aidesc_box', 'bird_aidesc_coords']
SPLITS = ['train', 'test']

def enforce_rate_limit():
    """Ensures globally that API calls don't exceed our RPM limit."""
    global last_request_time
    with rate_limit_lock:
        current_time = time.time()
        elapsed = current_time - last_request_time
        if elapsed < MIN_REQUEST_INTERVAL:
            time.sleep(MIN_REQUEST_INTERVAL - elapsed)
        last_request_time = time.time()

def process_single_image(task_data):
    """Worker function to process a single image concurrently."""
    global processed_count
    
    img_path, filename, split, species_name, x, y, w, h = task_data
    
    parsed_desc = ""
    max_retries = 3
    
    # Compress and encode image for OpenAI
    pil_img = Image.open(img_path)
    pil_img.thumbnail((512, 512)) 
    buffered = BytesIO()
    pil_img.save(buffered, format="JPEG")
    img_b64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
    
    # API Call Logic with Retries
    for attempt in range(max_retries):
        try:
            enforce_rate_limit() 
            
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": OPENAI_PROMPT},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{img_b64}"
                                }
                            }
                        ]
                    }
                ],
                reasoning_effort="high"
            )
            
            ai_text = response.choices[0].message.content.strip()
            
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
                
                check_path = output_base_dir / 'bird_aidesc_none' / split / 'target' / filename
                if check_path.exists():
                    continue 

                x, y, w, h = id_to_bbox[img_id]
                tasks.append((img_path, filename, split, species_name, x, y, w, h))

    print(f"Starting execution of {len(tasks)} tasks with ThreadPoolExecutor...")
    
    # Utilizing 10 workers ensures swift processing while the global lock guarantees 
    # you won't spike over the hard RPM limits.
    MAX_WORKERS = 10 
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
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
            
            mode = 'a' if check_path.exists() else 'w'
            
            with open(json_out_path, mode, encoding='utf-8') as f:
                for item in json_data[dataset][split]:
                    f.write(json.dumps(item) + '\n')
            print(f"Appended/Saved records to {dataset}/{split}/prompt.json.")

    print("\nSuccess! Multi-threaded processing with GPT-5.4 mini complete.")

if __name__ == "__main__":
    main()