import os
import json

def main():
    base_pth = '/Users/ray/Documents/MIT/2026/Spring 2026/6.S058/Final Project/NEW_DATA/datasets'
    manual_test_pth = os.path.join(base_pth, 'manual_test')
    
    models = [
        'bird_species_none', 'bird_species_box', 'bird_species_coords',
        'bird_description_none', 'bird_description_box', 'bird_description_coords',
        'bird_aidesc_none', 'bird_aidesc_box', 'bird_aidesc_coords'
    ]

    # ---------------------------------------------------------
    # 1. Find the 44 common target images across all 9 models
    # ---------------------------------------------------------
    model_target_sets = []
    
    for model in models:
        prompt_file = os.path.join(manual_test_pth, model, 'prompt.json')
        targets = set()
        
        if os.path.exists(prompt_file):
            with open(prompt_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        data = json.loads(line)
                        targets.add(data['target'])
            model_target_sets.append(targets)
        else:
            print(f"Warning: Could not find {prompt_file}")

    # Calculate the intersection of all target sets
    if not model_target_sets:
        print("No valid prompt.json files found in manual_test. Exiting.")
        return

    common_targets = set.intersection(*model_target_sets)
    print(f"Found {len(common_targets)} shared target images across all models.")

    # ---------------------------------------------------------
    # 2. Clean up each folder in manual_test
    # ---------------------------------------------------------
    for model in models:
        model_pth = os.path.join(manual_test_pth, model)
        prompt_file = os.path.join(model_pth, 'prompt.json')
        
        if not os.path.exists(prompt_file):
            continue
            
        keep_sources = set()
        keep_targets = set()
        filtered_lines = []
        
        # Read and filter prompt.json
        with open(prompt_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    if data['target'] in common_targets:
                        filtered_lines.append(line)
                        # Normalize paths to handle varying OS path separators safely
                        keep_sources.add(os.path.normpath(data['source']))
                        keep_targets.add(os.path.normpath(data['target']))
                        
        # Overwrite prompt.json with only the 44 entries
        with open(prompt_file, 'w', encoding='utf-8') as f:
            for line in filtered_lines:
                f.write(line)
                
        # Helper function to delete unneeded files in a given subdirectory
        def clean_directory(sub_dir_name, files_to_keep):
            dir_to_clean = os.path.join(model_pth, sub_dir_name)
            deleted_count = 0
            
            if os.path.exists(dir_to_clean):
                for root, _, files in os.walk(dir_to_clean):
                    for file in files:
                        file_path = os.path.join(root, file)
                        # Make path relative to the model folder (e.g., 'source/img.jpg')
                        rel_path = os.path.relpath(file_path, model_pth)
                        
                        if os.path.normpath(rel_path) not in files_to_keep:
                            os.remove(file_path)
                            deleted_count += 1
            return deleted_count

        deleted_sources = clean_directory('source', keep_sources)
        deleted_targets = clean_directory('target', keep_targets)
                    
        print(f"Cleaned {model}: Kept {len(filtered_lines)} entries in JSON. Deleted {deleted_sources} source & {deleted_targets} target files.")

if __name__ == '__main__':
    main()