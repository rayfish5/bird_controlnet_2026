import os
import json
import random
import shutil
import re

# Set random seed for reproducibility (optional)
random.seed(42)

def main():
    base_pth = '/Users/ray/Documents/MIT/2026/Spring 2026/6.S058/Final Project/NEW_DATA/datasets'
    
    models = [
        'bird_species_none', 'bird_species_box', 'bird_species_coords',
        'bird_description_none', 'bird_description_box', 'bird_description_coords',
        'bird_aidesc_none', 'bird_aidesc_box', 'bird_aidesc_coords'
    ]
    
    manual_test_pth = os.path.join(base_pth, 'manual_test')
    
    # ---------------------------------------------------------
    # 1. Create the manual_test directory structure
    # ---------------------------------------------------------
    for model in models:
        model_manual_pth = os.path.join(manual_test_pth, model)
        os.makedirs(os.path.join(model_manual_pth, 'source'), exist_ok=True)
        os.makedirs(os.path.join(model_manual_pth, 'target'), exist_ok=True)
        
    print(f"Created manual_test directory structure in {manual_test_pth}")

    # ---------------------------------------------------------
    # UPDATED HELPER FUNCTION
    # ---------------------------------------------------------
    def get_species(target_path):
        # Extract just the filename (e.g., 'Acadian_Flycatcher_0041_795605.jpg')
        filename = os.path.basename(target_path)
        
        # Regex explanation:
        # ^(.+?) : Starts matching from the beginning and captures characters non-greedily (the species name)
        # _\d+   : Matches an underscore followed by numbers (e.g., _0041)
        # _\d+   : Matches an underscore followed by numbers (e.g., _795605)
        # \.\w+$ : Matches the literal dot and extension at the end of the string (e.g., .jpg)
        match = re.search(r'^(.+?)_\d+_\d+\.\w+$', filename)
        
        if match:
            return match.group(1) # Returns 'Acadian_Flycatcher'
            
        # Fallback: if the regex fails to match for any reason, return the parent directory
        return os.path.basename(os.path.dirname(target_path))

    # ---------------------------------------------------------
    # 2. Select 1 random image for each of the 200 bird species
    # ---------------------------------------------------------
    reference_model_test_pth = os.path.join(base_pth, models[0], 'test')
    reference_prompt_file = os.path.join(reference_model_test_pth, 'prompt.json')
    
    entries_by_species = {}
    
    with open(reference_prompt_file, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip(): continue
            data = json.loads(line)
            target = data['target']
            
            species_id = get_species(target)
            if species_id not in entries_by_species:
                entries_by_species[species_id] = []
            entries_by_species[species_id].append(data)
            
    # Randomly select one target image per species
    selected_targets = set()
    for species_id, entries in entries_by_species.items():
        chosen_entry = random.choice(entries)
        selected_targets.add(chosen_entry['target'])
        
    print(f"Selected {len(selected_targets)} unique target images across {len(entries_by_species)} bird species.")

    # ---------------------------------------------------------
    # 3 & 4. Process all 9 models and copy the subset data
    # ---------------------------------------------------------
    for model in models:
        print(f"Processing model subset for: {model}...")
        test_pth = os.path.join(base_pth, model, 'test')
        prompt_file = os.path.join(test_pth, 'prompt.json')
        
        manual_model_pth = os.path.join(manual_test_pth, model)
        manual_prompt_file = os.path.join(manual_model_pth, 'prompt.json')
        
        subset_count = 0
        
        # Check if the prompt.json exists for this model to avoid crashing
        if not os.path.exists(prompt_file):
            print(f"  -> Warning: {prompt_file} does not exist. Skipping this model.")
            continue
            
        with open(prompt_file, 'r', encoding='utf-8') as f_in, \
             open(manual_prompt_file, 'w', encoding='utf-8') as f_out:
                 
            for line in f_in:
                if not line.strip(): continue
                data = json.loads(line)
                
                # Check if this line's target image is in our randomly selected subset
                if data['target'] in selected_targets:
                    # Write to the new prompt.json
                    f_out.write(json.dumps(data) + '\n')
                    
                    # Resolve full paths for copying
                    src_source_file = os.path.join(test_pth, data['source'])
                    dst_source_file = os.path.join(manual_model_pth, data['source'])
                    
                    src_target_file = os.path.join(test_pth, data['target'])
                    dst_target_file = os.path.join(manual_model_pth, data['target'])
                    
                    # Ensure subdirectories exist 
                    os.makedirs(os.path.dirname(dst_source_file), exist_ok=True)
                    os.makedirs(os.path.dirname(dst_target_file), exist_ok=True)
                    
                    # Copy the files
                    if os.path.exists(src_source_file):
                        shutil.copy2(src_source_file, dst_source_file)
                    else:
                        print(f"    -> Warning: Source image missing {src_source_file}")
                        
                    if os.path.exists(src_target_file):
                        shutil.copy2(src_target_file, dst_target_file)
                    else:
                        print(f"    -> Warning: Target image missing {src_target_file}")
                        
                    subset_count += 1
                    
        print(f"  -> Successfully copied {subset_count} paired samples to manual_test/{model}/")

if __name__ == '__main__':
    main()