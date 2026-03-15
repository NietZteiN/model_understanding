import os
import json
import pandas as pd

def main():
    out_dir = "results/full_experiment_unified"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(f"{out_dir}/processed", exist_ok=True)
    
    # 1. Merge verification.json
    print("Merging verification.json...")
    extended_v_path = "results/extended_conditions_20260220_212102/verification.json"
    old_v_path = "results/full_human_experiment_real/verification.json"
    
    with open(extended_v_path, 'r') as f:
        extended_data = json.load(f)
        
    with open(old_v_path, 'r') as f:
        old_data = json.load(f)
        
    # We want ALL from extended, and ONLY "S1" and "S2" from old (to exclude old S2+)
    final_verification = list(extended_data)
    for entry in old_data:
        if entry.get("condition") in ["S1", "S2"]:
            final_verification.append(entry)
            
    out_v_path = f"{out_dir}/verification.json"
    with open(out_v_path, 'w') as f:
        json.dump(final_verification, f, indent=2)
    print(f"Wrote {len(final_verification)} entries to {out_v_path}")
    
    # 2. Merge all_results.csv
    print("\nMerging all_results.csv...")
    extended_csv_path = "results/extended_conditions_20260220_212102/processed/all_results.csv"
    old_csv_path = "results/full_human_experiment_real/processed/all_results.csv"
    
    df_extended = pd.read_csv(extended_csv_path)
    df_old = pd.read_csv(old_csv_path)
    
    df_old_filtered = df_old[df_old["condition"].isin(["S1", "S2"])]
    df_final = pd.concat([df_extended, df_old_filtered], ignore_index=True)
    
    out_csv_path = f"{out_dir}/processed/all_results.csv"
    df_final.to_csv(out_csv_path, index=False)
    print(f"Wrote {len(df_final)} rows to {out_csv_path}")

if __name__ == '__main__':
    main()
