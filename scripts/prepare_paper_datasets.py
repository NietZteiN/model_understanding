import json
import os
import pandas as pd

def main():
    base_dir = "data/paper_sets/raw"
    output_file = "data/paper_sets/tasks_full.json"

    # Define the IO test files
    io_files = {
        "cruxeval-x-javascript": "cruxeval-x-javascript-code.filtered.extracted_io_tests.parquet",
        "cruxeval-x-python": "cruxeval-x-python.extracted_io_tests.parquet",
        "humaneval-x-javascript": "humaneval-x-javascript-code.filtered.extracted_io_tests.parquet",
        "humaneval-x-python": "humaneval-x-python-code.extracted_io_tests.parquet",
    }

    # Load all IO tests into a dictionary mapping (dataset, id) -> io_data
    io_data_map = {}
    for ds_name, filename in io_files.items():
        filepath = os.path.join(base_dir, filename)
        if not os.path.exists(filepath):
            print(f"Warning: IO file {filepath} not found.")
            continue
        
        df_io = pd.read_parquet(filepath)
        for _, row in df_io.iterrows():
            item_id = str(row["id"])
            if ds_name.startswith("humaneval"):
                # humaneval-x dataset IDs might contain prefix like "Python/0" or "JavaScript/0"
                # Need to be consistently handled.
                if "/" in item_id:
                    item_id = item_id.split("/")[-1]
                
                # humaneval test_id is useful: "humaneval-x-python:Python/0:0001"
                # For IO index, we might need to rely on order or test_id if available
            io_index = 0
            if "test_id" in row and pd.notna(row["test_id"]):
                parts = row["test_id"].split(":")
                if len(parts) >= 3:
                    try:
                        io_index = int(parts[-1])
                    except ValueError:
                        pass
            
            key = (ds_name, item_id, io_index)
            io_data_map[key] = {
                "input": row["call"],
                "expected_output": row["expected_expr"],
                # Also store L0 code as backup if not in obfuscated set
                "L0_code": row["solution"],
                "L0_fn_name": row["functionName"],
            }
    
    print(f"Loaded {len(io_data_map)} IO tests.")
    
    # Group IO data by (ds_name, item_id) for O(1) lookup
    io_data_grouped = {}
    for (ds_name, item_id, io_index), io_data in io_data_map.items():
        key = (ds_name, item_id)
        if key not in io_data_grouped:
            io_data_grouped[key] = []
        io_data_grouped[key].append((io_index, io_data))

    # Load obfuscated dataset
    obf_filepath = os.path.join(base_dir, "obfuscated_dataset_cruxevalx_humanevalx.parquet")
    tasks = []
    
    if os.path.exists(obf_filepath):
        df_obf = pd.read_parquet(obf_filepath)
        print(f"Loaded {len(df_obf)} obfuscated records.")
        
        for _, row in df_obf.iterrows():
            # Map dataset name
            dataset_raw = row["dataset"]
            ds_name = ""
            if "cruxeval-x-javascript" in dataset_raw:
                ds_name = "cruxeval-x-javascript"
            elif "cruxeval-x-python" in dataset_raw:
                ds_name = "cruxeval-x-python"
            elif "humaneval-x-javascript" in dataset_raw:
                ds_name = "humaneval-x-javascript"
            elif "humaneval-x-python" in dataset_raw:
                ds_name = "humaneval-x-python"
            else:
                continue
                
            item_id = str(row["id"])
            if "/" in item_id: # Clean up just in case
                item_id = item_id.split("/")[-1]
                
            tier = row["tier"]
            language = row["language"]
            obf_code = row["obfuscated_code"]
            fn_name = row["function_name"]
            
            # Find matching IO tests (could be multiple per ID for humaneval)
            key = (ds_name, item_id)
            matched_io = io_data_grouped.get(key, [])
            
            # Sort by io_index
            matched_io.sort(key=lambda x: x[0])
            
            if not matched_io:
                print(f"Warning: No IO tests found for {ds_name} {item_id}")
                continue
                
            for io_index, io_data in matched_io:
                task = {
                    "task_id": f"{ds_name}/{item_id}",
                    "language": language,
                    "dataset_source": ds_name,
                    "obfuscation_level": tier,
                    "code": obf_code,
                    "fn_name": fn_name,
                    "input": io_data["input"],
                    "expected_output": io_data["expected_output"],
                    "question_number": int(item_id) if item_id.isdigit() else 0,
                    "io_index": io_index
                }
                tasks.append(task)
    else:
        print(f"Error: Obfuscated file {obf_filepath} not found.")

    print(f"Generated {len(tasks)} standardized tasks.")
    
    with open(output_file, 'w') as f:
        json.dump(tasks, f, indent=2)
    print(f"Saved to {output_file}")

if __name__ == "__main__":
    main()
