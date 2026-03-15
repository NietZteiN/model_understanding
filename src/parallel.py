"""
Multi-GPU parallel execution for the smoke test pipeline.

Spawns N worker processes, each loading the model on its own GPU.
Tasks are distributed via a shared multiprocessing Queue.
All workers write to the same output directory — checkpoint/resume
handles deduplication.
"""

import multiprocessing as mp
import os
import time
import traceback
from typing import List, Optional

from src import config


def _worker(
    gpu_id: int,
    task_queue: mp.Queue,
    model_name: str,
    conditions: List[str],
    output_dir: str,
    done_counter: mp.Value,
    error_counter: mp.Value,
    total_runs: int,
    start_time: float,
    time_limit: Optional[float] = None,
):
    """
    Worker process: loads model on assigned GPU and processes tasks from queue.
    """
    # Pin to a single GPU
    # Pin to a single GPU from the available pool
    available_gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if available_gpus and available_gpus[0]:
        target_gpu = available_gpus[gpu_id % len(available_gpus)]
        os.environ["CUDA_VISIBLE_DEVICES"] = str(target_gpu)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    # Import here so CUDA_VISIBLE_DEVICES is set before torch initializes
    from src.batch_runner import run_single, save_result, get_completed_runs
    from src.inference import load_model

    print(f"[GPU {gpu_id}] Loading model {model_name}...")
    model_info = config.MODELS[model_name]
    model, tokenizer = (None, None)
    if model_info["backend"] == "local":
        model, tokenizer = load_model(model_name)
    print(f"[GPU {gpu_id}] Model loaded. Waiting for tasks...")

    completed = get_completed_runs(output_dir, model_name)

    while True:
        try:
            task = task_queue.get_nowait()
        except Exception:
            # Queue is empty — we're done
            break

        # Check time limit
        if time_limit and (time.time() - start_time) / 3600 > time_limit:
            print(f"\n[GPU {gpu_id}] [TIMEOUT] Reached global time limit of {time_limit} hours. Stopping.")
            break

        for condition in conditions:
            task_id = task["task_id"].replace("/", "_").replace(" ", "_")
            level = task["obfuscation_level"]

            # REPEAT condition: run multiple independent trials
            if condition == "REPEAT":
                saved_temp = config.TEMPERATURE
                config.TEMPERATURE = config.REPEAT_TRIAL_TEMPERATURE
                for trial_idx in range(config.REPEAT_TRIAL_COUNT):
                    run_key = (task_id, level, f"{condition}_trial{trial_idx}")
                    if run_key in completed:
                        with done_counter.get_lock():
                            done_counter.value += 1
                        continue

                    progress = f"[GPU {gpu_id}] [{done_counter.value}/{total_runs}]"
                    print(f"{progress} {task['task_id']} | {level} | {condition} trial {trial_idx}", end=" ... ")

                    try:
                        result = run_single(task, condition, model_name,
                                            model=model, tokenizer=tokenizer,
                                            trial_index=trial_idx)
                        save_result(result, output_dir, model_name)
                        status = "✓" if result.get("correct") else "✗"
                        print(f"{status}")
                    except Exception as e:
                        with error_counter.get_lock():
                            error_counter.value += 1
                        print(f"ERROR: {e}")
                        traceback.print_exc()

                    with done_counter.get_lock():
                        done_counter.value += 1
                    completed.add(run_key)
                config.TEMPERATURE = saved_temp
                continue

            # Standard single-run condition
            run_key = (task_id, level, condition)

            if run_key in completed:
                with done_counter.get_lock():
                    done_counter.value += 1
                continue

            progress = f"[GPU {gpu_id}] [{done_counter.value}/{total_runs}]"
            print(f"{progress} {task['task_id']} | {level} | {condition}", end=" ... ")

            try:
                result = run_single(task, condition, model_name,
                                    model=model, tokenizer=tokenizer)
                save_result(result, output_dir, model_name)
                status = "✓" if result.get("correct") else "✗"
                print(f"{status}")
            except Exception as e:
                with error_counter.get_lock():
                    error_counter.value += 1
                print(f"ERROR: {e}")
                traceback.print_exc()

            with done_counter.get_lock():
                done_counter.value += 1
            completed.add(run_key)

    print(f"[GPU {gpu_id}] Done.")


def run_parallel(
    tasks: List[dict],
    conditions: List[str],
    model_name: str,
    output_dir: str,
    num_gpus: int = 4,
    limit: Optional[int] = None,
    time_limit: Optional[float] = None,
):
    """
    Run experiment in parallel across multiple GPUs.

    Args:
        tasks: List of task dicts
        conditions: List of condition names
        model_name: Key from config.MODELS
        output_dir: Where to save results
        num_gpus: Number of GPUs to use
        limit: Max number of tasks (for pilot runs)
        time_limit: Global timeout in hours
    """
    import time
    start_time = time.time()
    if limit is not None:
        tasks = tasks[:limit]

    total_runs = len(tasks) * len(conditions)

    print(f"{'=' * 60}")
    print(f"PARALLEL EXPERIMENT: {model_name}")
    print(f"  Tasks: {len(tasks)} | Conditions: {conditions}")
    print(f"  GPUs: {num_gpus} | Total runs: {total_runs}")
    print(f"  Output: {output_dir}")
    print(f"{'=' * 60}")

    # Fill the task queue
    task_queue = mp.Queue()
    for task in tasks:
        task_queue.put(task)

    # Shared counters
    done_counter = mp.Value("i", 0)
    error_counter = mp.Value("i", 0)

    # Spawn workers
    workers = []
    for gpu_id in range(num_gpus):
        p = mp.Process(
            target=_worker,
            args=(
                gpu_id,
                task_queue,
                model_name,
                conditions,
                output_dir,
                done_counter,
                error_counter,
                total_runs,
                start_time,
                time_limit,
            ),
        )
        p.start()
        workers.append(p)

    # Wait for all to finish
    for p in workers:
        p.join()

    print(f"\n{'=' * 60}")
    print(f"PARALLEL DONE: {done_counter.value} completed | {error_counter.value} errors")
    print(f"{'=' * 60}")
