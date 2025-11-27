import os
import subprocess
import time
import csv
from datetime import datetime
import sys

def calculate_mean_gpu_power(log_file, start_time, end_time):
    total_power = 0
    count = 0
    try:
        with open(log_file, 'r') as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) < 2:
                    continue
                ts_str = row[0].strip()
                power_str = row[1].strip()
                if power_str.endswith(" W"):
                    power_str = power_str[:-2].strip()
                elif power_str.endswith("W"):
                    power_str = power_str[:-1].strip()
                try:
                    ts = datetime.strptime(ts_str, '%Y/%m/%d %H:%M:%S.%f')
                    power = float(power_str)
                except ValueError:
                    continue
                ts_sec = ts.timestamp()
                if start_time <= ts_sec <= end_time:
                    total_power += power
                    count += 1
        return total_power / count if count > 0 else 0.0
    except FileNotFoundError:
        print(f"Error: GPU log file {log_file} not found.")
        return 0.0
    except Exception as e:
        print(f"Error processing GPU log file {log_file}: {e}")
        return 0.0

def main():
    models = [
        "efficientvit_b1.r224_in1k",
        "levit_192.fb_dist_in1k",
        "levit_conv_192.fb_dist_in1k",
        "tiny_vit_5m_224.in1k",
        "tiny_vit_5m_224.dist_in22k_ft_in1k",
        "tiny_vit_11m_224.in1k",
        "tiny_vit_11m_224.dist_in22k_ft_in1k",
        "tiny_vit_21m_224.in1k",
        "tiny_vit_21m_224.dist_in22k_ft_in1k",
        "poolformerv2_s24.sail_in1k",
        "deit_small_patch16_224.fb_in1k",
        "deit_small_distilled_patch16_224.fb_in1k",
        "vit-small-patch16-224",
    ]
    
    date = datetime.now().strftime("%Y-%m-%d")
    base_dir = date
    os.makedirs(base_dir, exist_ok=True)
    inference_script = "inference.py"

    for model_name in models:
        print(f"Processing {model_name}...")
        model_dir = os.path.join(base_dir, model_name)
        os.makedirs(model_dir, exist_ok=True)
        gpu_log_file = os.path.join(model_dir, "gpu_power_log.csv")

        nvidia_cmd = [
            "nvidia-smi",
            "--query-gpu=timestamp,power.draw",
            "--format=csv,noheader",
            "-lms", "100",
            "-f", gpu_log_file
        ]
        gpu_process = subprocess.Popen(nvidia_cmd)

        time.sleep(1)

        start_time = time.time()

        try:
            subprocess.run([sys.executable, inference_script, model_name], check=True)
        except subprocess.CalledProcessError as e:
            print(f"Error running inference for {model_name}: {e}")
            gpu_process.terminate()
            continue

        end_time = time.time()

        gpu_process.terminate()

        time.sleep(1)

        execution_time = (end_time - start_time) * 1000  

        gpu_mean_power = calculate_mean_gpu_power(gpu_log_file, start_time, end_time)

        if gpu_mean_power:
            with open(os.path.join(model_dir, "power_and_time.csv"), "w", newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["Model", "Mean_GPU_Power (W)", "Execution_Time (ms)"])
                writer.writerow([model_name, gpu_mean_power, execution_time])
            print(f"{model_name}: Results saved to {model_dir}/power_and_time.csv")
        else:
            print(f"{model_name}: Failed to calculate power consumption.")

    print("Measurement completed!")

if __name__ == "__main__":
    main()