import re
import json
import os

class LogExtractor:
    def __init__(self):
        # 1. Pre-compile Regex Patterns for optimal performance and exact matching
        self.patterns = {
            "scenario": re.compile(r"EXECUTING DATA SCENARIO:\s+([A-Za-z0-9_]+)"),
            
            # Using non-greedy (.*?) so it safely stops at the exact metric value
            "train": re.compile(r"Epoch\s+(\d+):.*?loss/total=([\d.]+).*?loss/cls=([\d.]+).*?loss/reg=([\d.]+).*?metrics/iou=([\d.]+).*?metrics/grad_norm=([\d.]+)"),
            
            "val_loss": re.compile(r"\[Validation\]\s+loss=([\d.]+)\s+cls=([\d.]+)\s+reg=([\d.]+)\s+IoU=([\d.]+)"),
            
            # Specific PyCOCO AP Metrics
            "ap_all": re.compile(r"Average Precision\s+\(AP\)\s+@\[ IoU=0\.50:0\.95\s+\|\s+area=\s+all\s+\|\s+maxDets=100\s+\]\s+=\s+([\d.]+)"),
            "ap_50": re.compile(r"Average Precision\s+\(AP\)\s+@\[ IoU=0\.50\s+\|\s+area=\s+all\s+\|\s+maxDets=100\s+\]\s+=\s+([\d.]+)"),
            "ap_75": re.compile(r"Average Precision\s+\(AP\)\s+@\[ IoU=0\.75\s+\|\s+area=\s+all\s+\|\s+maxDets=100\s+\]\s+=\s+([\d.]+)"),
            
            "val_map_summary": re.compile(r"\[Validation\]\s+mAP=([\d.]+)"),
            "best_model": re.compile(r"\[Best so far\]\s+epoch=(\d+)\s+mAP=([\d.]+)")
        }

    def parse(self, log_string):
        data = {}
        current_scenario = None
        current_epoch = None

        # Process line by line, but evaluate ALL regexes per line in case tqdm merged them
        for line in log_string.splitlines():
            
            # --- Scenario Context Detection ---
            match_scenario = self.patterns["scenario"].search(line)
            if match_scenario:
                current_scenario = match_scenario.group(1)
                current_epoch = None # Reset epoch tracker for new scenario
                if current_scenario not in data:
                    data[current_scenario] = {
                        "best_epoch": None,
                        "best_mAP": None,
                        "epochs": {}
                    }

            # --- Training Metrics Detection ---
            match_train = self.patterns["train"].search(line)
            if match_train and current_scenario:
                current_epoch = int(match_train.group(1))
                
                # Safe initialization to prevent KeyErrors
                if current_epoch not in data[current_scenario]["epochs"]:
                    data[current_scenario]["epochs"][current_epoch] = {"train": {}, "val": {}}
                
                data[current_scenario]["epochs"][current_epoch]["train"] = {
                    "loss_total": float(match_train.group(2)),
                    "loss_cls": float(match_train.group(3)),
                    "loss_reg": float(match_train.group(4)),
                    "iou": float(match_train.group(5)),
                    "grad_norm": float(match_train.group(6))
                }

            # --- Validation Base Metrics ---
            match_val = self.patterns["val_loss"].search(line)
            if match_val and current_scenario and current_epoch is not None:
                data[current_scenario]["epochs"][current_epoch]["val"].update({
                    "loss_total": float(match_val.group(1)),
                    "loss_cls": float(match_val.group(2)),
                    "loss_reg": float(match_val.group(3)),
                    "iou": float(match_val.group(4))
                })

            # --- COCO Evaluation Metrics ---
            match_ap_all = self.patterns["ap_all"].search(line)
            if match_ap_all and current_scenario and current_epoch is not None:
                data[current_scenario]["epochs"][current_epoch]["val"]["AP_0.50_0.95"] = float(match_ap_all.group(1))

            match_ap_50 = self.patterns["ap_50"].search(line)
            if match_ap_50 and current_scenario and current_epoch is not None:
                data[current_scenario]["epochs"][current_epoch]["val"]["AP_0.50"] = float(match_ap_50.group(1))

            match_ap_75 = self.patterns["ap_75"].search(line)
            if match_ap_75 and current_scenario and current_epoch is not None:
                data[current_scenario]["epochs"][current_epoch]["val"]["AP_0.75"] = float(match_ap_75.group(1))

            match_val_summary = self.patterns["val_map_summary"].search(line)
            if match_val_summary and current_scenario and current_epoch is not None:
                data[current_scenario]["epochs"][current_epoch]["val"]["mAP_summary"] = float(match_val_summary.group(1))

            # --- Global Best Tracker ---
            match_best = self.patterns["best_model"].search(line)
            if match_best and current_scenario:
                data[current_scenario]["best_epoch"] = int(match_best.group(1))
                data[current_scenario]["best_mAP"] = float(match_best.group(2))

        return data

    def extract_from_file_to_json(self, input_txt_path, output_json_path):
        if not os.path.exists(input_txt_path):
            print(f"⚠️ File not found: {input_txt_path}")
            return
            
        with open(input_txt_path, "r", encoding="utf-8") as f:
            raw_text = f.read()
            
        parsed_data = self.parse(raw_text)
        
        with open(output_json_path, "w", encoding="utf-8") as out_f:
            json.dump(parsed_data, out_f, indent=4)
            
        print(f"✅ Successfully parsed logs and exported to: {output_json_path}")


# ==========================================
# EXECUTION (HOW TO USE)
# ==========================================

# Example 1: If your terminal logs are saved in a .txt file
# You can copy-paste your entire notebook output into a text file named "raw_logs.txt"
# extractor = LogExtractor()
# extractor.extract_from_file_to_json("/content/raw_logs.txt", "/content/structured_metrics.json")

# Example 2: If you want to paste the string directly in Python
raw_log_string = """
==================================================
🚀 EXECUTING DATA SCENARIO: FCA_Data_10pct (30 Epochs)
==================================================
Epoch 0: 100%|██████████| 75/75 [00:27<00:00,  2.68it/s, loss/total=4.98, loss/cls=0.685, loss/reg=4.29, metrics/iou=0.462, metrics/grad_norm=5]
[Validation] loss=5.1968  cls=0.9595  reg=4.2373  IoU=0.4323
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.23s).
Accumulating evaluation results...
DONE (t=0.38s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.000
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.000
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.000
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.000
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.000
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.001
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.000
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.001
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.001
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.000
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.000
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.004
[Validation] mAP=0.0002
✅ New best model saved (epoch=0, mAP=0.0002) -> /content/checkpoints_FCA_Data_10pct/best_checkpoint.pth
[Best so far] epoch=0  mAP=0.0002

Epoch 1: 100%|██████████| 75/75 [00:26<00:00,  2.82it/s, loss/total=4.98, loss/cls=0.993, loss/reg=3.99, metrics/iou=0.444, metrics/grad_norm=5]
Epoch 2: 100%|██████████| 75/75 [00:26<00:00,  2.83it/s, loss/total=3.51, loss/cls=0.73, loss/reg=2.78, metrics/iou=0.496, metrics/grad_norm=5]
Epoch 3: 100%|██████████| 75/75 [00:26<00:00,  2.83it/s, loss/total=4.77, loss/cls=1, loss/reg=3.77, metrics/iou=0.512, metrics/grad_norm=5]
Epoch 4: 100%|██████████| 75/75 [00:26<00:00,  2.83it/s, loss/total=3.6, loss/cls=0.609, loss/reg=3, metrics/iou=0.578, metrics/grad_norm=5]
Epoch 5: 100%|██████████| 75/75 [00:26<00:00,  2.82it/s, loss/total=3.22, loss/cls=0.686, loss/reg=2.54, metrics/iou=0.545, metrics/grad_norm=5]
[Validation] loss=3.7461  cls=0.7192  reg=3.0268  IoU=0.5322
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.27s).
Accumulating evaluation results...
DONE (t=0.41s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.002
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.007
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.001
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.000
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.002
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.007
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.002
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.005
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.007
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.002
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.005
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.017
[Validation] mAP=0.0023
✅ New best model saved (epoch=5, mAP=0.0023) -> /content/checkpoints_FCA_Data_10pct/best_checkpoint.pth
[Best so far] epoch=5  mAP=0.0023

Epoch 6: 100%|██████████| 75/75 [00:26<00:00,  2.83it/s, loss/total=3.48, loss/cls=0.752, loss/reg=2.73, metrics/iou=0.556, metrics/grad_norm=5]
Epoch 7: 100%|██████████| 75/75 [00:26<00:00,  2.82it/s, loss/total=3.25, loss/cls=0.68, loss/reg=2.57, metrics/iou=0.501, metrics/grad_norm=5]
Epoch 8: 100%|██████████| 75/75 [00:26<00:00,  2.83it/s, loss/total=2.97, loss/cls=0.612, loss/reg=2.36, metrics/iou=0.596, metrics/grad_norm=5]
Epoch 9: 100%|██████████| 75/75 [00:26<00:00,  2.83it/s, loss/total=3.3, loss/cls=0.514, loss/reg=2.79, metrics/iou=0.572, metrics/grad_norm=5]
Epoch 10: 100%|██████████| 75/75 [00:26<00:00,  2.82it/s, loss/total=2.17, loss/cls=0.598, loss/reg=1.57, metrics/iou=0.637, metrics/grad_norm=5]
[Validation] loss=3.4996  cls=0.6824  reg=2.8172  IoU=0.5445
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.28s).
Accumulating evaluation results...
DONE (t=0.41s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.002
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.007
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.000
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.001
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.003
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.002
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.005
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.007
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.009
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.002
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.009
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.014
[Validation] mAP=0.0016
[Best so far] epoch=5  mAP=0.0023

Epoch 11: 100%|██████████| 75/75 [00:26<00:00,  2.81it/s, loss/total=3.07, loss/cls=0.65, loss/reg=2.42, metrics/iou=0.587, metrics/grad_norm=5]
Epoch 12: 100%|██████████| 75/75 [00:26<00:00,  2.82it/s, loss/total=3.01, loss/cls=0.571, loss/reg=2.44, metrics/iou=0.557, metrics/grad_norm=5]
Epoch 13: 100%|██████████| 75/75 [00:26<00:00,  2.82it/s, loss/total=2.52, loss/cls=0.553, loss/reg=1.96, metrics/iou=0.603, metrics/grad_norm=5]
Epoch 14: 100%|██████████| 75/75 [00:26<00:00,  2.82it/s, loss/total=2.81, loss/cls=0.584, loss/reg=2.23, metrics/iou=0.523, metrics/grad_norm=5]
Epoch 15: 100%|██████████| 75/75 [00:26<00:00,  2.82it/s, loss/total=3.06, loss/cls=0.713, loss/reg=2.34, metrics/iou=0.566, metrics/grad_norm=5]
[Validation] loss=3.5589  cls=0.6670  reg=2.8919  IoU=0.5464
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.22s).
Accumulating evaluation results...
DONE (t=0.45s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.005
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.016
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.001
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.001
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.007
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.008
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.016
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.021
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.024
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.004
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.017
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.042
[Validation] mAP=0.0050
✅ New best model saved (epoch=15, mAP=0.0050) -> /content/checkpoints_FCA_Data_10pct/best_checkpoint.pth
[Best so far] epoch=15  mAP=0.0050

Epoch 16: 100%|██████████| 75/75 [00:26<00:00,  2.82it/s, loss/total=2.9, loss/cls=0.723, loss/reg=2.17, metrics/iou=0.613, metrics/grad_norm=5]
Epoch 17: 100%|██████████| 75/75 [00:26<00:00,  2.83it/s, loss/total=2.78, loss/cls=0.714, loss/reg=2.06, metrics/iou=0.563, metrics/grad_norm=5]
Epoch 18: 100%|██████████| 75/75 [00:26<00:00,  2.82it/s, loss/total=2.98, loss/cls=0.461, loss/reg=2.52, metrics/iou=0.571, metrics/grad_norm=5]
Epoch 19: 100%|██████████| 75/75 [00:26<00:00,  2.82it/s, loss/total=2.63, loss/cls=0.489, loss/reg=2.14, metrics/iou=0.622, metrics/grad_norm=5]
Epoch 20: 100%|██████████| 75/75 [00:26<00:00,  2.82it/s, loss/total=3.08, loss/cls=0.553, loss/reg=2.53, metrics/iou=0.595, metrics/grad_norm=5]
[Validation] loss=3.3450  cls=0.6419  reg=2.7031  IoU=0.5623
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.32s).
Accumulating evaluation results...
DONE (t=0.48s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.004
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.014
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.002
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.004
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.004
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.008
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.017
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.024
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.027
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.005
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.021
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.046
[Validation] mAP=0.0042
[Best so far] epoch=15  mAP=0.0050

Epoch 21: 100%|██████████| 75/75 [00:26<00:00,  2.82it/s, loss/total=1.73, loss/cls=0.581, loss/reg=1.15, metrics/iou=0.691, metrics/grad_norm=5]
Epoch 22: 100%|██████████| 75/75 [00:26<00:00,  2.82it/s, loss/total=2.61, loss/cls=0.54, loss/reg=2.07, metrics/iou=0.616, metrics/grad_norm=5]
Epoch 23: 100%|██████████| 75/75 [00:26<00:00,  2.82it/s, loss/total=2.74, loss/cls=0.552, loss/reg=2.19, metrics/iou=0.627, metrics/grad_norm=5]
Epoch 24: 100%|██████████| 75/75 [00:26<00:00,  2.82it/s, loss/total=2.34, loss/cls=0.449, loss/reg=1.89, metrics/iou=0.553, metrics/grad_norm=5]
Epoch 25: 100%|██████████| 75/75 [00:26<00:00,  2.81it/s, loss/total=2.44, loss/cls=0.61, loss/reg=1.83, metrics/iou=0.609, metrics/grad_norm=5]
[Validation] loss=3.1763  cls=0.6290  reg=2.5473  IoU=0.5758
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.31s).
Accumulating evaluation results...
DONE (t=0.46s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.006
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.018
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.002
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.005
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.007
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.014
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.012
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.020
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.022
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.011
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.017
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.055
[Validation] mAP=0.0062
✅ New best model saved (epoch=25, mAP=0.0062) -> /content/checkpoints_FCA_Data_10pct/best_checkpoint.pth
[Best so far] epoch=25  mAP=0.0062

Epoch 26: 100%|██████████| 75/75 [00:26<00:00,  2.83it/s, loss/total=2.07, loss/cls=0.553, loss/reg=1.52, metrics/iou=0.675, metrics/grad_norm=5]
Epoch 27: 100%|██████████| 75/75 [00:26<00:00,  2.82it/s, loss/total=2.36, loss/cls=0.609, loss/reg=1.75, metrics/iou=0.675, metrics/grad_norm=5]
Epoch 28: 100%|██████████| 75/75 [00:26<00:00,  2.82it/s, loss/total=2.54, loss/cls=0.402, loss/reg=2.14, metrics/iou=0.618, metrics/grad_norm=5]
Epoch 29: 100%|██████████| 75/75 [00:26<00:00,  2.82it/s, loss/total=2.8, loss/cls=0.579, loss/reg=2.22, metrics/iou=0.568, metrics/grad_norm=5]
[Validation] loss=3.1379  cls=0.6271  reg=2.5108  IoU=0.5780
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.32s).
Accumulating evaluation results...
DONE (t=0.46s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.009
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.025
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.004
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.004
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.010
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.017
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.028
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.035
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.037
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.012
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.033
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.057
[Validation] mAP=0.0093
✅ New best model saved (epoch=29, mAP=0.0093) -> /content/checkpoints_FCA_Data_10pct/best_checkpoint.pth
[Best so far] epoch=29  mAP=0.0093

✅ Finished FCA_Data_10pct. Best validation target mAP: 0.0093

==================================================
🚀 EXECUTING DATA SCENARIO: FCA_Data_20pct (30 Epochs)
==================================================
Epoch 0: 100%|██████████| 150/150 [00:52<00:00,  2.85it/s, loss/total=5.19, loss/cls=1.21, loss/reg=3.99, metrics/iou=0.492, metrics/grad_norm=5]
[Validation] loss=4.5692  cls=0.8875  reg=3.6817  IoU=0.4709
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.24s).
Accumulating evaluation results...
DONE (t=0.37s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.000
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.000
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.000
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.000
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.001
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.000
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.000
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.001
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.001
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.000
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.002
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.003
[Validation] mAP=0.0001
✅ New best model saved (epoch=0, mAP=0.0001) -> /content/checkpoints_FCA_Data_20pct/best_checkpoint.pth
[Best so far] epoch=0  mAP=0.0001

Epoch 1: 100%|██████████| 150/150 [00:52<00:00,  2.85it/s, loss/total=6.01, loss/cls=0.879, loss/reg=5.13, metrics/iou=0.475, metrics/grad_norm=5]
Epoch 2: 100%|██████████| 150/150 [00:52<00:00,  2.85it/s, loss/total=7.16, loss/cls=0.827, loss/reg=6.33, metrics/iou=0.482, metrics/grad_norm=5]
Epoch 3: 100%|██████████| 150/150 [00:52<00:00,  2.85it/s, loss/total=3.95, loss/cls=0.744, loss/reg=3.21, metrics/iou=0.53, metrics/grad_norm=5]
Epoch 4: 100%|██████████| 150/150 [00:52<00:00,  2.85it/s, loss/total=3.51, loss/cls=0.685, loss/reg=2.82, metrics/iou=0.557, metrics/grad_norm=5]
Epoch 5: 100%|██████████| 150/150 [00:52<00:00,  2.85it/s, loss/total=3.64, loss/cls=0.73, loss/reg=2.9, metrics/iou=0.519, metrics/grad_norm=5]
[Validation] loss=3.4891  cls=0.6698  reg=2.8193  IoU=0.5540
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.28s).
Accumulating evaluation results...
DONE (t=0.42s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.002
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.006
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.000
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.001
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.002
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.005
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.002
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.007
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.008
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.003
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.006
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.019
[Validation] mAP=0.0018
✅ New best model saved (epoch=5, mAP=0.0018) -> /content/checkpoints_FCA_Data_20pct/best_checkpoint.pth
[Best so far] epoch=5  mAP=0.0018

Epoch 6: 100%|██████████| 150/150 [00:52<00:00,  2.85it/s, loss/total=3.68, loss/cls=0.549, loss/reg=3.13, metrics/iou=0.585, metrics/grad_norm=5]
Epoch 7: 100%|██████████| 150/150 [00:52<00:00,  2.86it/s, loss/total=3.03, loss/cls=0.702, loss/reg=2.33, metrics/iou=0.646, metrics/grad_norm=5]
Epoch 8: 100%|██████████| 150/150 [00:52<00:00,  2.86it/s, loss/total=2.82, loss/cls=0.583, loss/reg=2.24, metrics/iou=0.586, metrics/grad_norm=5]
Epoch 9: 100%|██████████| 150/150 [00:52<00:00,  2.86it/s, loss/total=3.33, loss/cls=0.578, loss/reg=2.76, metrics/iou=0.603, metrics/grad_norm=5]
Epoch 10: 100%|██████████| 150/150 [00:52<00:00,  2.85it/s, loss/total=3.34, loss/cls=0.538, loss/reg=2.8, metrics/iou=0.586, metrics/grad_norm=5]
[Validation] loss=3.1813  cls=0.6367  reg=2.5446  IoU=0.5735
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.20s).
Accumulating evaluation results...
DONE (t=0.45s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.005
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.013
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.003
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.001
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.003
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.013
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.009
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.013
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.015
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.004
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.012
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.030
[Validation] mAP=0.0048
✅ New best model saved (epoch=10, mAP=0.0048) -> /content/checkpoints_FCA_Data_20pct/best_checkpoint.pth
[Best so far] epoch=10  mAP=0.0048

Epoch 11: 100%|██████████| 150/150 [00:52<00:00,  2.85it/s, loss/total=2.52, loss/cls=0.525, loss/reg=1.99, metrics/iou=0.602, metrics/grad_norm=5]
Epoch 12: 100%|██████████| 150/150 [00:52<00:00,  2.85it/s, loss/total=3.3, loss/cls=0.704, loss/reg=2.6, metrics/iou=0.618, metrics/grad_norm=5]
Epoch 13: 100%|██████████| 150/150 [00:52<00:00,  2.86it/s, loss/total=2.96, loss/cls=0.606, loss/reg=2.35, metrics/iou=0.583, metrics/grad_norm=5]
Epoch 14: 100%|██████████| 150/150 [00:52<00:00,  2.85it/s, loss/total=2.8, loss/cls=0.586, loss/reg=2.21, metrics/iou=0.572, metrics/grad_norm=5]
Epoch 15: 100%|██████████| 150/150 [00:52<00:00,  2.86it/s, loss/total=2.28, loss/cls=0.549, loss/reg=1.73, metrics/iou=0.611, metrics/grad_norm=5]
[Validation] loss=3.1361  cls=0.6208  reg=2.5152  IoU=0.5806
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.25s).
Accumulating evaluation results...
DONE (t=0.45s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.005
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.014
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.001
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.003
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.007
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.008
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.012
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.018
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.020
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.007
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.019
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.029
[Validation] mAP=0.0049
✅ New best model saved (epoch=15, mAP=0.0049) -> /content/checkpoints_FCA_Data_20pct/best_checkpoint.pth
[Best so far] epoch=15  mAP=0.0049

Epoch 16: 100%|██████████| 150/150 [00:52<00:00,  2.85it/s, loss/total=2.7, loss/cls=0.676, loss/reg=2.02, metrics/iou=0.649, metrics/grad_norm=5]
Epoch 17: 100%|██████████| 150/150 [00:52<00:00,  2.86it/s, loss/total=2.73, loss/cls=0.713, loss/reg=2.02, metrics/iou=0.634, metrics/grad_norm=5]
Epoch 18: 100%|██████████| 150/150 [00:52<00:00,  2.85it/s, loss/total=3.27, loss/cls=0.54, loss/reg=2.73, metrics/iou=0.622, metrics/grad_norm=5]
Epoch 19: 100%|██████████| 150/150 [00:52<00:00,  2.85it/s, loss/total=2.38, loss/cls=0.49, loss/reg=1.89, metrics/iou=0.63, metrics/grad_norm=5]
Epoch 20: 100%|██████████| 150/150 [00:52<00:00,  2.85it/s, loss/total=3, loss/cls=0.561, loss/reg=2.44, metrics/iou=0.625, metrics/grad_norm=5]
[Validation] loss=3.0603  cls=0.6060  reg=2.4542  IoU=0.5862
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.33s).
Accumulating evaluation results...
DONE (t=0.46s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.012
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.026
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.008
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.007
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.012
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.023
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.026
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.038
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.040
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.014
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.031
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.070
[Validation] mAP=0.0119
✅ New best model saved (epoch=20, mAP=0.0119) -> /content/checkpoints_FCA_Data_20pct/best_checkpoint.pth
[Best so far] epoch=20  mAP=0.0119

Epoch 21: 100%|██████████| 150/150 [00:52<00:00,  2.85it/s, loss/total=2.64, loss/cls=0.459, loss/reg=2.18, metrics/iou=0.625, metrics/grad_norm=5]
Epoch 22: 100%|██████████| 150/150 [00:52<00:00,  2.85it/s, loss/total=2.25, loss/cls=0.61, loss/reg=1.64, metrics/iou=0.679, metrics/grad_norm=5]
Epoch 23: 100%|██████████| 150/150 [00:52<00:00,  2.86it/s, loss/total=2.89, loss/cls=0.625, loss/reg=2.26, metrics/iou=0.648, metrics/grad_norm=5]
Epoch 24: 100%|██████████| 150/150 [00:52<00:00,  2.85it/s, loss/total=3.64, loss/cls=0.494, loss/reg=3.15, metrics/iou=0.615, metrics/grad_norm=5]
Epoch 25: 100%|██████████| 150/150 [00:52<00:00,  2.86it/s, loss/total=3.27, loss/cls=0.622, loss/reg=2.65, metrics/iou=0.597, metrics/grad_norm=5]
[Validation] loss=3.0131  cls=0.6069  reg=2.4062  IoU=0.5918
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.36s).
Accumulating evaluation results...
DONE (t=0.49s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.011
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.029
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.006
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.006
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.012
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.021
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.032
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.044
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.047
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.019
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.039
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.060
[Validation] mAP=0.0113
[Best so far] epoch=20  mAP=0.0119

Epoch 26: 100%|██████████| 150/150 [00:52<00:00,  2.83it/s, loss/total=1.76, loss/cls=0.56, loss/reg=1.2, metrics/iou=0.792, metrics/grad_norm=5]
Epoch 27: 100%|██████████| 150/150 [00:52<00:00,  2.84it/s, loss/total=1.87, loss/cls=0.516, loss/reg=1.35, metrics/iou=0.697, metrics/grad_norm=5]
Epoch 28: 100%|██████████| 150/150 [00:52<00:00,  2.84it/s, loss/total=2.14, loss/cls=0.552, loss/reg=1.59, metrics/iou=0.663, metrics/grad_norm=5]
Epoch 29: 100%|██████████| 150/150 [00:52<00:00,  2.85it/s, loss/total=2.19, loss/cls=0.574, loss/reg=1.62, metrics/iou=0.655, metrics/grad_norm=5]
[Validation] loss=3.0929  cls=0.5870  reg=2.5059  IoU=0.5807
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=3.59s).
Accumulating evaluation results...
DONE (t=0.50s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.023
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.044
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.023
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.004
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.022
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.039
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.029
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.049
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.052
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.014
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.060
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.072
[Validation] mAP=0.0233
✅ New best model saved (epoch=29, mAP=0.0233) -> /content/checkpoints_FCA_Data_20pct/best_checkpoint.pth
[Best so far] epoch=29  mAP=0.0233

✅ Finished FCA_Data_20pct. Best validation target mAP: 0.0233

==================================================
🚀 EXECUTING DATA SCENARIO: Exp1_Main_Proposed (50 Epochs)
==================================================
Epoch 0: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=3.39, loss/cls=0.725, loss/reg=2.66, metrics/iou=0.622, metrics/grad_norm=5]
[Validation] loss=3.4812  cls=0.6877  reg=2.7935  IoU=0.5492
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.28s).
Accumulating evaluation results...
DONE (t=0.41s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.001
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.005
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.000
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.001
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.002
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.003
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.002
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.004
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.005
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.002
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.005
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.014
[Validation] mAP=0.0013
✅ New best model saved (epoch=0, mAP=0.0013) -> /content/checkpoints_Exp1_Main_Proposed/best_checkpoint.pth
[Best so far] epoch=0  mAP=0.0013

Epoch 1: 100%|██████████| 750/750 [04:20<00:00,  2.87it/s, loss/total=3.03, loss/cls=0.606, loss/reg=2.42, metrics/iou=0.523, metrics/grad_norm=5]
Epoch 2: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=3.42, loss/cls=0.727, loss/reg=2.7, metrics/iou=0.562, metrics/grad_norm=5]
Epoch 3: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=3.56, loss/cls=0.709, loss/reg=2.85, metrics/iou=0.601, metrics/grad_norm=5]
Epoch 4: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=3.15, loss/cls=0.763, loss/reg=2.39, metrics/iou=0.627, metrics/grad_norm=5]
Epoch 5: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=2.22, loss/cls=0.688, loss/reg=1.54, metrics/iou=0.652, metrics/grad_norm=5]
[Validation] loss=3.1341  cls=0.5800  reg=2.5541  IoU=0.5742
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.33s).
Accumulating evaluation results...
DONE (t=0.48s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.015
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.033
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.013
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.002
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.006
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.032
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.038
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.046
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.049
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.010
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.021
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.076
[Validation] mAP=0.0152
✅ New best model saved (epoch=5, mAP=0.0152) -> /content/checkpoints_Exp1_Main_Proposed/best_checkpoint.pth
[Best so far] epoch=5  mAP=0.0152

Epoch 6: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=2.85, loss/cls=0.586, loss/reg=2.26, metrics/iou=0.537, metrics/grad_norm=5]
Epoch 7: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=2.38, loss/cls=0.51, loss/reg=1.87, metrics/iou=0.656, metrics/grad_norm=5]
Epoch 8: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=2.17, loss/cls=0.583, loss/reg=1.58, metrics/iou=0.687, metrics/grad_norm=5]
Epoch 9: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=2.44, loss/cls=0.532, loss/reg=1.91, metrics/iou=0.623, metrics/grad_norm=5]
Epoch 10: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=3.83, loss/cls=0.48, loss/reg=3.35, metrics/iou=0.56, metrics/grad_norm=5]
[Validation] loss=2.5862  cls=0.5262  reg=2.0600  IoU=0.6302
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.45s).
Accumulating evaluation results...
DONE (t=0.51s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.033
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.061
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.033
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.018
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.017
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.055
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.054
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.076
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.083
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.039
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.047
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.133
[Validation] mAP=0.0328
✅ New best model saved (epoch=10, mAP=0.0328) -> /content/checkpoints_Exp1_Main_Proposed/best_checkpoint.pth
[Best so far] epoch=10  mAP=0.0328

Epoch 11: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=2.2, loss/cls=0.498, loss/reg=1.7, metrics/iou=0.689, metrics/grad_norm=5]
Epoch 12: 100%|██████████| 750/750 [04:21<00:00,  2.86it/s, loss/total=1.28, loss/cls=0.4, loss/reg=0.884, metrics/iou=0.775, metrics/grad_norm=5]
Epoch 13: 100%|██████████| 750/750 [04:23<00:00,  2.85it/s, loss/total=2.44, loss/cls=0.467, loss/reg=1.98, metrics/iou=0.672, metrics/grad_norm=5]
Epoch 14: 100%|██████████| 750/750 [04:22<00:00,  2.86it/s, loss/total=2.3, loss/cls=0.508, loss/reg=1.79, metrics/iou=0.664, metrics/grad_norm=5]
Epoch 15: 100%|██████████| 750/750 [04:22<00:00,  2.86it/s, loss/total=1.87, loss/cls=0.461, loss/reg=1.41, metrics/iou=0.662, metrics/grad_norm=5]
[Validation] loss=2.5039  cls=0.4953  reg=2.0086  IoU=0.6350
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.40s).
Accumulating evaluation results...
DONE (t=0.50s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.047
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.104
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.037
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.022
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.045
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.088
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.080
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.117
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.124
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.045
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.114
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.198
[Validation] mAP=0.0465
✅ New best model saved (epoch=15, mAP=0.0465) -> /content/checkpoints_Exp1_Main_Proposed/best_checkpoint.pth
[Best so far] epoch=15  mAP=0.0465

Epoch 16: 100%|██████████| 750/750 [04:22<00:00,  2.85it/s, loss/total=1.67, loss/cls=0.444, loss/reg=1.22, metrics/iou=0.751, metrics/grad_norm=5]
Epoch 17: 100%|██████████| 750/750 [04:21<00:00,  2.86it/s, loss/total=2.26, loss/cls=0.492, loss/reg=1.76, metrics/iou=0.708, metrics/grad_norm=5]
Epoch 18: 100%|██████████| 750/750 [04:22<00:00,  2.86it/s, loss/total=2.25, loss/cls=0.453, loss/reg=1.8, metrics/iou=0.619, metrics/grad_norm=5]
Epoch 19: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=2.02, loss/cls=0.351, loss/reg=1.67, metrics/iou=0.622, metrics/grad_norm=5]
Epoch 20: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=1.59, loss/cls=0.464, loss/reg=1.13, metrics/iou=0.725, metrics/grad_norm=5]
[Validation] loss=2.3331  cls=0.4410  reg=1.8921  IoU=0.6464
Loading and preparing results...
DONE (t=2.27s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.38s).
Accumulating evaluation results...
DONE (t=0.51s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.081
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.163
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.070
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.041
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.065
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.151
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.120
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.179
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.186
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.078
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.131
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.292
[Validation] mAP=0.0808
✅ New best model saved (epoch=20, mAP=0.0808) -> /content/checkpoints_Exp1_Main_Proposed/best_checkpoint.pth
[Best so far] epoch=20  mAP=0.0808

Epoch 21: 100%|██████████| 750/750 [04:22<00:00,  2.86it/s, loss/total=1.56, loss/cls=0.337, loss/reg=1.22, metrics/iou=0.732, metrics/grad_norm=5]
Epoch 22: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=1.6, loss/cls=0.368, loss/reg=1.23, metrics/iou=0.709, metrics/grad_norm=5]
Epoch 23: 100%|██████████| 750/750 [04:21<00:00,  2.86it/s, loss/total=1.67, loss/cls=0.353, loss/reg=1.32, metrics/iou=0.7, metrics/grad_norm=5]
Epoch 24: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=1.98, loss/cls=0.39, loss/reg=1.59, metrics/iou=0.706, metrics/grad_norm=5]
Epoch 25: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=2.05, loss/cls=0.318, loss/reg=1.73, metrics/iou=0.608, metrics/grad_norm=5]
[Validation] loss=2.3699  cls=0.4482  reg=1.9217  IoU=0.6409
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.32s).
Accumulating evaluation results...
DONE (t=0.50s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.108
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.211
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.090
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.045
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.097
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.203
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.148
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.214
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.223
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.099
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.167
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.347
[Validation] mAP=0.1080
✅ New best model saved (epoch=25, mAP=0.1080) -> /content/checkpoints_Exp1_Main_Proposed/best_checkpoint.pth
[Best so far] epoch=25  mAP=0.1080

Epoch 26: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=2.03, loss/cls=0.458, loss/reg=1.57, metrics/iou=0.747, metrics/grad_norm=5]
Epoch 27: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=1.63, loss/cls=0.281, loss/reg=1.35, metrics/iou=0.71, metrics/grad_norm=5]
Epoch 28: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=1.98, loss/cls=0.386, loss/reg=1.59, metrics/iou=0.746, metrics/grad_norm=5]
Epoch 29: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=1.63, loss/cls=0.285, loss/reg=1.34, metrics/iou=0.719, metrics/grad_norm=5]
Epoch 30: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=0.795, loss/cls=0.296, loss/reg=0.499, metrics/iou=0.864, metrics/grad_norm=5]
[Validation] loss=2.2937  cls=0.4025  reg=1.8912  IoU=0.6475
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.37s).
Accumulating evaluation results...
DONE (t=0.50s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.121
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.238
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.107
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.053
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.101
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.196
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.135
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.204
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.214
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.089
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.184
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.312
[Validation] mAP=0.1208
✅ New best model saved (epoch=30, mAP=0.1208) -> /content/checkpoints_Exp1_Main_Proposed/best_checkpoint.pth
[Best so far] epoch=30  mAP=0.1208

Epoch 31: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=0.97, loss/cls=0.286, loss/reg=0.684, metrics/iou=0.809, metrics/grad_norm=5]
Epoch 32: 100%|██████████| 750/750 [04:21<00:00,  2.86it/s, loss/total=1.52, loss/cls=0.37, loss/reg=1.15, metrics/iou=0.77, metrics/grad_norm=5]
Epoch 33: 100%|██████████| 750/750 [04:21<00:00,  2.86it/s, loss/total=1.33, loss/cls=0.344, loss/reg=0.984, metrics/iou=0.755, metrics/grad_norm=5]
Epoch 34: 100%|██████████| 750/750 [04:21<00:00,  2.86it/s, loss/total=1.13, loss/cls=0.303, loss/reg=0.824, metrics/iou=0.765, metrics/grad_norm=5]
Epoch 35: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=0.797, loss/cls=0.199, loss/reg=0.597, metrics/iou=0.837, metrics/grad_norm=5]
[Validation] loss=2.3080  cls=0.3967  reg=1.9113  IoU=0.6426
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.37s).
Accumulating evaluation results...
DONE (t=0.49s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.155
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.298
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.137
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.056
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.114
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.286
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.158
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.241
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.252
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.090
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.219
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.400
[Validation] mAP=0.1547
✅ New best model saved (epoch=35, mAP=0.1547) -> /content/checkpoints_Exp1_Main_Proposed/best_checkpoint.pth
[Best so far] epoch=35  mAP=0.1547

Epoch 36: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=1.2, loss/cls=0.29, loss/reg=0.909, metrics/iou=0.79, metrics/grad_norm=5]
Epoch 37: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=1.19, loss/cls=0.254, loss/reg=0.939, metrics/iou=0.743, metrics/grad_norm=5]
Epoch 38: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=1.22, loss/cls=0.368, loss/reg=0.856, metrics/iou=0.762, metrics/grad_norm=5]
Epoch 39: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=0.789, loss/cls=0.194, loss/reg=0.595, metrics/iou=0.851, metrics/grad_norm=5]
Epoch 40: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=0.95, loss/cls=0.262, loss/reg=0.688, metrics/iou=0.842, metrics/grad_norm=5]
[Validation] loss=2.2393  cls=0.3862  reg=1.8531  IoU=0.6518
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.33s).
Accumulating evaluation results...
DONE (t=0.50s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.169
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.319
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.164
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.074
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.123
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.315
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.162
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.250
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.266
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.118
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.225
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.440
[Validation] mAP=0.1694
✅ New best model saved (epoch=40, mAP=0.1694) -> /content/checkpoints_Exp1_Main_Proposed/best_checkpoint.pth
[Best so far] epoch=40  mAP=0.1694

Epoch 41: 100%|██████████| 750/750 [04:24<00:00,  2.84it/s, loss/total=1.15, loss/cls=0.295, loss/reg=0.856, metrics/iou=0.772, metrics/grad_norm=5]
Epoch 42: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=1.25, loss/cls=0.284, loss/reg=0.963, metrics/iou=0.79, metrics/grad_norm=5]
Epoch 43: 100%|██████████| 750/750 [04:21<00:00,  2.86it/s, loss/total=1.22, loss/cls=0.299, loss/reg=0.922, metrics/iou=0.728, metrics/grad_norm=5]
Epoch 44: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=1.57, loss/cls=0.256, loss/reg=1.31, metrics/iou=0.712, metrics/grad_norm=5]
Epoch 45: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=1.35, loss/cls=0.254, loss/reg=1.1, metrics/iou=0.734, metrics/grad_norm=5]
[Validation] loss=2.2382  cls=0.3780  reg=1.8602  IoU=0.6513
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.34s).
Accumulating evaluation results...
DONE (t=0.51s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.181
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.332
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.168
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.082
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.163
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.320
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.170
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.273
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.290
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.115
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.277
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.453
[Validation] mAP=0.1807
✅ New best model saved (epoch=45, mAP=0.1807) -> /content/checkpoints_Exp1_Main_Proposed/best_checkpoint.pth
[Best so far] epoch=45  mAP=0.1807

Epoch 46: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=0.968, loss/cls=0.179, loss/reg=0.789, metrics/iou=0.831, metrics/grad_norm=5]
Epoch 47: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=1.16, loss/cls=0.221, loss/reg=0.935, metrics/iou=0.733, metrics/grad_norm=5]
Epoch 48: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=0.881, loss/cls=0.214, loss/reg=0.667, metrics/iou=0.816, metrics/grad_norm=5]
Epoch 49: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=1.01, loss/cls=0.21, loss/reg=0.8, metrics/iou=0.806, metrics/grad_norm=5]
[Validation] loss=2.3169  cls=0.3740  reg=1.9429  IoU=0.6420
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.36s).
Accumulating evaluation results...
DONE (t=0.51s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.196
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.353
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.182
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.082
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.146
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.371
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.196
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.299
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.313
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.131
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.282
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.488
[Validation] mAP=0.1958
✅ New best model saved (epoch=49, mAP=0.1958) -> /content/checkpoints_Exp1_Main_Proposed/best_checkpoint.pth
[Best so far] epoch=49  mAP=0.1958

✅ Finished Exp1_Main_Proposed. Best validation target mAP: 0.1958
"""

# Process the string
extractor = LogExtractor()
structured_data = extractor.parse(raw_log_string)

# Save directly to JSON
# with open("/content/structured_metrics.json", "w") as f:
#     json.dump(structured_data, f, indent=4)
# print("✅ JSON file created successfully at /content/structured_metrics.json")