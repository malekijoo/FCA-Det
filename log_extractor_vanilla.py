import os
import re
import json

class LogExtractor:
    def __init__(self):
        # 1. Pre-compile Regex Patterns adapted for the Vanilla DINOv2 log format
        self.patterns = {
            # Matches: "=== Setting up Level 7: Vanilla DINOv2 Baseline (Thesis Target) ==="
            "scenario": re.compile(r"===\s*Setting up(?: Level \d+:)?\s*(.*?)\s*==="),
            
            # Using non-greedy (.*?) so it safely stops at the exact metric value
            "train": re.compile(r"Epoch\s+(\d+):.*?loss/total=([\d.]+).*?loss/cls=([\d.]+).*?loss/reg=([\d.]+).*?metrics/iou=([\d.]+).*?metrics/grad_norm=([\d.]+)"),
            
            # Validation losses inline with tqdm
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
        current_scenario = "Default_Scenario"
        current_epoch = None

        # Process line by line, evaluating ALL regexes per line to handle merged tqdm outputs
        for line in log_string.splitlines():
            
            # --- Scenario Context Detection ---
            match_scenario = self.patterns["scenario"].search(line)
            if match_scenario:
                current_scenario = match_scenario.group(1).strip()
                current_epoch = None # Reset epoch tracker for new scenario
                if current_scenario not in data:
                    data[current_scenario] = {
                        "best_epoch": None,
                        "best_mAP": None,
                        "epochs": {}
                    }

            # --- Global Best Tracker ---
            # Evaluated before train metrics to safely catch previous epoch's best 
            # if it's concatenated with the next epoch's start
            match_best = self.patterns["best_model"].search(line)
            if match_best:
                # Ensure dictionary exists even if scenario header was missed
                if current_scenario not in data:
                    data[current_scenario] = {"best_epoch": None, "best_mAP": None, "epochs": {}}
                data[current_scenario]["best_epoch"] = int(match_best.group(1))
                data[current_scenario]["best_mAP"] = float(match_best.group(2))

            # --- Training Metrics Detection ---
            match_train = self.patterns["train"].search(line)
            if match_train:
                current_epoch = int(match_train.group(1))
                
                if current_scenario not in data:
                    data[current_scenario] = {"best_epoch": None, "best_mAP": None, "epochs": {}}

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
            if match_val and current_epoch is not None:
                data[current_scenario]["epochs"][current_epoch]["val"].update({
                    "loss_total": float(match_val.group(1)),
                    "loss_cls": float(match_val.group(2)),
                    "loss_reg": float(match_val.group(3)),
                    "iou": float(match_val.group(4))
                })

            # --- COCO Evaluation Metrics ---
            match_ap_all = self.patterns["ap_all"].search(line)
            if match_ap_all and current_epoch is not None:
                data[current_scenario]["epochs"][current_epoch]["val"]["AP_0.50_0.95"] = float(match_ap_all.group(1))

            match_ap_50 = self.patterns["ap_50"].search(line)
            if match_ap_50 and current_epoch is not None:
                data[current_scenario]["epochs"][current_epoch]["val"]["AP_0.50"] = float(match_ap_50.group(1))

            match_ap_75 = self.patterns["ap_75"].search(line)
            if match_ap_75 and current_epoch is not None:
                data[current_scenario]["epochs"][current_epoch]["val"]["AP_0.75"] = float(match_ap_75.group(1))

            match_val_summary = self.patterns["val_map_summary"].search(line)
            if match_val_summary and current_epoch is not None:
                data[current_scenario]["epochs"][current_epoch]["val"]["mAP_summary"] = float(match_val_summary.group(1))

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





raw_log_string = """=== Setting up Level 7: Vanilla DINOv2 Baseline (Thesis Target) ===
🚀 Training Vanilla Baseline Model on 10% Low-Data Regime for 3 fast tokens-saving epochs...
Epoch 0: 100%|██████████| 75/75 [00:20<00:00,  3.59it/s, loss/total=4.27, loss/cls=0.956, loss/reg=3.31, metrics/iou=0.533, metrics/grad_norm=5]
[Validation] loss=4.1329  cls=0.8726  reg=3.2603  IoU=0.4999
Loading and preparing results...
DONE (t=0.03s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.23s).
Accumulating evaluation results...
DONE (t=0.39s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.001
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.002
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.000
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.001
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.000
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.002
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.001
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.002
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.003
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.002
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.003
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.006
[Validation] mAP=0.0005
✅ New best model saved (epoch=0, mAP=0.0005) -> /content/checkpoints_Exp0_Vanilla_Baseline/best_checkpoint.pth
[Best so far] epoch=0  mAP=0.0005

Epoch 1: 100%|██████████| 75/75 [00:20<00:00,  3.61it/s, loss/total=3.75, loss/cls=0.818, loss/reg=2.93, metrics/iou=0.507, metrics/grad_norm=5]
[Validation] loss=3.7060  cls=0.7562  reg=2.9498  IoU=0.5269
Loading and preparing results...
DONE (t=0.03s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.22s).
Accumulating evaluation results...
DONE (t=0.42s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.002
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.006
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.000
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.001
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.002
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.004
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.001
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.004
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.005
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.002
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.008
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.010
[Validation] mAP=0.0018
✅ New best model saved (epoch=1, mAP=0.0018) -> /content/checkpoints_Exp0_Vanilla_Baseline/best_checkpoint.pth
[Best so far] epoch=1  mAP=0.0018

Epoch 2: 100%|██████████| 75/75 [00:20<00:00,  3.60it/s, loss/total=3.88, loss/cls=0.515, loss/reg=3.36, metrics/iou=0.445, metrics/grad_norm=5]
[Validation] loss=3.5903  cls=0.6893  reg=2.9010  IoU=0.5319
Loading and preparing results...
DONE (t=0.03s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.28s).
Accumulating evaluation results...
DONE (t=0.42s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.004
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.013
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.002
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.001
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.005
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.012
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.004
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.009
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.011
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.003
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.016
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.025
[Validation] mAP=0.0040
✅ New best model saved (epoch=2, mAP=0.0040) -> /content/checkpoints_Exp0_Vanilla_Baseline/best_checkpoint.pth
[Best so far] epoch=2  mAP=0.0040

Epoch 3: 100%|██████████| 75/75 [00:20<00:00,  3.60it/s, loss/total=3.96, loss/cls=0.75, loss/reg=3.21, metrics/iou=0.581, metrics/grad_norm=5]
[Validation] loss=3.4718  cls=0.6559  reg=2.8160  IoU=0.5415
Loading and preparing results...
DONE (t=0.03s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.31s).
Accumulating evaluation results...
DONE (t=0.43s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.007
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.019
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.005
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.002
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.007
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.018
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.007
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.012
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.014
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.005
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.019
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.025
[Validation] mAP=0.0066
✅ New best model saved (epoch=3, mAP=0.0066) -> /content/checkpoints_Exp0_Vanilla_Baseline/best_checkpoint.pth
[Best so far] epoch=3  mAP=0.0066

Epoch 4: 100%|██████████| 75/75 [00:20<00:00,  3.61it/s, loss/total=3.45, loss/cls=0.537, loss/reg=2.91, metrics/iou=0.495, metrics/grad_norm=5]
[Validation] loss=3.4541  cls=0.6316  reg=2.8225  IoU=0.5333
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=3.68s).
Accumulating evaluation results...
DONE (t=0.43s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.009
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.026
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.005
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.001
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.008
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.027
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.010
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.019
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.021
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.004
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.021
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.041
[Validation] mAP=0.0090
✅ New best model saved (epoch=4, mAP=0.0090) -> /content/checkpoints_Exp0_Vanilla_Baseline/best_checkpoint.pth
[Best so far] epoch=4  mAP=0.0090

Epoch 5: 100%|██████████| 75/75 [00:20<00:00,  3.61it/s, loss/total=2.96, loss/cls=0.478, loss/reg=2.48, metrics/iou=0.628, metrics/grad_norm=5]
[Validation] loss=3.2251  cls=0.5987  reg=2.6264  IoU=0.5580
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.38s).
Accumulating evaluation results...
DONE (t=0.48s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.014
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.041
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.006
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.006
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.011
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.034
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.022
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.034
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.038
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.009
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.034
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.067
[Validation] mAP=0.0138
✅ New best model saved (epoch=5, mAP=0.0138) -> /content/checkpoints_Exp0_Vanilla_Baseline/best_checkpoint.pth
[Best so far] epoch=5  mAP=0.0138

Epoch 6: 100%|██████████| 75/75 [00:20<00:00,  3.59it/s, loss/total=3.51, loss/cls=0.585, loss/reg=2.93, metrics/iou=0.474, metrics/grad_norm=5]
[Validation] loss=3.2216  cls=0.5855  reg=2.6361  IoU=0.5541
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.40s).
Accumulating evaluation results...
DONE (t=0.47s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.017
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.048
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.009
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.006
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.014
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.042
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.027
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.036
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.040
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.010
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.033
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.081
[Validation] mAP=0.0170
✅ New best model saved (epoch=6, mAP=0.0170) -> /content/checkpoints_Exp0_Vanilla_Baseline/best_checkpoint.pth
[Best so far] epoch=6  mAP=0.0170

Epoch 7: 100%|██████████| 75/75 [00:20<00:00,  3.60it/s, loss/total=2.89, loss/cls=0.411, loss/reg=2.48, metrics/iou=0.585, metrics/grad_norm=5]
[Validation] loss=3.1503  cls=0.5667  reg=2.5835  IoU=0.5591
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.41s).
Accumulating evaluation results...
DONE (t=0.47s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.020
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.056
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.011
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.006
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.019
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.036
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.028
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.046
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.051
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.011
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.043
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.086
[Validation] mAP=0.0201
✅ New best model saved (epoch=7, mAP=0.0201) -> /content/checkpoints_Exp0_Vanilla_Baseline/best_checkpoint.pth
[Best so far] epoch=7  mAP=0.0201

Epoch 8: 100%|██████████| 75/75 [00:20<00:00,  3.60it/s, loss/total=2.62, loss/cls=0.551, loss/reg=2.07, metrics/iou=0.66, metrics/grad_norm=5]
[Validation] loss=3.1545  cls=0.5613  reg=2.5933  IoU=0.5566
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.39s).
Accumulating evaluation results...
DONE (t=0.48s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.027
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.073
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.014
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.008
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.022
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.050
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.039
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.064
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.068
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.012
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.055
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.112
[Validation] mAP=0.0268
✅ New best model saved (epoch=8, mAP=0.0268) -> /content/checkpoints_Exp0_Vanilla_Baseline/best_checkpoint.pth
[Best so far] epoch=8  mAP=0.0268

Epoch 9: 100%|██████████| 75/75 [00:20<00:00,  3.60it/s, loss/total=2.27, loss/cls=0.455, loss/reg=1.82, metrics/iou=0.628, metrics/grad_norm=5]
[Validation] loss=3.0912  cls=0.5432  reg=2.5481  IoU=0.5633
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.44s).
Accumulating evaluation results...
DONE (t=0.47s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.024
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.072
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.010
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.008
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.023
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.052
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.048
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.068
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.072
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.014
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.065
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.107
[Validation] mAP=0.0243
[Best so far] epoch=8  mAP=0.0268

Epoch 10: 100%|██████████| 75/75 [00:20<00:00,  3.61it/s, loss/total=2.91, loss/cls=0.403, loss/reg=2.51, metrics/iou=0.571, metrics/grad_norm=5]
[Validation] loss=3.0951  cls=0.5375  reg=2.5576  IoU=0.5629
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.39s).
Accumulating evaluation results...
DONE (t=0.48s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.027
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.074
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.017
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.013
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.027
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.048
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.047
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.073
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.079
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.019
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.064
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.120
[Validation] mAP=0.0270
✅ New best model saved (epoch=10, mAP=0.0270) -> /content/checkpoints_Exp0_Vanilla_Baseline/best_checkpoint.pth
[Best so far] epoch=10  mAP=0.0270

Epoch 11: 100%|██████████| 75/75 [00:20<00:00,  3.60it/s, loss/total=3.03, loss/cls=0.462, loss/reg=2.56, metrics/iou=0.586, metrics/grad_norm=5]
[Validation] loss=3.1107  cls=0.5316  reg=2.5791  IoU=0.5558
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.41s).
Accumulating evaluation results...
DONE (t=0.46s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.029
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.079
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.014
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.011
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.029
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.051
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.040
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.064
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.070
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.018
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.061
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.110
[Validation] mAP=0.0288
✅ New best model saved (epoch=11, mAP=0.0288) -> /content/checkpoints_Exp0_Vanilla_Baseline/best_checkpoint.pth
[Best so far] epoch=11  mAP=0.0288

Epoch 12: 100%|██████████| 75/75 [00:20<00:00,  3.59it/s, loss/total=2.76, loss/cls=0.459, loss/reg=2.3, metrics/iou=0.536, metrics/grad_norm=5]
[Validation] loss=3.0883  cls=0.5237  reg=2.5646  IoU=0.5616
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=3.70s).
Accumulating evaluation results...
DONE (t=0.49s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.037
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.091
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.027
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.018
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.027
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.065
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.053
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.078
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.084
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.024
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.070
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.130
[Validation] mAP=0.0373
✅ New best model saved (epoch=12, mAP=0.0373) -> /content/checkpoints_Exp0_Vanilla_Baseline/best_checkpoint.pth
[Best so far] epoch=12  mAP=0.0373

Epoch 13: 100%|██████████| 75/75 [00:20<00:00,  3.60it/s, loss/total=2.21, loss/cls=0.358, loss/reg=1.86, metrics/iou=0.545, metrics/grad_norm=5]
[Validation] loss=3.0607  cls=0.5199  reg=2.5408  IoU=0.5646
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.43s).
Accumulating evaluation results...
DONE (t=0.48s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.038
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.101
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.021
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.017
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.039
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.060
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.061
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.088
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.093
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.023
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.085
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.127
[Validation] mAP=0.0381
✅ New best model saved (epoch=13, mAP=0.0381) -> /content/checkpoints_Exp0_Vanilla_Baseline/best_checkpoint.pth
[Best so far] epoch=13  mAP=0.0381

Epoch 14: 100%|██████████| 75/75 [00:20<00:00,  3.58it/s, loss/total=2.91, loss/cls=0.588, loss/reg=2.32, metrics/iou=0.509, metrics/grad_norm=5]
[Validation] loss=3.0151  cls=0.5107  reg=2.5043  IoU=0.5699
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.43s).
Accumulating evaluation results...
DONE (t=0.49s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.038
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.105
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.020
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.017
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.040
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.067
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.060
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.088
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.094
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.026
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.091
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.142
[Validation] mAP=0.0383
✅ New best model saved (epoch=14, mAP=0.0383) -> /content/checkpoints_Exp0_Vanilla_Baseline/best_checkpoint.pth
[Best so far] epoch=14  mAP=0.0383

Epoch 15: 100%|██████████| 75/75 [00:20<00:00,  3.59it/s, loss/total=2.12, loss/cls=0.342, loss/reg=1.78, metrics/iou=0.595, metrics/grad_norm=5]
[Validation] loss=3.0560  cls=0.5226  reg=2.5333  IoU=0.5629
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.36s).
Accumulating evaluation results...
DONE (t=0.48s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.047
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.114
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.022
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.015
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.041
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.086
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.070
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.096
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.103
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.027
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.089
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.141
[Validation] mAP=0.0466
✅ New best model saved (epoch=15, mAP=0.0466) -> /content/checkpoints_Exp0_Vanilla_Baseline/best_checkpoint.pth
[Best so far] epoch=15  mAP=0.0466

Epoch 16: 100%|██████████| 75/75 [00:20<00:00,  3.58it/s, loss/total=2.26, loss/cls=0.393, loss/reg=1.87, metrics/iou=0.636, metrics/grad_norm=5]
[Validation] loss=3.0190  cls=0.5045  reg=2.5145  IoU=0.5700
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.38s).
Accumulating evaluation results...
DONE (t=0.48s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.041
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.113
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.021
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.015
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.038
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.073
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.064
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.092
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.098
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.022
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.093
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.151
[Validation] mAP=0.0409
[Best so far] epoch=15  mAP=0.0466

Epoch 17: 100%|██████████| 75/75 [00:20<00:00,  3.60it/s, loss/total=2.22, loss/cls=0.313, loss/reg=1.91, metrics/iou=0.556, metrics/grad_norm=5]
[Validation] loss=2.9925  cls=0.4977  reg=2.4948  IoU=0.5705
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.43s).
Accumulating evaluation results...
DONE (t=0.48s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.059
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.150
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.037
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.021
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.041
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.099
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.078
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.115
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.121
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.031
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.099
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.173
[Validation] mAP=0.0593
✅ New best model saved (epoch=17, mAP=0.0593) -> /content/checkpoints_Exp0_Vanilla_Baseline/best_checkpoint.pth
[Best so far] epoch=17  mAP=0.0593

Epoch 18: 100%|██████████| 75/75 [00:20<00:00,  3.60it/s, loss/total=3.02, loss/cls=0.408, loss/reg=2.61, metrics/iou=0.537, metrics/grad_norm=5]
[Validation] loss=3.0070  cls=0.4946  reg=2.5124  IoU=0.5683
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.37s).
Accumulating evaluation results...
DONE (t=0.48s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.046
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.113
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.034
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.014
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.031
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.080
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.068
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.110
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.116
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.025
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.088
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.169
[Validation] mAP=0.0457
[Best so far] epoch=17  mAP=0.0593

Epoch 19: 100%|██████████| 75/75 [00:20<00:00,  3.60it/s, loss/total=2.4, loss/cls=0.447, loss/reg=1.96, metrics/iou=0.627, metrics/grad_norm=5]
[Validation] loss=2.9900  cls=0.4927  reg=2.4973  IoU=0.5709
Loading and preparing results...
DONE (t=0.03s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.44s).
Accumulating evaluation results...
DONE (t=0.49s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.060
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.140
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.035
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.019
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.055
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.101
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.082
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.117
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.122
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.027
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.097
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.190
[Validation] mAP=0.0600
✅ New best model saved (epoch=19, mAP=0.0600) -> /content/checkpoints_Exp0_Vanilla_Baseline/best_checkpoint.pth
[Best so far] epoch=19  mAP=0.0600

Epoch 20: 100%|██████████| 75/75 [00:20<00:00,  3.59it/s, loss/total=2.35, loss/cls=0.31, loss/reg=2.04, metrics/iou=0.633, metrics/grad_norm=5]
[Validation] loss=2.9416  cls=0.4881  reg=2.4535  IoU=0.5772
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.39s).
Accumulating evaluation results...
DONE (t=0.50s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.055
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.135
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.043
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.026
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.038
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.097
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.081
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.118
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.125
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.037
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.097
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.190
[Validation] mAP=0.0554
[Best so far] epoch=19  mAP=0.0600

Epoch 21: 100%|██████████| 75/75 [00:20<00:00,  3.59it/s, loss/total=2.5, loss/cls=0.349, loss/reg=2.15, metrics/iou=0.551, metrics/grad_norm=5]
[Validation] loss=2.9398  cls=0.4914  reg=2.4484  IoU=0.5737
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.38s).
Accumulating evaluation results...
DONE (t=0.50s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.060
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.149
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.040
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.033
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.049
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.099
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.085
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.124
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.132
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.045
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.107
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.177
[Validation] mAP=0.0604
✅ New best model saved (epoch=21, mAP=0.0604) -> /content/checkpoints_Exp0_Vanilla_Baseline/best_checkpoint.pth
[Best so far] epoch=21  mAP=0.0604

Epoch 22: 100%|██████████| 75/75 [00:20<00:00,  3.57it/s, loss/total=2.55, loss/cls=0.408, loss/reg=2.14, metrics/iou=0.636, metrics/grad_norm=5]
[Validation] loss=2.9806  cls=0.4839  reg=2.4967  IoU=0.5675
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.41s).
Accumulating evaluation results...
DONE (t=0.49s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.059
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.150
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.038
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.018
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.052
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.108
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.087
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.123
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.127
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.027
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.107
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.196
[Validation] mAP=0.0594
[Best so far] epoch=21  mAP=0.0604

Epoch 23: 100%|██████████| 75/75 [00:20<00:00,  3.61it/s, loss/total=2.31, loss/cls=0.38, loss/reg=1.93, metrics/iou=0.617, metrics/grad_norm=5]
[Validation] loss=2.9540  cls=0.4853  reg=2.4688  IoU=0.5699
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.36s).
Accumulating evaluation results...
DONE (t=0.49s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.054
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.143
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.030
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.022
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.045
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.095
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.077
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.116
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.122
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.036
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.091
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.182
[Validation] mAP=0.0540
[Best so far] epoch=21  mAP=0.0604

Epoch 24: 100%|██████████| 75/75 [00:20<00:00,  3.60it/s, loss/total=2.15, loss/cls=0.302, loss/reg=1.84, metrics/iou=0.625, metrics/grad_norm=5]
[Validation] loss=2.9493  cls=0.4846  reg=2.4647  IoU=0.5706
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.40s).
Accumulating evaluation results...
DONE (t=0.49s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.060
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.165
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.036
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.018
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.052
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.111
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.076
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.118
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.125
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.030
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.101
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.212
[Validation] mAP=0.0603
[Best so far] epoch=21  mAP=0.0604

Epoch 25: 100%|██████████| 75/75 [00:20<00:00,  3.60it/s, loss/total=2.54, loss/cls=0.371, loss/reg=2.17, metrics/iou=0.609, metrics/grad_norm=5]
[Validation] loss=2.9694  cls=0.4742  reg=2.4952  IoU=0.5672
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.42s).
Accumulating evaluation results...
DONE (t=0.49s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.069
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.173
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.039
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.019
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.056
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.120
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.085
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.132
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.138
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.039
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.112
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.224
[Validation] mAP=0.0690
✅ New best model saved (epoch=25, mAP=0.0690) -> /content/checkpoints_Exp0_Vanilla_Baseline/best_checkpoint.pth
[Best so far] epoch=25  mAP=0.0690

Epoch 26: 100%|██████████| 75/75 [00:20<00:00,  3.59it/s, loss/total=2.12, loss/cls=0.344, loss/reg=1.78, metrics/iou=0.645, metrics/grad_norm=5]
[Validation] loss=2.9299  cls=0.4784  reg=2.4516  IoU=0.5744
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.34s).
Accumulating evaluation results...
DONE (t=0.51s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.065
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.173
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.031
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.024
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.055
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.103
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.083
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.128
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.133
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.036
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.126
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.197
[Validation] mAP=0.0646
[Best so far] epoch=25  mAP=0.0690

Epoch 27: 100%|██████████| 75/75 [00:20<00:00,  3.60it/s, loss/total=2.08, loss/cls=0.281, loss/reg=1.8, metrics/iou=0.612, metrics/grad_norm=5]
[Validation] loss=2.9149  cls=0.4737  reg=2.4412  IoU=0.5784
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.38s).
Accumulating evaluation results...
DONE (t=0.49s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.064
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.178
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.036
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.019
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.063
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.103
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.081
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.129
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.138
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.028
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.126
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.201
[Validation] mAP=0.0639
[Best so far] epoch=25  mAP=0.0690

Epoch 28: 100%|██████████| 75/75 [00:20<00:00,  3.59it/s, loss/total=2, loss/cls=0.314, loss/reg=1.68, metrics/iou=0.647, metrics/grad_norm=5]
[Validation] loss=2.8827  cls=0.4735  reg=2.4092  IoU=0.5755
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.39s).
Accumulating evaluation results...
DONE (t=0.48s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.064
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.160
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.031
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.028
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.057
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.108
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.089
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.132
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.137
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.045
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.113
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.214
[Validation] mAP=0.0636
[Best so far] epoch=25  mAP=0.0690

Epoch 29: 100%|██████████| 75/75 [00:20<00:00,  3.60it/s, loss/total=1.68, loss/cls=0.312, loss/reg=1.36, metrics/iou=0.657, metrics/grad_norm=5]
[Validation] loss=2.8745  cls=0.4698  reg=2.4047  IoU=0.5751
Loading and preparing results...
DONE (t=2.29s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.34s).
Accumulating evaluation results...
DONE (t=0.48s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.068
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.176
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.039
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.030
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.060
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.111
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.090
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.134
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.141
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.045
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.123
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.200
[Validation] mAP=0.0679
[Best so far] epoch=25  mAP=0.0690

✅ Baseline complete. Performance floor logs saved to: /content/logs_Exp0_Vanilla_Baseline.json
"""

# If your log is already stored in a string variable named `raw_log_string`:
# extractor = LogExtractor()
# parsed_json = extractor.parse(raw_log_string)
# print(json.dumps(parsed_json, indent=4))

# Or to read directly from a file:
extractor = LogExtractor()


structured_data = extractor.parse(raw_log_string)
print("asd")
# extractor.extract_from_file_to_json("training_log.txt", "metrics_output.json")