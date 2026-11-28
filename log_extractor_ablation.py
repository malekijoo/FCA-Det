import re
import json

class RobustAblationExtractor:
    def __init__(self):
        # Compiled patterns for efficiency
        self.patterns = {
            "scenario": re.compile(r"(?:EXECUTING DATA SCENARIO|PROCESSING ABLATION PIPELINE TIER):\s+([A-Za-z0-9_]+)"),
            "train": re.compile(r"Epoch\s+(\d+):.*?loss/total=([\d.]+).*?loss/cls=([\d.]+).*?loss/reg=([\d.]+).*?metrics/iou=([\d.]+).*?metrics/grad_norm=([\d.]+)"),
            "val_loss": re.compile(r"\[Validation\]\s+loss=([\d.]+)\s+cls=([\d.]+)\s+reg=([\d.]+)\s+IoU=([\d.]+)"),
            "ap_all": re.compile(r"Average Precision\s+\(AP\)\s+@\[ IoU=0\.50:0\.95\s+\|\s+area=\s+all\s+\|\s+maxDets=100\s+\]\s+=\s+([\d.]+)"),
            "val_map_summary": re.compile(r"\[Validation\]\s+mAP=([\d.]+)"),
            "best_model": re.compile(r"\[Best so far\]\s+epoch=(\d+)\s+mAP=([\d.]+)")
        }

    def parse(self, log_content):
        """Processes any string input representing the log."""
        data = {}
        current_scenario = None
        current_epoch = None

        for line in log_content.splitlines():
            # Update scenario context
            match_scenario = self.patterns["scenario"].search(line)
            if match_scenario:
                current_scenario = match_scenario.group(1)
                data[current_scenario] = {"best_epoch": None, "best_mAP": None, "epochs": {}}
                continue

            if not current_scenario: continue

            # Extract metrics
            self._update_training_data(line, data[current_scenario])
            self._update_validation_data(line, data[current_scenario])
            self._update_best_metrics(line, data[current_scenario])

        return data

    def _update_training_data(self, line, scenario_dict):
        match = self.patterns["train"].search(line)
        if match:
            epoch = int(match.group(1))
            scenario_dict["epochs"][epoch] = {
                "train": {"loss_total": float(match.group(2)), "loss_cls": float(match.group(3)), 
                          "loss_reg": float(match.group(4)), "iou": float(match.group(5)), "grad_norm": float(match.group(6))},
                "val": {}
            }

    def _update_validation_data(self, line, scenario_dict):
        # Logic to append val metrics to the most recent epoch
        recent_epoch = max(scenario_dict["epochs"].keys()) if scenario_dict["epochs"] else None
        if recent_epoch is None: return

        match_loss = self.patterns["val_loss"].search(line)
        if match_loss:
            scenario_dict["epochs"][recent_epoch]["val"].update({
                "loss_total": float(match_loss.group(1)), "loss_cls": float(match_loss.group(2)),
                "loss_reg": float(match_loss.group(3)), "iou": float(match_loss.group(4))
            })
            
        match_map = self.patterns["val_map_summary"].search(line)
        if match_map:
            scenario_dict["epochs"][recent_epoch]["val"]["mAP"] = float(match_map.group(1))

    def _update_best_metrics(self, line, scenario_dict):
        match = self.patterns["best_model"].search(line)
        if match:
            scenario_dict["best_epoch"] = int(match.group(1))
            scenario_dict["best_mAP"] = float(match.group(2))

# ==========================================
# USAGE EXAMPLE (No raw text pasted here)
# ==========================================



raw_log_string = """==================================================
🔎 PROCESSING ABLATION PIPELINE TIER: Exp1_Main_Proposed
==================================================
🔗 Source runtime files found for Exp1_Main_Proposed. Linking logs automatically to protect compute window.
✅ Source and destination paths are identical. Skipping copy operation.

==================================================
🔎 PROCESSING ABLATION PIPELINE TIER: Exp2_Ablation_NoCenter
==================================================
Epoch 0: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=5.68, loss/cls=0.502, loss/reg=5.18, metrics/iou=0.581, metrics/grad_norm=5]
[Validation] loss=4.9582  cls=0.6145  reg=4.3437  IoU=0.5178
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.33s).
Accumulating evaluation results...
DONE (t=0.47s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.002
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.006
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.001
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.001
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.001
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.006
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.005
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.007
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.008
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.001
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.005
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.015
[Validation] mAP=0.0022
✅ New best model saved (epoch=0, mAP=0.0022) -> /content/checkpoints_Exp2_Ablation_NoCenter/best_checkpoint.pth
[Best so far] epoch=0  mAP=0.0022

Epoch 1: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=5.09, loss/cls=0.486, loss/reg=4.6, metrics/iou=0.482, metrics/grad_norm=5]
Epoch 2: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=3.27, loss/cls=0.499, loss/reg=2.77, metrics/iou=0.558, metrics/grad_norm=5]
Epoch 3: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=4.67, loss/cls=0.49, loss/reg=4.18, metrics/iou=0.601, metrics/grad_norm=5]
Epoch 4: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=4.43, loss/cls=0.627, loss/reg=3.8, metrics/iou=0.571, metrics/grad_norm=5]
Epoch 5: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=4.78, loss/cls=0.479, loss/reg=4.3, metrics/iou=0.512, metrics/grad_norm=5]
[Validation] loss=4.2131  cls=0.5258  reg=3.6873  IoU=0.5646
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.32s).
Accumulating evaluation results...
DONE (t=0.45s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.008
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.016
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.006
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.002
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.005
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.023
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.014
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.019
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.021
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.003
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.012
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.048
[Validation] mAP=0.0075
✅ New best model saved (epoch=5, mAP=0.0075) -> /content/checkpoints_Exp2_Ablation_NoCenter/best_checkpoint.pth
[Best so far] epoch=5  mAP=0.0075

Epoch 6: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=4.02, loss/cls=0.406, loss/reg=3.62, metrics/iou=0.588, metrics/grad_norm=5]
Epoch 7: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=4.29, loss/cls=0.477, loss/reg=3.81, metrics/iou=0.576, metrics/grad_norm=5]
Epoch 8: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=4.08, loss/cls=0.43, loss/reg=3.65, metrics/iou=0.648, metrics/grad_norm=5]
Epoch 9: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=3.48, loss/cls=0.442, loss/reg=3.04, metrics/iou=0.608, metrics/grad_norm=5]
Epoch 10: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=3.38, loss/cls=0.356, loss/reg=3.02, metrics/iou=0.705, metrics/grad_norm=5]
[Validation] loss=3.7644  cls=0.4730  reg=3.2914  IoU=0.5958
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.35s).
Accumulating evaluation results...
DONE (t=0.48s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.014
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.031
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.012
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.008
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.010
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.024
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.029
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.044
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.048
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.013
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.042
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.065
[Validation] mAP=0.0142
✅ New best model saved (epoch=10, mAP=0.0142) -> /content/checkpoints_Exp2_Ablation_NoCenter/best_checkpoint.pth
[Best so far] epoch=10  mAP=0.0142

Epoch 11: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=4.17, loss/cls=0.515, loss/reg=3.65, metrics/iou=0.567, metrics/grad_norm=5]
Epoch 12: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=3.97, loss/cls=0.581, loss/reg=3.38, metrics/iou=0.553, metrics/grad_norm=5]
Epoch 13: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=3.74, loss/cls=0.508, loss/reg=3.23, metrics/iou=0.673, metrics/grad_norm=5]
Epoch 14: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=3.12, loss/cls=0.311, loss/reg=2.81, metrics/iou=0.63, metrics/grad_norm=5]
Epoch 15: 100%|██████████| 750/750 [04:21<00:00,  2.86it/s, loss/total=3.29, loss/cls=0.44, loss/reg=2.85, metrics/iou=0.631, metrics/grad_norm=5]
[Validation] loss=3.7277  cls=0.4510  reg=3.2767  IoU=0.5897
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.37s).
Accumulating evaluation results...
DONE (t=0.50s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.021
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.049
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.015
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.004
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.017
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.051
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.046
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.065
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.071
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.017
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.049
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.144
[Validation] mAP=0.0213
✅ New best model saved (epoch=15, mAP=0.0213) -> /content/checkpoints_Exp2_Ablation_NoCenter/best_checkpoint.pth
[Best so far] epoch=15  mAP=0.0213

Epoch 16: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=3.16, loss/cls=0.432, loss/reg=2.73, metrics/iou=0.615, metrics/grad_norm=5]
Epoch 17: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=1.95, loss/cls=0.341, loss/reg=1.61, metrics/iou=0.753, metrics/grad_norm=5]
Epoch 18: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=1.67, loss/cls=0.386, loss/reg=1.28, metrics/iou=0.771, metrics/grad_norm=5]
Epoch 19: 100%|██████████| 750/750 [04:21<00:00,  2.86it/s, loss/total=2.55, loss/cls=0.557, loss/reg=1.99, metrics/iou=0.734, metrics/grad_norm=5]
Epoch 20: 100%|██████████| 750/750 [04:21<00:00,  2.86it/s, loss/total=3.07, loss/cls=0.364, loss/reg=2.71, metrics/iou=0.625, metrics/grad_norm=5]
[Validation] loss=3.4431  cls=0.4174  reg=3.0256  IoU=0.6186
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.40s).
Accumulating evaluation results...
DONE (t=0.49s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.048
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.094
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.043
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.018
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.027
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.102
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.076
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.107
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.113
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.033
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.071
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.197
[Validation] mAP=0.0476
✅ New best model saved (epoch=20, mAP=0.0476) -> /content/checkpoints_Exp2_Ablation_NoCenter/best_checkpoint.pth
[Best so far] epoch=20  mAP=0.0476

Epoch 21: 100%|██████████| 750/750 [04:21<00:00,  2.86it/s, loss/total=2.79, loss/cls=0.354, loss/reg=2.44, metrics/iou=0.645, metrics/grad_norm=5]
Epoch 22: 100%|██████████| 750/750 [04:21<00:00,  2.86it/s, loss/total=3.73, loss/cls=0.405, loss/reg=3.32, metrics/iou=0.637, metrics/grad_norm=5]
Epoch 23: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=2.08, loss/cls=0.306, loss/reg=1.77, metrics/iou=0.724, metrics/grad_norm=5]
Epoch 24: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=3.05, loss/cls=0.453, loss/reg=2.6, metrics/iou=0.63, metrics/grad_norm=5]
Epoch 25: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=3.19, loss/cls=0.475, loss/reg=2.71, metrics/iou=0.585, metrics/grad_norm=5]
[Validation] loss=3.4763  cls=0.3979  reg=3.0784  IoU=0.6143
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.42s).
Accumulating evaluation results...
DONE (t=0.53s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.057
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.128
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.053
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.028
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.046
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.137
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.093
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.132
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.140
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.053
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.117
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.249
[Validation] mAP=0.0572
✅ New best model saved (epoch=25, mAP=0.0572) -> /content/checkpoints_Exp2_Ablation_NoCenter/best_checkpoint.pth
[Best so far] epoch=25  mAP=0.0572

Epoch 26: 100%|██████████| 750/750 [04:21<00:00,  2.86it/s, loss/total=2.3, loss/cls=0.372, loss/reg=1.93, metrics/iou=0.726, metrics/grad_norm=5]
Epoch 27: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=2.24, loss/cls=0.312, loss/reg=1.93, metrics/iou=0.704, metrics/grad_norm=5]
Epoch 28: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=1.99, loss/cls=0.274, loss/reg=1.71, metrics/iou=0.708, metrics/grad_norm=5]
Epoch 29: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=1.79, loss/cls=0.41, loss/reg=1.38, metrics/iou=0.721, metrics/grad_norm=5]
[Validation] loss=3.3526  cls=0.3810  reg=2.9716  IoU=0.6224
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.35s).
Accumulating evaluation results...
DONE (t=0.52s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.066
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.144
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.054
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.027
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.060
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.142
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.093
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.133
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.141
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.053
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.116
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.231
[Validation] mAP=0.0661
✅ New best model saved (epoch=29, mAP=0.0661) -> /content/checkpoints_Exp2_Ablation_NoCenter/best_checkpoint.pth
[Best so far] epoch=29  mAP=0.0661

✅ Finished Ablation Study Exp2_Ablation_NoCenter. Best mAP: 0.0661

==================================================
🔎 PROCESSING ABLATION PIPELINE TIER: Exp3_Baseline_HighLR
==================================================
Epoch 0: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=3.19, loss/cls=0.558, loss/reg=2.63, metrics/iou=0.545, metrics/grad_norm=5]
[Validation] loss=3.8347  cls=0.7009  reg=3.1337  IoU=0.5253
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.24s).
Accumulating evaluation results...
DONE (t=0.42s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.001
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.002
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.000
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.001
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.001
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.001
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.002
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.004
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.005
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.003
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.006
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.010
[Validation] mAP=0.0006
✅ New best model saved (epoch=0, mAP=0.0006) -> /content/checkpoints_Exp3_Baseline_HighLR/best_checkpoint.pth
[Best so far] epoch=0  mAP=0.0006

Epoch 1: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=3.68, loss/cls=0.815, loss/reg=2.87, metrics/iou=0.493, metrics/grad_norm=5]
Epoch 2: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=3.26, loss/cls=0.744, loss/reg=2.51, metrics/iou=0.67, metrics/grad_norm=5]
Epoch 3: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=2.77, loss/cls=0.702, loss/reg=2.07, metrics/iou=0.598, metrics/grad_norm=5]
Epoch 4: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=2.99, loss/cls=0.551, loss/reg=2.43, metrics/iou=0.575, metrics/grad_norm=5]
Epoch 5: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=2.92, loss/cls=0.686, loss/reg=2.23, metrics/iou=0.517, metrics/grad_norm=5]
[Validation] loss=3.1036  cls=0.6263  reg=2.4773  IoU=0.5717
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.28s).
Accumulating evaluation results...
DONE (t=0.49s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.005
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.014
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.003
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.001
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.006
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.016
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.009
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.014
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.017
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.008
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.017
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.032
[Validation] mAP=0.0054
✅ New best model saved (epoch=5, mAP=0.0054) -> /content/checkpoints_Exp3_Baseline_HighLR/best_checkpoint.pth
[Best so far] epoch=5  mAP=0.0054

Epoch 6: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=3.28, loss/cls=0.744, loss/reg=2.54, metrics/iou=0.597, metrics/grad_norm=5]
Epoch 7: 100%|██████████| 750/750 [04:21<00:00,  2.86it/s, loss/total=2.56, loss/cls=0.519, loss/reg=2.04, metrics/iou=0.619, metrics/grad_norm=5]
Epoch 8: 100%|██████████| 750/750 [04:22<00:00,  2.86it/s, loss/total=2.05, loss/cls=0.652, loss/reg=1.4, metrics/iou=0.754, metrics/grad_norm=5]
Epoch 9: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=2.35, loss/cls=0.625, loss/reg=1.72, metrics/iou=0.67, metrics/grad_norm=5]
Epoch 10: 100%|██████████| 750/750 [04:21<00:00,  2.87it/s, loss/total=2.33, loss/cls=0.56, loss/reg=1.77, metrics/iou=0.644, metrics/grad_norm=5]
[Validation] loss=2.7358  cls=0.5641  reg=2.1717  IoU=0.6131
Loading and preparing results...
DONE (t=0.02s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=1.38s).
Accumulating evaluation results...
DONE (t=0.51s).
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.021
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.047
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.011
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.008
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.019
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.044
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.037
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.058
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.062
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.035
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.045
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.095
[Validation] mAP=0.0210
✅ New best model saved (epoch=10, mAP=0.0210) -> /content/checkpoints_Exp3_Baseline_HighLR/best_checkpoint.pth
[Best so far] epoch=10  mAP=0.0210"""





extractor = RobustAblationExtractor()

structured_data = extractor.parse(raw_log_string)
print("asd")
# Example: How to use it with a file
# with open('path/to/your/experiment.log', 'r') as f:
#     results = extractor.parse_log(f.read())
#     print(json.dumps(results, indent=2))