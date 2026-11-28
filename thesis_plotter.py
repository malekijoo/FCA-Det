import os
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# ACTIVE IMPORTS
# ==========================================
# These assume your files are named log_extractor.py, robust_ablation_extractor.py, etc.
from log_extractor_ablation import RobustAblationExtractor as log_extractor_ablation_extractor
from log_extractor_ablation import raw_log_string as log_extractor_ablation_raw_log_string

from log_extractor_first_experiment import LogExtractor as log_extractor_first_experiment_extractor
from log_extractor_first_experiment import raw_log_string as log_extractor_first_experiment_raw_log_string


from log_extractor_vanilla import LogExtractor as log_extractor_vanilla_extractor
from log_extractor_vanilla import raw_log_string as log_extractor_vanilla_raw_log_string


class ThesisPlotter:
    def __init__(self, data_dict, output_dir="thesis_figures"):
        self.data = data_dict
        self.output_dir = output_dir
        
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
            
        self._set_publication_style()

    def _set_publication_style(self):
        plt.style.use('seaborn-v0_8-whitegrid')
        plt.rcParams.update({
            "font.family": "serif",
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 14,
            "legend.fontsize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "lines.linewidth": 2.0,
            "lines.markersize": 6,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.format": "pdf"
        })
        self.palette = sns.color_palette("colorblind")

    def plot_map_comparison(self, filename="mAP_comparison.pdf"):
        """Plots validation mAP across all scenarios."""
        fig, ax = plt.subplots(figsize=(8, 5))
        
        for idx, (scenario, metrics) in enumerate(self.data.items()):
            epochs = []
            maps = []
            for epoch_str, epoch_data in metrics.get("epochs", {}).items():
                val_data = epoch_data.get("val", {})
                map_val = val_data.get("mAP_summary", val_data.get("mAP", None))
                if map_val is not None:
                    epochs.append(int(epoch_str))
                    maps.append(map_val)
                    
            if epochs:
                epochs, maps = zip(*sorted(zip(epochs, maps)))
                ax.plot(epochs, maps, marker='o', label=scenario, color=self.palette[idx % len(self.palette)])

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation mAP")
        ax.set_title("Validation mAP Comparison Across Scenarios")
        ax.legend(loc='best', frameon=True, edgecolor='black')
        
        output_path = os.path.join(self.output_dir, filename)
        plt.savefig(output_path)
        plt.close()
        print(f"✅ Saved mAP comparison to: {output_path}")

    def plot_cross_scenario_comparison(self, metric_key, split='train'):
        """
        Dynamically plots a specific metric (e.g., loss_cls, iou) across all scenarios.
        """
        fig, ax = plt.subplots(figsize=(8, 5))
        has_data = False
        
        for idx, (scenario, metrics) in enumerate(self.data.items()):
            epochs = []
            vals = []
            
            for epoch_str, epoch_data in metrics.get("epochs", {}).items():
                split_data = epoch_data.get(split, {})
                val = split_data.get(metric_key)
                
                if val is not None:
                    epochs.append(int(epoch_str))
                    vals.append(val)
                    
            if epochs:
                has_data = True
                epochs, vals = zip(*sorted(zip(epochs, vals)))
                ax.plot(epochs, vals, marker='o', label=scenario, color=self.palette[idx % len(self.palette)])

        if not has_data:
            plt.close()
            return

        # Formatting titles and labels for publication
        formatted_metric = metric_key.replace('_', ' ').title()
        formatted_metric = formatted_metric.replace('Iou', 'IoU') # Capitalization fix
        
        ax.set_xlabel("Epoch")
        ax.set_ylabel(f"{split.capitalize()} {formatted_metric}")
        ax.set_title(f"{split.capitalize()} {formatted_metric} Comparison")
        ax.legend(loc='best', frameon=True, edgecolor='black')
        
        filename = f"comparison_{split}_{metric_key}.pdf"
        output_path = os.path.join(self.output_dir, filename)
        plt.savefig(output_path)
        plt.close()
        print(f"✅ Saved {formatted_metric} ({split}) comparison to: {output_path}")

    def plot_loss_curves_internal(self, scenario_name, filename=None):
        """Plots Training vs Validation Total Loss for a single specific scenario."""
        if scenario_name not in self.data:
            return

        fig, ax = plt.subplots(figsize=(8, 5))
        epochs, train_loss, val_loss = [], [], []

        for epoch_str, epoch_data in self.data[scenario_name].get("epochs", {}).items():
            t_loss = epoch_data.get("train", {}).get("loss_total")
            v_loss = epoch_data.get("val", {}).get("loss_total")
            
            if t_loss is not None and v_loss is not None:
                epochs.append(int(epoch_str))
                train_loss.append(t_loss)
                val_loss.append(v_loss)

        if epochs:
            epochs, train_loss, val_loss = zip(*sorted(zip(epochs, train_loss, val_loss)))
            
            ax.plot(epochs, train_loss, marker='s', linestyle='-', label='Train Loss', color=self.palette[0])
            ax.plot(epochs, val_loss, marker='^', linestyle='--', label='Validation Loss', color=self.palette[1])

            ax.set_xlabel("Epoch")
            ax.set_ylabel("Total Loss")
            ax.set_title(f"Training and Validation Loss: {scenario_name}")
            ax.legend(loc='upper right', frameon=True, edgecolor='black')
            
            if filename is None:
                filename = f"internal_loss_{scenario_name.replace(' ', '_')}.pdf"
            output_path = os.path.join(self.output_dir, filename)
            plt.savefig(output_path)
            plt.close()
            print(f"✅ Saved internal loss curve for {scenario_name} to: {output_path}")

    def generate_all_plots(self):
        """Executes the full suite of plots for the thesis."""
        print("📊 Generating Thesis Plots...")
        
        # 1. Custom Validation mAP comparison
        self.plot_map_comparison()
        
        # 2. Cross-scenario comparisons for all individual training metrics
        metrics_to_compare = ['loss_total', 'loss_cls', 'loss_reg', 'iou', 'grad_norm']
        for metric in metrics_to_compare:
            self.plot_cross_scenario_comparison(metric_key=metric, split='train')
            
            # If you also have these metrics in the validation split, you can uncomment below:
            # self.plot_cross_scenario_comparison(metric_key=metric, split='val')
        
        # 3. Internal Train vs Val comparisons for each scenario independently
        for scenario in self.data.keys():
            self.plot_loss_curves_internal(scenario)
            
        print("🎉 All comparative plots generated successfully.")

# ==========================================
# FULL IN-MEMORY EXECUTION PIPELINE
# ==========================================
if __name__ == "__main__":
    
    print("🔄 Initializing extractors and loading logs into RAM...")
    
    # # 1. Read the raw text logs into strings
    # # Ensure these .txt files exist in your folder, or change the names here.
    # with open("log_1.txt", "r", encoding="utf-8") as f:
    #     log_string_1 = f.read()
        
    # with open("log_2.txt", "r", encoding="utf-8") as f:
    #     log_string_2 = f.read()
        
    # with open("log_3.txt", "r", encoding="utf-8") as f:
    #     log_string_3 = f.read()
    
    # 2. Instantiate the extractors with the raw log strings
    extractor_1 = log_extractor_ablation_extractor()
    extractor_2 = log_extractor_first_experiment_extractor()
    extractor_3 = log_extractor_vanilla_extractor()
    
    # 3. Parse the logs directly into RAM (as Python dictionaries)
    dict_1 = extractor_1.parse(log_extractor_ablation_raw_log_string) 
    dict_2 = extractor_2.parse(log_extractor_first_experiment_raw_log_string)
    dict_3 = extractor_3.parse(log_extractor_vanilla_raw_log_string)
    
    # 4. Combine the dictionaries into a single master payload
    combined_memory_data = {}
    combined_memory_data.update(dict_1)
    combined_memory_data.update(dict_2)
    combined_memory_data.update(dict_3)
    
    # 5. Pass the combined RAM dictionary directly to the Plotter
    plotter = ThesisPlotter(data_dict=combined_memory_data, output_dir="thesis_figures")
    plotter.generate_all_plots()