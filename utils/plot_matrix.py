import os
import pandas as pd
import numpy as np
from typing import Dict
from sklearn.metrics import confusion_matrix

import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# =============================================================================
# Configuration & Constants
# =============================================================================

# File Paths
# Use raw strings (r"...") for Windows paths or forward slashes
DATANAME = 'SIMSV2'
INPUT_FILE_PATH = fr'files/test_results_{DATANAME}_dptext_f_dpimg_f.csv'
OUTPUT_DIR = r'results/'

# Plot Settings
SAVE_FORMAT = 'png'  # Options: 'png', 'pdf', 'svg'
DPI = 300  # Resolution for raster formats

# Font Configuration: Globally apply Times New Roman
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'axes.unicode_minus': False,  # Fix for minus sign display
    'font.size': 14
})

# Color Palette (Aligned with LaTeX/Qwen theme)
# - deep: Used for high values in heatmaps or emphasis
# - light: Used for bars or low values
QWEN_COLORS: Dict[str, str] = {
    "deep": "#581876",  # Deep Purple (RGB: 88, 24, 118)
    "medium": "#722ED1",  # Vivid Purple (RGB: 114, 46, 209)
    "light": "#BA7EEB",  # Light Purple (RGB: 186, 126, 235)
    "highlight": "#C71585"  # Raspberry Red (RGB: 199, 21, 133)
}

# Sentiment Classes Mapping (7-Class Sentiment Analysis)
# -3: High Negative (HN) to +3: High Positive (HP)
if "SIMS" in DATANAME:
    LABELS = ['HN', 'WN', 'NT', 'WP', 'HP']
    CLASSES = [0, 1, 2, 3, 4]
else:
    LABELS = ['HN', 'N', 'WN', 'NT', 'WP', 'P', 'HP']
    CLASSES = [-3, -2, -1, 0, 1, 2, 3]


# =============================================================================
# Data Processing
# =============================================================================
def load_and_process_data(file_path):
    df = pd.read_csv(file_path)

    y_pred = df['pred'].values
    y_true = df['label'].values

    if "SIMS" in DATANAME:
        y_pred = np.clip(y_pred, -1, 1)
        y_true = np.clip(y_true, -1, 1)
        y_pred_cls = y_pred.copy()
        y_true_cls = y_true.copy()

        ms_5 = [-1.01, -0.7, -0.1, 0.1, 0.7, 1.01]
        # Apply the bucket logic
        for i in range(5):
            # i=0: Neg, i=1: Weak Neg, i=2: Neu, i=3: Weak Pos, i=4: Pos
            y_pred_cls[np.logical_and(y_pred > ms_5[i], y_pred <= ms_5[i + 1])] = i
            y_true_cls[np.logical_and(y_true > ms_5[i], y_true <= ms_5[i + 1])] = i
    else:
        y_pred_cls = np.clip(np.round(y_pred), -3, 3).astype(int)
        y_true_cls = np.clip(np.round(y_true), -3, 3).astype(int)

    return y_true_cls, y_pred_cls


# =============================================================================
# Plotting Functions
# =============================================================================
def plot_confusion_matrix(y_true, y_pred):
    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)

    plt.figure(figsize=(6, 5))

    # Define custom colormap: Light Purple -> Deep Purple
    cmap = mcolors.LinearSegmentedColormap.from_list("QwenPurples", ["#F3E5F5", QWEN_COLORS["deep"]])

    ax = sns.heatmap(cm, annot=True, fmt='d', cmap=cmap,
                     xticklabels=LABELS, yticklabels=LABELS,
                     square=True, linewidths=0.6, linecolor='white',
                     cbar_kws={"shrink": 0.8},
                     annot_kws={"fontsize": 12, "fontfamily": "Times New Roman"})

    # Axis Labels
    plt.xlabel('Predicted', fontsize=14, labelpad=10)
    plt.ylabel('Label', fontsize=14, labelpad=10)

    # Tick formatting
    plt.xticks(fontsize=16, rotation=0)
    plt.yticks(fontsize=16, rotation=0)
    plt.tight_layout()

    # Save
    save_path = os.path.join(OUTPUT_DIR, f'confusion_matrix_class7_qwen_{DATANAME}.{SAVE_FORMAT}')
    plt.savefig(save_path, format=SAVE_FORMAT, dpi=DPI, bbox_inches='tight')
    print(f"[Success] Confusion Matrix saved to: {save_path}")
    plt.close()


def plot_class_accuracy(y_true, y_pred):
    accuracies = []

    # Calculate accuracy for each specific class
    for cls in CLASSES:
        indices = np.where(y_true == cls)[0]

        if len(indices) == 0:
            accuracies.append(0.0)
        else:
            correct = np.sum(y_pred[indices] == cls)
            acc = correct / len(indices)
            accuracies.append(acc)

    plt.figure(figsize=(6, 5))

    plt.grid(axis='y', linestyle='--', alpha=0.2, color='gray', zorder=0)
    plt.bar(LABELS, accuracies,
            color=QWEN_COLORS["light"],
            width=0.6, zorder=3)

    plt.ylim(0, 1.0)
    plt.ylabel('Accuracy', fontsize=14, labelpad=10)
    plt.xlabel('Sentiment', fontsize=14, labelpad=10)

    # Tick formatting
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)
    plt.tight_layout()

    # Save
    save_path = os.path.join(OUTPUT_DIR, f'accuracy_per_class7_qwen_{DATANAME}.{SAVE_FORMAT}')
    plt.savefig(save_path, format=SAVE_FORMAT, dpi=DPI, bbox_inches='tight')
    print(f"[Success] Accuracy Plot saved to: {save_path}")
    plt.close()


# ================= 主程序 =================
if __name__ == "__main__":
    try:
        y_true, y_pred = load_and_process_data(INPUT_FILE_PATH)
        plot_confusion_matrix(y_true, y_pred)
        plot_class_accuracy(y_true, y_pred)
        print("All plots generated successfully.")
    except FileNotFoundError:
        print(f"Error: The file '{INPUT_FILE_PATH}' was not found. Please check the path.")
