import os
import pickle
import numpy as np
import pandas as pd

import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

# =============================================================================
# Configuration & Constants
# =============================================================================

DATANAME = "MOSI"

CONFIG = {
    "CACHE_DIR": "results/tsne_cache",
    "DATA_PATH_OURS": f"files/tsne_features_{DATANAME}.pkl",
    "DATA_PATH_BASELINE": f"files/tsne_baseline_features_{DATANAME}.pkl",
    "RANDOM_STATE": 42
}

# Color palette for 7-class sentiment (Preserved as requested)
if "SIMS" in DATANAME:
    VIBRANT_RAINBOW = [
        "#E74C3C",  # -3: Alizarin
        "#F1C40F",  # -1: Sunflower
        "#1ABC9C",  # 0: Turquoise
        "#3498DB",  # 1: Peter River
        "#9B59B6",  # 3: (Amethyst
    ]
    CUSTOM_LABELS = [
        "Negative",  # (-1.0, -0.7]
        "Weak Negative",  # (-0.7, -0.1]
        "Neutral",  # (-0.1, 0.1]
        "Weak Positive",  # (0.1, 0.7]
        "Positive"  # (0.7, 1.0]
    ]
else:
    VIBRANT_RAINBOW = [
        "#E74C3C",  # -3: Alizarin
        "#E67E22",  # -2: Carrot
        "#F1C40F",  # -1: Sunflower
        "#1ABC9C",  # 0: Turquoise
        "#3498DB",  # 1: Peter River
        "#2980B9",  # 2: Belize Hole
        "#9B59B6",  # 3: (Amethyst
    ]

    # Labels for the 7-class legend
    CUSTOM_LABELS = [
        "Highly Negative",  # -3
        "Negative",  # -2
        "Weak Negative",  # -1
        "Neutral",  # 0
        "Weak Positive",  # 1
        "Positive",  # 2
        "Highly Positive"  # 3
    ]

BINARY_PALETTE = {
    "Negative": "#6A5ACD",  # SlateBlue
    "Positive": "#C71585"  # MediumVioletRed
}
COLOR_NEG = BINARY_PALETTE["Negative"]
COLOR_POS = BINARY_PALETTE["Positive"]

# Font Configuration: Globally apply Times New Roman
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'axes.unicode_minus': False,  # Fix for minus sign display
    'font.size': 14
})


def compute_or_load_tsne(features,
                         filename_suffix,
                         cache_dir=CONFIG["CACHE_DIR"],
                         perplexity=30,
                         random_state=42):
    """
    Computes t-SNE projections or loads them from cache if available.
    """
    if not os.path.exists(cache_dir):
        os.makedirs(cache_dir)

    cache_path = os.path.join(cache_dir, f"tsne_coords_{filename_suffix}.npy")

    # 1. Attempt to load from cache
    if os.path.exists(cache_path):
        print(f"[Info] Loading cached t-SNE from {cache_path}...")
        tsne_results = np.load(cache_path)
        if tsne_results.shape[0] != features.shape[0]:
            print("[Warning] Cache shape mismatch! Recomputing...")
        else:
            return tsne_results

    # 2. Compute t-SNE
    print(f"[Info] Computing t-SNE for {filename_suffix} (shape: {features.shape})...")
    tsne = TSNE(n_components=2, verbose=1, perplexity=perplexity, n_iter=2000, init='pca', learning_rate='auto',
                random_state=random_state)
    tsne_results = tsne.fit_transform(features)

    # 3. Save to cache
    np.save(cache_path, tsne_results)
    print(f"[Info] Saved t-SNE result to {cache_path}")

    return tsne_results


def plot_scheme_1_7class(z_features, labels, save_name, legend=True):
    """
    Scheme 1: Visualizes the global feature distribution colored by 7 sentiment classes.
    """
    # 1. Get 2D Coordinates
    coords = compute_or_load_tsne(z_features, filename_suffix=f"{save_name}_7class", perplexity=30)

    # 2. Process Labels: Clip and round to integers [-3, 3]
    if "SIMS" in DATANAME:
        ms_5 = [-1.01, -0.7, -0.1, 0.1, 0.7, 1.01]
        # Initialize with a default value (e.g., 2 for Neutral)
        labels_mapped = np.full(labels.shape, 2, dtype=int)
        # Apply the bucket logic
        for i in range(5):
            # i=0: Neg, i=1: Weak Neg, i=2: Neu, i=3: Weak Pos, i=4: Pos
            mask = np.logical_and(labels > ms_5[i], labels <= ms_5[i + 1])
            labels_mapped[mask] = i
        hue_order_list = [0, 1, 2, 3, 4]
    else:
        labels_clamped = np.clip(labels, -3.0, 3.0)
        labels_mapped = np.round(labels_clamped).astype(int)
        hue_order_list = [-3, -2, -1, 0, 1, 2, 3]

    # 3. Create DataFrame for Seaborn
    df = pd.DataFrame({
        'x': coords[:, 0],
        'y': coords[:, 1],
        'Sentiment': labels_mapped
    })
    # Ensure categorical type for correct color mapping
    df['Sentiment'] = df['Sentiment'].astype('category')

    # 4. Plotting
    plt.figure(figsize=(10, 10))
    sns.scatterplot(
        data=df, x='x', y='y', hue='Sentiment',
        legend=False, s=300, alpha=0.8,
        edgecolor='w', linewidth=0.2,
        palette=VIBRANT_RAINBOW,
        hue_order=hue_order_list
    )

    # Clean styling: Remove axes and ticks
    plt.xlabel(None)
    plt.ylabel(None)
    # plt.xticks([])
    # plt.yticks([])
    plt.tick_params(
        axis='both',
        which='both',
        bottom=False,
        top=False,
        left=False,
        right=False,
        labelbottom=False,
        labelleft=False
    )

    if legend:
        from matplotlib.lines import Line2D
        custom_handles = [
            Line2D([0], [0], marker='o', color='w', label=lbl,
                   markerfacecolor=c, markersize=15)
            for lbl, c in zip(CUSTOM_LABELS, VIBRANT_RAINBOW)
        ]
        plt.legend(
            handles=custom_handles,
            loc='upper right',
            bbox_to_anchor=(0.98, 0.98),
            title=None,
            fontsize=20,
            frameon=True,
            facecolor='white',
            framealpha=0.85,
            edgecolor='none',
            zorder=0
        )

    plt.grid(True, which='major', linestyle='-', linewidth=3, color='#D3D3D3', alpha=0.6, zorder=10)
    plt.tight_layout()

    # Save outputs
    save_png = os.path.join(CONFIG["CACHE_DIR"], f"scheme1_{save_name}.png")
    save_pdf = os.path.join(CONFIG["CACHE_DIR"], f"scheme1_{save_name}.pdf")
    plt.savefig(save_png, dpi=300)
    plt.savefig(save_pdf, dpi=200)
    print(f"[Success] Saved plot to {save_png}")
    plt.close()


def plot_scheme_2_focus_lda(feat_focus, labels, modality_name, save_name):
    """
    Scheme 2 (Part A): Visualizes the Linear Discriminant Analysis (LDA) projection
    of Focus features via a density plot (KDE).
    """
    # 1. Preprocessing (Mean Pooling if necessary)
    if len(feat_focus.shape) > 2:
        feat_focus = feat_focus.mean(axis=1)

    # Create binary targets (0: Negative, 1: Positive)
    y = (labels >= 0).astype(int)

    # 2. Compute LDA Projection
    print("Computing LDA for Focus...")
    print(f"Computing LDA for {modality_name} Focus features...")
    lda = LinearDiscriminantAnalysis(n_components=1)
    proj_focus = lda.fit_transform(feat_focus, y).flatten()

    # 3. Plotting
    # Note: Creating a single focused plot instead of a subplot with empty axes
    plt.figure(figsize=(8, 8))

    sns.kdeplot(proj_focus[y == 0], fill=True, color=COLOR_NEG, label='Negative', alpha=0.5, zorder=10)
    sns.kdeplot(proj_focus[y == 1], fill=True, color=COLOR_POS, label='Positive', alpha=0.5, zorder=10)
    # plt.title("Focus Features (Emotion)", fontsize=16)
    # plt.xlabel("LDA Projection Axis")
    # plt.ylabel("Density")
    plt.xlabel(None)
    plt.ylabel(None)
    plt.legend()
    # plt.xticks([])
    # plt.yticks([])
    plt.tick_params(
        axis='both',
        which='both',
        bottom=False,
        top=False,
        left=False,
        right=False,
        labelbottom=False,
        labelleft=False
    )
    plt.tick_params(left=False, bottom=False)

    plt.grid(True, which='major', linestyle='--', linewidth=1.0, color='#D3D3D3', alpha=0.6, zorder=0)
    # plt.legend(frameon=False, fontsize=18, loc='upper right')
    plt.legend(frameon=True, facecolor='white', framealpha=0.85, fontsize=18, edgecolor='gray',
               title=None, loc='upper right')
    plt.tight_layout()

    save_path = os.path.join(CONFIG["CACHE_DIR"], f"scheme2_{save_name}_{modality_name}_LDA.pdf")
    plt.savefig(save_path, dpi=200)
    plt.savefig(save_path.replace(".pdf", ".png"), dpi=300)
    print(f"[Success] Saved {modality_name} LDA plot to {save_path}")
    plt.close()


def plot_scheme_2_ambient_sne(z_context, labels, modality_name, save_name, perplexity=40):
    """
    Scheme 2 (Part B): Visualizes Ambient/Context features using t-SNE.
    Expected outcome: Mixed distribution (entangled), indicating successful
    stripping of sentiment information.
    """

    # 1. Mean Pool
    context_flat = z_context.mean(axis=1)

    # 2. Energy Filtering
    # Filter out "dead" vectors caused by soft gating (vectors with near-zero norm)
    norm_c = np.linalg.norm(context_flat, axis=1)
    thresh_c = np.mean(norm_c) * 0.05  # Threshold: 5% of mean energy
    mask_c = norm_c > thresh_c

    print(f"[{modality_name} - Separated] Filtering zeros:")
    print(f"  Context kept: {np.sum(mask_c)}/{len(mask_c)}")

    # 3. 定义绘图子函数 (避免代码重复)
    def run_tsne_and_plot(feats, lbls, type_name, color_palette):
        if len(feats) < 50:
            print(f"[Skip] Too few points for {type_name}")
            return

        # 3. Compute t-SNE
        suffix = f"{save_name}_{modality_name}_{type_name}"
        coords = compute_or_load_tsne(feats, filename_suffix=suffix, perplexity=perplexity)

        # 4. Prepare Data
        binary_labels = ["Positive" if l >= 0 else "Negative" for l in lbls]

        df = pd.DataFrame({
            'x': coords[:, 0],
            'y': coords[:, 1],
            'Sentiment': binary_labels
        })

        # 5. Plotting
        plt.figure(figsize=(8, 8))

        sns.scatterplot(
            data=df, x='x', y='y', hue='Sentiment',
            palette=BINARY_PALETTE,
            s=300, alpha=0.80,
            edgecolor='white', linewidth=0.1,
            legend=True,
            zorder=0
        )
        # plt.axis('off')
        plt.xlabel(None)
        plt.ylabel(None)
        plt.legend()
        # plt.xticks([])
        # plt.yticks([])
        plt.tick_params(
            axis='both',
            which='both',
            bottom=False,
            top=False,
            left=False,
            right=False,
            labelbottom=False,
            labelleft=False
        )
        plt.grid(True, which='major', linestyle='-', linewidth=1.0, color='#D3D3D3', alpha=0.6, zorder=10)

        plt.legend(frameon=True, facecolor='white', framealpha=0.85, fontsize=18, edgecolor='gray',
                   title=None, loc='upper right')
        plt.tight_layout()

        save_path = os.path.join(CONFIG["CACHE_DIR"], f"scheme2_{suffix}.pdf")
        plt.savefig(save_path, dpi=200)
        plt.savefig(save_path.replace(".pdf", ".png"), dpi=300)
        print(f"[Success] Saved Ambient plot to {save_path}")
        plt.close()

    # 5. Plotting
    run_tsne_and_plot(
        context_flat[mask_c],
        labels[mask_c],
        "Ambient",
        {"Positive": "#ff9896", "Negative": "#aec7e8"}
    )


def main_viz():
    # 1. Load Proposed Method Data
    pkl_path = CONFIG["DATA_PATH_OURS"]
    print(f"Loading data from {pkl_path}...")

    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)

    # # --- Scheme 1: Proposed Method Overall Distribution ---
    # print("\n--- Plotting Scheme 1: Final Representation ---")
    # if 'z_final' in data and len(data['z_final']) > 0:
    #     plot_scheme_1_7class(
    #         z_features=data['z_final'],
    #         labels=data['labels'],
    #         save_name=f"{DATANAME}_ours",
    #         legend=False
    #     )
    #
    # # --- Scheme 1: Baseline Overall Distribution ---
    # baseline_path = CONFIG["DATA_PATH_BASELINE"]
    # print(f"\nLoading baseline data from {baseline_path}...")
    #
    # with open(baseline_path, 'rb') as f:
    #     baseline_data = pickle.load(f)
    #
    # print("\n--- Plotting Scheme 1: Final Representation ---")
    # if 'z_final' in baseline_data and len(baseline_data['z_final']) > 0:
    #     plot_scheme_1_7class(
    #         z_features=baseline_data['z_final'],
    #         labels=baseline_data['labels'],
    #         save_name=f"{DATANAME}_baseline",
    #         legend=False
    #     )

    # --- Scheme 2: Disentanglement Analysis (LDA & t-SNE) ---
    print("\n--- Plotting Scheme 2: Disentanglement Analysis ---")
    # 2.1 Video Focus (LDA)
    if 'v_ambient' in data:
        plot_scheme_2_focus_lda(data['v_ambient'],
                                data['labels'],
                                modality_name="Video",
                                save_name=f"{DATANAME}_ours")

    # 2.2 Video Ambient (t-SNE)
    if 'v_ambient' in data and len(data['v_ambient']) > 0:
        plot_scheme_2_ambient_sne(
            data['v_ambient'],
            labels=data['labels'],
            modality_name="Video",
            save_name=f"{DATANAME}_ours"
        )


if __name__ == "__main__":
    main_viz()
