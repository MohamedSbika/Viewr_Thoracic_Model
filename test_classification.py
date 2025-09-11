#!/usr/bin/env python
"""
tests/test_classification.py
----------------------------
Smoke-test for the stock TorchXRayVision DenseNet-121 wrapper.

• Loads a single JPEG/PNG CXR
• Prints the 18-class probability vector
• Quick sanity assertions
• Plots the image + horizontal bar-chart of probabilities
"""

import sys, os, pathlib
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import torch
import numpy as np
import skimage.io as skio
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import pandas as pd
import seaborn as sns
from models.classification import classify_image, classify_logits, classify_image_calibrated
from models.calibration import OFFICIAL_PPV80_THRESHOLDS

# ------------------------------------------------------------------
# Helper: force true fullscreen via showFullScreen only (Qt5/Qt6 backends)
def _fullscreen_figure(fig):
    try:
        mgr = fig.canvas.manager
        if hasattr(mgr, 'window'):
            win = mgr.window
            if hasattr(win, 'showFullScreen'):
                win.showFullScreen()
                return
        # If showFullScreen not available, we deliberately skip other modes per user request
    except Exception:
        pass
# Raise/activate window in supported backends (Qt/Tk) to control ordering
def _raise_figure(fig):
    try:
        mgr = fig.canvas.manager
        if hasattr(mgr, 'window'):
            win = mgr.window
            # Qt
            for attr in ("raise_", "activateWindow", "showNormal"):
                try:
                    if hasattr(win, attr):
                        getattr(win, attr)()
                except Exception:
                    pass
            try:
                win.activateWindow()
                win.raise_()
            except Exception:
                pass
        # Generic toggle to force draw
        fig.canvas.draw_idle()
    except Exception:
        pass
# ------------------------------------------------------------------

# ------------------------------------------------------------------
#  Change this path to any test image you like
IMG_PATH = pathlib.Path("/Users/kaltisami/Downloads/00000001_002.png")

# Set your ground truth labels directly here - specify them as a list
GT_LABELS = ["Cardiomegaly", "Effusion"]
# GT_LABELS = []  # Use empty list for normal/no findings
# ------------------------------------------------------------------


def test_classify_image():
    # ---------- load & inspect image ----------------------------------------
    img_np = skio.imread(IMG_PATH)
    if img_np.ndim == 3 and img_np.shape[2] == 3:        # RGB → grayscale for display
        img_gray = img_np.mean(axis=2)
    else:
        img_gray = img_np

    print(f"Loaded {IMG_PATH.name}: shape={img_np.shape}, dtype={img_np.dtype},"
          f" min={img_np.min()}, max={img_np.max()}")

    # ---------- run inference -----------------------------------------------
    probs  = classify_image(img_np)
    # logits = classify_logits(img_np)
    # Debug: print computed vs returned probabilities
    # computed_probs = [torch.sigmoid(torch.tensor(l)).item() for l in logits.values()]
    # returned_probs = list(probs.values())
    # print("Computed probs from logits:", computed_probs)
    # print("Returned probs:", returned_probs)
    # Note: The probabilities may differ due to different model instances and preprocessing pipelines.
    # Do not assert strict equality here; this is for debugging/inspection only.
    #print the results in each line
    # print("\nDenseNet-121 Raw Probabilities:")
    # for cls, prob in probs.items():
    #     print(f"{cls:20} : {prob:.4f}")
    # print("\nDenseNet-121 Logits:")
    # for cls, logit in logits.items():
    #     print(f"{cls:20} : {logit:.4f}")
    
    # ---------- basic sanity assertions -------------------------------------
    assert isinstance(probs, dict)
    assert all(0.0 <= p <= 1.0 for p in probs.values())
    
    # --- Figure 1: Input Image ---
    fig1 = plt.figure(num=1, figsize=(6, 6))
    plt.imshow(img_gray, cmap="gray")
    
    # Format ground truth labels for display
    gt_display = ", ".join(GT_LABELS) if GT_LABELS else "None"
    plt.title(f"Input Image\nGround Truth: {gt_display}", fontsize=14)
    
    # Add a small box in the corner indicating ground truth
    textbox = plt.text(0.02, 0.02, f"GT: {gt_display}", transform=plt.gca().transAxes,
              fontsize=10, fontweight='bold', color='white', 
              bbox=dict(facecolor='green', alpha=0.8, boxstyle='round,pad=0.5'))
    
    plt.axis("off")
    img_save_path = os.path.join(os.path.dirname(IMG_PATH), "classification_input_image.png")
    plt.savefig(img_save_path, dpi=300, bbox_inches='tight')
    print(f"\nSaved input image visualization to: {img_save_path}")

    # --- Figure 2: Probabilities Bar Chart ---
    fig2 = plt.figure(num=2, figsize=(8, 10))
    labels = list(probs.keys())
    values = list(probs.values())
    sorted_indices = np.argsort(values)[::-1]
    labels = [labels[i] for i in sorted_indices]
    values = [values[i] for i in sorted_indices]
    ppv80_thresholds = [OFFICIAL_PPV80_THRESHOLDS.get(label, np.nan) for label in labels]
    plt.gca().set_facecolor('#f8f8f8')
    
    # Determine bar colors based on thresholds and highlight ground truth
    bar_colors = []
    is_ground_truth = []  # Track which bars are ground truth for later reference
    
    for label, val, threshold in zip(labels, values, ppv80_thresholds):
        is_gt = label in GT_LABELS
        is_ground_truth.append(is_gt)
        
        if is_gt:
            # Highlight with a special color as it matches our ground truth
            bar_colors.append("#f39c12")  # Orange for ground truth
        elif not np.isnan(threshold) and val >= threshold:
            bar_colors.append("#2ecc71")  # Green for positive (above threshold)
        else:
            bar_colors.append("#95a5a6")  # Gray for negative (below threshold)
    
    bars = plt.barh(range(len(labels)), values, color=bar_colors, height=0.7, edgecolor='none')
    plt.grid(axis='x', linestyle='-', alpha=0.15, zorder=0)
    for x in [0.5, 0.6, 0.7, 0.8]:
        plt.axvline(x=x, color='lightgray', linestyle='-', linewidth=0.5, zorder=0)
    for i, (label, val, threshold) in enumerate(zip(labels, values, ppv80_thresholds)):
        if not np.isnan(threshold):
            plt.plot(threshold, i, marker='v', color='red', markersize=8)
            plt.text(threshold, i-0.15, f"{threshold:.2f}", color='red', ha='center', 
                     va='top', fontsize=8, fontweight='bold')
    plt.xlabel("Probability", fontsize=12)
    
    # Format ground truth labels for display
    gt_display = ", ".join(GT_LABELS) if GT_LABELS else "None"
    plt.title(f"DenseNet-121 Probabilities with PPV80 Thresholds\nGround Truth: {gt_display}", fontsize=14)
    plt.yticks(range(len(labels)), labels, fontsize=9)
    
    # Customize labels and add special marker for ground truth conditions
    for i, (label, bar, val, is_gt) in enumerate(zip(labels, bars, values, is_ground_truth)):
        percentage = f"{val*100:.1f}%"
        # Position text in the center of each bar
        bar_width = bar.get_width()
        text_position = bar_width / 2
        # Add white text with dark outline for better visibility on any background
        plt.text(text_position, i, percentage, 
                 va="center", ha="center", fontsize=9, fontweight="bold", color='white',
                 bbox=dict(boxstyle="round,pad=0.1", fc="black", alpha=0.6))
        
        # Add a checkmark for ground truth conditions
        if is_gt:
            plt.text(1.01, i, "✓ GT", va="center", ha="left", fontsize=10, 
                   fontweight='bold', color='#f39c12')
    
    legend_elements = [
        Line2D([0], [0], marker='v', color='red', linestyle='None',
               markersize=8, label='PPV80 Threshold'),
        Patch(facecolor='#2ecc71', edgecolor='none', label='Positive (≥ Threshold)'),
        Patch(facecolor='#95a5a6', edgecolor='none', label='Negative (< Threshold)'),
        Patch(facecolor='#f39c12', edgecolor='none', label='Ground Truth')
    ]
    plt.legend(handles=legend_elements, loc='lower center', bbox_to_anchor=(0.5, -0.15), 
              ncol=3, framealpha=0.9, fontsize=9)
    plt.xlim(0, 1)
    plt.ylim(-0.5, len(labels) - 0.5)
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])  # Adjust the bottom margin for the legend
    ax = plt.gca()
    ax.tick_params(axis='x', labelsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    bar_save_path = os.path.join(os.path.dirname(IMG_PATH), "classification_result.png")
    plt.savefig(bar_save_path, dpi=300, bbox_inches='tight')
    print(f"\nSaved probabilities bar chart to: {bar_save_path}")

    # --- Figure 3: Confusion Matrix ---
    
    # Create ground truth and prediction arrays
    # For each class, determine if it's a true condition and if it's predicted positive
    all_labels = list(probs.keys())  # All possible class labels
    
    # Prepare a binary array for ground truth
    y_true = np.zeros(len(all_labels), dtype=int)
    for i, label in enumerate(all_labels):
        if label in GT_LABELS:
            y_true[i] = 1
    
    # Prepare a binary array for predictions based on PPV80 thresholds
    y_pred = np.zeros(len(all_labels), dtype=int)
    for i, label in enumerate(all_labels):
        threshold = OFFICIAL_PPV80_THRESHOLDS.get(label, 0.5)  # Default to 0.5 if no threshold
        if probs[label] >= threshold:
            y_pred[i] = 1
    
    # Compute full confusion matrix across all classes
    cm = confusion_matrix(y_true, y_pred)
    
    # Extract key metrics - correctly access the confusion matrix values
    # The confusion_matrix function returns:
    # cm = [[TN, FP],
    #       [FN, TP]]
    tn = cm[0, 0]  # True Negatives: correctly predicted negative
    fp = cm[0, 1]  # False Positives: incorrectly predicted positive
    fn = cm[1, 0]  # False Negatives: incorrectly predicted negative
    tp = cm[1, 1]  # True Positives: correctly predicted positive
    total = tn + fp + fn + tp
    
    # Debug confusion matrix
    print(f"\nDebug - Raw confusion matrix from sklearn:")
    print(cm)
    
    # Console log the confusion matrix results
    print("\n" + "="*50)
    print("CONFUSION MATRIX RESULTS")
    print("="*50)
    print(f"Ground Truth Labels: {GT_LABELS}")
    print(f"\nConfusion Matrix:")
    print(f"┌─────────────────┬──────────────────────────────┐")
    print(f"│                 │          Predicted           │")
    print(f"│                 ├────────────────┬─────────────┤")
    print(f"│                 │    Negative    │   Positive  │")
    print(f"├─────────────────┼────────────────┼─────────────┤")
    print(f"│ Actual Negative │ TN = {tn:9d}  │ FP = {fp:6d}  │")
    print(f"├─────────────────┼────────────────┼─────────────┤")
    print(f"│ Actual Positive │ FN = {fn:9d}  │ TP = {tp:6d}  │")
    print(f"└─────────────────┴────────────────┴─────────────┘")
    
    # Calculate and log derived metrics
    accuracy = (tp + tn) / total if total > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    f1_score = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0
    
    print(f"\nMetrics:")
    print(f"  • Accuracy    = (TP + TN) / Total        = {accuracy:.3f}")
    print(f"  • Precision   = TP / (TP + FP)           = {precision:.3f}")
    print(f"  • Recall      = TP / (TP + FN)           = {recall:.3f}")
    print(f"  • Specificity = TN / (TN + FP)           = {specificity:.3f}")
    print(f"  • F1 Score    = 2TP / (2TP + FP + FN)    = {f1_score:.3f}")
    
    # Log class-wise results
    print("\nClass-wise Results:")
    print(f"┌─────────────────────────────┬──────────────┬───────────────┬────────────┐")
    print(f"│ Class                       │ Ground Truth │ Prediction    │ Result     │")
    print(f"├─────────────────────────────┼──────────────┼───────────────┼────────────┤")
    
    # Create class-wise dataframe for better visualization
    results_df = pd.DataFrame({
        'Class': all_labels,
        'Ground Truth': y_true,
        'Prediction': y_pred,
        'Result': ['TP' if y_true[i] == 1 and y_pred[i] == 1 else
                   'TN' if y_true[i] == 0 and y_pred[i] == 0 else
                   'FP' if y_true[i] == 0 and y_pred[i] == 1 else
                   'FN' for i in range(len(all_labels))]
    })
    
    # Count results by category
    result_counts = results_df['Result'].value_counts().reindex(['TP', 'TN', 'FP', 'FN'], fill_value=0)
    
    # Print class-wise results
    for i, row in results_df.iterrows():
        class_name = row['Class']
        gt = "Positive" if row['Ground Truth'] == 1 else "Negative"
        pred = "Positive" if row['Prediction'] == 1 else "Negative"
        result = row['Result']
        
        # Color-coded result
        result_colors = {'TP': '\033[92m', 'TN': '\033[94m', 'FP': '\033[91m', 'FN': '\033[93m', 'RESET': '\033[0m'}
        colored_result = f"{result_colors.get(result, '')}{result}{result_colors['RESET']}"
        
        # Get the probability value for this class
        prob_value = probs[class_name]
        threshold = OFFICIAL_PPV80_THRESHOLDS.get(class_name, 0.5)
        
        print(f"│ {class_name:27} │ {gt:12} │ {pred:13} │ {result:10} │")
        
    print(f"└─────────────────────────────┴──────────────┴───────────────┴────────────┘")
    print("\nResult Counts:")
    print(f"  • True Positives (TP):  {result_counts.get('TP', 0)}")
    print(f"  • True Negatives (TN):  {result_counts.get('TN', 0)}")
    print(f"  • False Positives (FP): {result_counts.get('FP', 0)}")
    print(f"  • False Negatives (FN): {result_counts.get('FN', 0)}")
    print("="*50)
    
    # Create a 2x2 figure
    fig3, axs = plt.subplots(2, 2, num=3, figsize=(10, 10), gridspec_kw={'height_ratios': [2, 1]})
    
    # Top left: Overall confusion matrix - use the raw confusion matrix 
    # instead of recreating it to ensure consistency
    
    # Verify cm matches our result_counts before plotting
    print(f"\nVerification - Confusion matrix values vs Result counts:")
    print(f"TN: {tn} vs {result_counts.get('TN', 0)} from result counts")
    print(f"FP: {fp} vs {result_counts.get('FP', 0)} from result counts")
    print(f"FN: {fn} vs {result_counts.get('FN', 0)} from result counts")
    print(f"TP: {tp} vs {result_counts.get('TP', 0)} from result counts")
    
    # Plot the confusion matrix
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, 
               xticklabels=['Negative', 'Positive'], 
               yticklabels=['Negative', 'Positive'], ax=axs[0, 0])
    axs[0, 0].set_title('Overall Confusion Matrix')
    axs[0, 0].set_xlabel('Predicted')
    axs[0, 0].set_ylabel('Actual')
    
    # Top right: Class-wise results
    # NOTE: Previously bars had fixed width=1 so probabilities were not visible.
    # Now we scale bar widths by each class probability and annotate them.
    result_colors = {'TP': '#2ecc71', 'TN': '#95a5a6', 'FP': '#e74c3c', 'FN': '#f39c12'}
    class_order = results_df['Class'].tolist()
    bars = []
    for i, (_, row) in enumerate(results_df.iterrows()):
        cls = row['Class']
        prob_val = float(probs.get(cls, 0.0))  # probability for this class
        color = result_colors[row['Result']]
        bar = axs[0, 1].barh(i, prob_val, color=color, alpha=0.8)
        bars.append(bar)
        # Annotate probability (as percentage) at end of bar; if very small, offset slightly to the right
        txt_x = prob_val + 0.01 if prob_val < 0.85 else prob_val - 0.01
        ha = 'left' if prob_val < 0.85 else 'right'
        axs[0, 1].text(txt_x, i, f"{prob_val*100:.1f}%", va='center', ha=ha,
                       fontsize=8, fontweight='bold', color='#2c3e50' if prob_val < 0.85 else 'white',
                       bbox=None if prob_val < 0.85 else dict(facecolor=color, alpha=0.9, boxstyle='round,pad=0.2'))

    axs[0, 1].set_yticks(range(len(class_order)))
    axs[0, 1].set_yticklabels(class_order)
    axs[0, 1].invert_yaxis()  # Keep same top-down ordering as earlier table/plots
    axs[0, 1].set_xlabel('Probability')
    axs[0, 1].set_title('Class-wise Results (Colored by TP/TN/FP/FN)')
    axs[0, 1].set_xlim(0, 1)
    axs[0, 1].grid(axis='x', linestyle=':', linewidth=0.5, alpha=0.4)
    
    # Bottom: Metrics with formulas
    metrics_data = [
        (r"True Positive (TP)", tp),
        (r"True Negative (TN)", tn),
        (r"False Positive (FP)", fp),
        (r"False Negative (FN)", fn),
        (r"Total", total),
        (r"", ""),  # Spacer
        (r"$\mathbf{Accuracy} = \frac{TP + TN}{Total} = \frac{" + f"{tp} + {tn}" + r"}{" + f"{total}" + r"} = $", f"{(tp + tn) / total:.3f}"),
        (r"$\mathbf{Precision} = \frac{TP}{TP + FP} = \frac{" + f"{tp}" + r"}{" + f"{tp} + {fp}" + r"} = $", 
         f"{tp / (tp + fp) if (tp + fp) > 0 else 0:.3f}"),
        (r"$\mathbf{Recall} = \frac{TP}{TP + FN} = \frac{" + f"{tp}" + r"}{" + f"{tp} + {fn}" + r"} = $", 
         f"{tp / (tp + fn) if (tp + fn) > 0 else 0:.3f}"),
        (r"$\mathbf{Specificity} = \frac{TN}{TN + FP} = \frac{" + f"{tn}" + r"}{" + f"{tn} + {fp}" + r"} = $", 
         f"{tn / (tn + fp) if (tn + fp) > 0 else 0:.3f}"),
        (r"$\mathbf{F1\;Score} = \frac{2 \times TP}{2 \times TP + FP + FN} = \frac{" + f"2 × {tp}" + r"}{" + f"2 × {tp} + {fp} + {fn}" + r"} = $", 
         f"{2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0:.3f}")
    ]
    
    axs[1, 0].axis('off')
    
    # Create formatted text for metrics with formulas
    y_pos = 0.95
    axs[1, 0].text(0.5, 1.05, 'Confusion Matrix Metrics', fontsize=12, 
                 ha='center', va='top', weight='bold')
    
    # Display matrix values
    for i, (formula, value) in enumerate(metrics_data[:5]):  # First 5 are the count values
        y_pos -= 0.1
        axs[1, 0].text(0.1, y_pos, formula, fontsize=11, ha='left', va='center')
        axs[1, 0].text(0.8, y_pos, str(value), fontsize=11, ha='right', va='center', weight='bold')
    
    # Add a separator line
    y_pos -= 0.05
    axs[1, 0].axhline(y=y_pos, xmin=0.05, xmax=0.95, color='gray', linestyle='-', linewidth=0.5)
    y_pos -= 0.05
    
    # Display derived metrics with formulas
    for i, (formula, value) in enumerate(metrics_data[6:]):  # Skip the first 6 (including spacer)
        y_pos -= 0.1
        axs[1, 0].text(0.05, y_pos, formula, fontsize=10, ha='left', va='center')
        axs[1, 0].text(0.95, y_pos, value, fontsize=10, ha='right', va='center', weight='bold', color='#2c3e50')
    
    # Bottom right: Result counts
    axs[1, 1].bar(result_counts.index, result_counts.values, 
                 color=[result_colors[r] for r in result_counts.index])
    axs[1, 1].set_title('Result Counts')
    
    # Legend
    legend_elements = [
        Patch(facecolor='#2ecc71', edgecolor='none', label='True Positive (TP)'),
        Patch(facecolor='#95a5a6', edgecolor='none', label='True Negative (TN)'),
        Patch(facecolor='#e74c3c', edgecolor='none', label='False Positive (FP)'),
        Patch(facecolor='#f39c12', edgecolor='none', label='False Negative (FN)')
    ]
    fig3.legend(handles=legend_elements, loc='lower center', ncol=4, frameon=True, fontsize=10)
    
    plt.suptitle(f'Confusion Matrix Analysis\nGround Truth: {gt_display}', fontsize=16)
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    
    confusion_save_path = os.path.join(os.path.dirname(IMG_PATH), "confusion_matrix.png")
    plt.savefig(confusion_save_path, dpi=300, bbox_inches='tight')
    print(f"\nSaved confusion matrix visualization to: {confusion_save_path}")

    # Attempt to maximize all figures prior to showing
    figs_ordered = [fig1, fig2, fig3]
    for f in figs_ordered:
        _fullscreen_figure(f)
        _raise_figure(f)
        # brief pause lets window manager register the raise before next one
        try:
            plt.pause(0.25)
        except Exception:
            pass

    # Final blocking show keeps all three open concurrently
    plt.show()

    # # Test with blank image
    # blank_img = np.zeros((512, 512), dtype=np.uint8)
    # print("\nTesting with blank image (all zeros):")
    # print(f"Blank image shape={blank_img.shape}, dtype={blank_img.dtype}, min={blank_img.min()}, max={blank_img.max()}")
    
    # # Test uncalibrated
    # blank_probs = classify_image(blank_img)
    # blank_logits = classify_logits(blank_img)
    # print("DEBUG: Logits and probabilities for blank image (uncalibrated)")
    # for cls, logit, prob in zip(blank_logits.keys(), blank_logits.values(), blank_probs.values()):
    #     print(f"{cls:20} | logit: {logit:.4f} | prob: {prob:.4f}")
    
    # # Test calibrated with operating point normalization
    # print("\nTesting calibrated classification with OP normalization:")
    # calibrated_results = classify_image_calibrated(blank_img, apply_op_norm=True, threshold_type="op")
    
    # # Test calibrated without operating point normalization
    # print("\nTesting calibrated classification without OP normalization:")
    # calibrated_results_no_op = classify_image_calibrated(blank_img, apply_op_norm=False, threshold_type="op")
    
    # # Test with PPV80 thresholds
    # print("\nTesting calibrated classification with PPV80 thresholds:")
    # calibrated_results_ppv80 = classify_image_calibrated(blank_img, apply_op_norm=True, threshold_type="ppv80")
    
    # # Test default behavior (should now be PPV80)
    # print("\nTesting calibrated classification with DEFAULT thresholds (should be PPV80):")
    # calibrated_results_default = classify_image_calibrated(blank_img, apply_op_norm=True)
    
    # # Verify that default matches PPV80
    # print(f"\nVerifying default matches PPV80:")
    # for pathology in ["Atelectasis", "Cardiomegaly", "Edema"]:  # Test a few pathologies
    #     default_pred = calibrated_results_default.get(f"{pathology}_prediction")
    #     ppv80_pred = calibrated_results_ppv80.get(f"{pathology}_prediction")
    #     print(f"{pathology:20} | Default: {default_pred} | PPV80: {ppv80_pred} | Match: {default_pred == ppv80_pred}")
    #     assert default_pred == ppv80_pred, f"Default prediction for {pathology} doesn't match PPV80!"
    
    # print("✅ Default threshold verification passed - PPV80 is now the default!")


if __name__ == "__main__":
    test_classify_image()
    print("Test passed successfully!")