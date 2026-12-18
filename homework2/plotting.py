import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch
from data import CLASS_NAMES
from training import Trainer

FOLDER = "homework2/figures/"
def plot_loss_curves(trainer: Trainer, save_path: str = FOLDER+"loss_curves.png"):
    """
    Plot training and validation loss over epochs and report final validation MSE.
    """
    train_loss = trainer.history["train_loss"]
    val_loss = trainer.history["val_loss"]
    epochs = np.arange(1, len(train_loss) + 1)

    best_epoch = int(np.argmin(val_loss)) + 1
    best_val_mse = trainer.history["val_mse"][best_epoch - 1]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(epochs, train_loss, label=f"Train Loss ({trainer.loss_str.upper()})", linewidth=2)
    ax.plot(epochs, val_loss, label=f"Validation Loss ({trainer.loss_str.upper()})", linewidth=2)

    if trainer.early_stopping:
        ax.axvline(
            best_epoch,
            color="gray",
            linestyle="--",
            alpha=0.8,
            label=f"Restored Checkpoint (Epoch {best_epoch})",
        )

    ax.set_title("Training vs. Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(f"Loss ({trainer.loss_str.upper()})")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.show()

    print(f"Final Validation MSE (pixel-wise in [0, 1]): {best_val_mse:.6f}")


def plot_reconstructions_per_category(
    model, val_x, val_y, save_path: str = FOLDER+"reconstructions.png"
):
    """
    Plot 1 original vs. reconstructed validation image for each of the 10 categories.
    """
    fig, axes = plt.subplots(2, 10, figsize=(16, 3.8))

    for c in range(10):
        # Pick the first validation sample belonging to category c
        idx = np.where(val_y == c)[0][0]
        orig = val_x[idx : idx + 1]
        recon = model.forward(orig)
        sample_mse = float(np.mean((orig - recon) ** 2))

        # Top row: Original
        axes[0, c].imshow(orig.reshape(28, 28), cmap="gray", vmin=0.0, vmax=1.0)
        axes[0, c].set_title(CLASS_NAMES[c], fontsize=8.5)
        axes[0, c].axis("off")

        # Bottom row: Reconstruction
        axes[1, c].imshow(recon.reshape(28, 28), cmap="gray", vmin=0.0, vmax=1.0)
        axes[1, c].set_title(f"MSE: {sample_mse:.4f}", fontsize=8)
        axes[1, c].axis("off")

    # Add row labels on the far left
    fig.text(0.01, 0.72, "Original", va="center", rotation="vertical", fontsize=11, fontweight="bold")
    fig.text(0.01, 0.28, "Reconstructed", va="center", rotation="vertical", fontsize=11, fontweight="bold")

    plt.suptitle("Validation Set Reconstructions Across Categories", fontsize=13, y=1.02)
    plt.tight_layout(rect=[0.025, 0, 1, 1])
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


def plot_mse_per_category(
    model, val_x: np.ndarray, val_y: np.ndarray, save_path: str = FOLDER+"mse_per_category.png"
):
    """Compute and plot mean validation MSE for each of the 10 Fashion-MNIST categories."""
    recons = model.forward(val_x)
    # Per-image pixel-wise MSE in [0, 1]
    per_sample_mse = np.mean((val_x - recons) ** 2, axis=1)

    mean_mses = []
    std_mses = []
    for c in range(10):
        cat_mses = per_sample_mse[val_y == c]
        mean_mses.append(float(np.mean(cat_mses)))
        std_mses.append(float(np.std(cat_mses)))

    # Print formatted table for your report
    print(f"{'Category':<18} | {'Mean MSE':<10} | {'Std MSE':<10}")
    print("-" * 44)
    for c in range(10):
        print(f"{CLASS_NAMES[c]:<18} | {mean_mses[c]:<10.6f} | {std_mses[c]:<10.6f}")
    print("-" * 44)
    print(f"{'Overall Val MSE':<18} | {np.mean(per_sample_mse):<10.6f} |")

    # Bar plot
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x_pos = np.arange(10)
    bars = ax.bar(x_pos, mean_mses, color="steelblue", edgecolor="black", alpha=0.85)

    ax.axhline(
        np.mean(per_sample_mse),
        color="crimson",
        linestyle="--",
        linewidth=1.5,
        label=f"Overall Mean MSE ({np.mean(per_sample_mse):.4f})",
    )

    # Annotate values above bars
    for bar, val in zip(bars, mean_mses):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.0004,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right")
    ax.set_ylabel("Mean Squared Error (MSE)")
    ax.set_title("Mean Validation Reconstruction Error per Category")
    ax.set_ylim(0, max(mean_mses) * 1.15)
    ax.legend()
    ax.grid(axis="y", linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.show()
    
    
def plot_lr_init_heatmap(
    mse_grid: np.ndarray,
    lrs,
    sigma_sqs,
    baseline_mse: float,
    save_path: str = FOLDER+"lr_vs_init_heatmap.png",
):
    """Plot the B.2 validation MSE heatmap with a distinct color for diverged runs."""
    fig, ax = plt.subplots(figsize=(10, 6.5))

    # Mask NaN/diverged entries and set their display color to dark grey
    masked_grid = np.ma.masked_invalid(mse_grid)
    cmap = plt.cm.viridis_r.copy()
    cmap.set_bad(color="#2b2b2b")

    valid_vals = mse_grid[np.isfinite(mse_grid)]
    vmin = float(np.min(valid_vals))
    vmax = float(np.max(valid_vals))

    im = ax.imshow(
        masked_grid,
        aspect="auto",
        cmap=cmap,
        norm=LogNorm(vmin=vmin, vmax=vmax),
    )

    # Annotate every cell with its MSE or 'NaN / Div.'
    for r in range(len(lrs)):
        for c in range(len(sigma_sqs)):
            val = mse_grid[r, c]
            if np.isfinite(val):
                # Highlight cells that beat the trivial mean-image baseline
                text_color = "white" if val > np.sqrt(vmin * vmax) else "black"
                weight = "bold" if val < baseline_mse else "normal"
                ax.text(
                    c, r, f"{val:.4f}",
                    ha="center", va="center",
                    color=text_color, fontsize=8.5, fontweight=weight,
                )
            else:
                ax.text(
                    c, r, "Diverged",
                    ha="center", va="center",
                    color="white", fontsize=8, fontweight="bold",
                )

    ax.set_xticks(np.arange(len(sigma_sqs)))
    ax.set_xticklabels([f"{s:.1f}" for s in sigma_sqs])
    ax.set_yticks(np.arange(len(lrs)))
    ax.set_yticklabels([f"{lr:g}" for lr in lrs])

    ax.set_xlabel(r"Initialization Variance $\sigma^2$ in $\mathcal{N}(0, \sigma^2)$", fontsize=11)
    ax.set_ylabel("Learning Rate (SGD)", fontsize=11)
    ax.set_title(
        f"Validation MSE Across Learning Rate & Initialization Variance\n"
        f"(Trivial Mean-Image Baseline MSE = {baseline_mse:.4f}; bold = beats baseline)",
        fontsize=11.5,
    )

    # Colorbar + explicit legend entry for diverged cells
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Validation MSE (log scale)", fontsize=10)

    legend_elements = [
        Patch(facecolor="#2b2b2b", edgecolor="black", label="Diverged / Overflow (NaN or Inf)")
    ]
    ax.legend(handles=legend_elements, loc="upper right", framealpha=0.95)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.show()


def _layer_health_metric(act: np.ndarray, act_name: str) -> tuple[str, float]:
    """Return a scale-free dead/negative/saturated/low-variance neuron percentage."""
    name = (act_name or "").lower()

    if "relu" in name:
        frac_neg = np.mean(act <= 0.0, axis=0)
        label = "Dead>95%" if name == "relu" else "Neg>95%"
        return label, float(100.0 * np.mean(frac_neg > 0.95))

    if "sigmoid" in name:
        frac_sat = np.mean((act < 0.01) | (act > 0.99), axis=0)
        return "Sat>95%", float(100.0 * np.mean(frac_sat > 0.95))

    if "tanh" in name:
        frac_sat = np.mean(np.abs(act) > 0.99, axis=0)
        return "Sat>95%", float(100.0 * np.mean(frac_sat > 0.95))

    # Scale-free collapse check for Linear / Identity / Softplus layers
    stds = np.std(act, axis=0)
    max_std = float(np.max(stds))
    if max_std < 1e-12:
        return "LowVar<5%", 100.0
    return "LowVar<5%", float(100.0 * np.mean(stds < 0.05 * max_std))


def _make_norm_and_cmap(act: np.ndarray):
    """Build a per-subplot normalization, colormap, ticks, and asymmetry flag."""
    p_low, p_high = (float(v) for v in np.percentile(act, [1, 99]))

    # Fall back to true extrema if 1st–99th percentiles collapse (e.g., sparse active layer)
    if np.isclose(p_low, p_high):
        p_low, p_high = float(np.min(act)), float(np.max(act))

    # Completely constant array (e.g., all zeros)
    if np.isclose(p_low, p_high):
        return plt.Normalize(vmin=p_low - 1.0, vmax=p_high + 1.0), "viridis", [p_low], False

    if p_low < -1e-9 and p_high > 1e-9:
        norm = TwoSlopeNorm(vmin=p_low, vcenter=0.0, vmax=p_high)
        ratio = max(abs(p_low), abs(p_high)) / min(abs(p_low), abs(p_high))
        return norm, "RdBu_r", [p_low, 0.0, p_high], ratio > 2.0

    if p_low >= -1e-9:
        vmax = max(p_high, 1e-9)
        return plt.Normalize(vmin=0.0, vmax=vmax), "viridis", [0.0, vmax], False

    vmin = min(p_low, -1e-9)
    return plt.Normalize(vmin=vmin, vmax=0.0), "Blues_r", [vmin, 0.0], False


def _format_tick(val: float) -> str:
    return "0" if abs(val) < 1e-12 else f"{val:.2g}"


def plot_layer_activations(
    model,
    trainer,
    val_x: np.ndarray,
    val_y: np.ndarray,
    title_prefix: str = "Best Model",
    save_path: str = FOLDER+"activations_best.png",
):
    """Plot 3x3 heatmaps of post-activation outputs for h^(0), z, and h^(1) at Init, Half, End."""
    order = np.argsort(val_y)
    x_sorted = val_x[order]
    y_sorted = val_y[order]

    boundaries = [np.where(y_sorted == c)[0][0] for c in range(10)]
    midpoints = [
        (boundaries[c] + (boundaries[c + 1] if c < 9 else len(y_sorted))) / 2
        for c in range(10)
    ]

    stages = [("init", "Initialization"), ("half", "Half Training"), ("end", "End of Training")]
    layer_names = [r"$h^{(0)}$ (128)", r"$z$ (16)", r"$h^{(1)}$ (128)"]

    # Infer activation names directly from model.layers (skipping LinearLayer)
    act_layers = [l for l in model.layers if type(l).__name__ != "LinearLayer"]
    act_names = [
        type(act_layers[i]).__name__ if len(act_layers) >= 3 else ("Linear" if i == 1 else "LeakyReLU")
        for i in range(3)
    ]

    # Collect activations and output saturation while safely restoring original weights afterward
    stage_acts = {}
    out_sats = {}
    original_weights = trainer._get_weights_snapshot()
    try:
        for key, _ in stages:
            trainer._restore_weights_snapshot(trainer.snapshots[key])
            x_hat, states = model.forward_with_states(x_sorted)
            stage_acts[key] = states[:3]  # [h0, z, h1]
            out_sats[key] = float(100.0 * np.mean((x_hat < 1e-3) | (x_hat > 1.0 - 1e-3)))
    finally:
        trainer._restore_weights_snapshot(original_weights)

    neuron_orders = [np.argsort(stage_acts["end"][col].std(axis=0)) for col in range(3)]

    print(f"\n=== {title_prefix} Activation Summary ===")
    print(f"{'Stage':<15} | {'Layer':<8} | {'Min':>10} | {'Max':>10} | {'P1':>10} | {'P99':>10} | {'Health Metric':<18} | {'x̂ Sat %':>7}")
    print("-" * 106)

    fig, axes = plt.subplots(3, 3, figsize=(17, 11.5), sharey=True)

    for row, (key, stage_label) in enumerate(stages):
        for col in range(3):
            ax = axes[row, col]
            act = stage_acts[key][col][:, neuron_orders[col]]

            metric_name, metric_val = _layer_health_metric(act, act_names[col])
            norm, cmap, ticks, is_asym = _make_norm_and_cmap(act)

            p1, p99 = np.percentile(act, [1, 99])
            print(
                f"{stage_label:<15} | {['h(0)', 'z', 'h(1)'][col]:<8} | "
                f"{act.min():>10.2g} | {act.max():>10.2g} | {p1:>10.2g} | {p99:>10.2g} | "
                f"{metric_name}: {metric_val:>5.1f}% | {out_sats[key]:>6.1f}%"
            )

            im = ax.imshow(act, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")

            for b in boundaries[1:]:
                ax.axhline(b, color="white" if cmap == "viridis" else "black", linewidth=0.5, alpha=0.45)

            if row == 0:
                ax.set_title(
                    f"{layer_names[col]} [{act_names[col]}]\n{metric_name}: {metric_val:.1f}%",
                    fontsize=10,
                )
            else:
                ax.set_title(f"{metric_name}: {metric_val:.1f}%", fontsize=9.5)

            if row == 2:
                ax.set_xlabel("Neuron ID (sorted by end std)", fontsize=9.5)
            if col == 0:
                ax.set_yticks(midpoints)
                ax.set_yticklabels(CLASS_NAMES, fontsize=8)
                ax.set_ylabel(f"{stage_label}\n(x̂ sat: {out_sats[key]:.1f}%)", fontsize=9.5, fontweight="bold")

            cbar = fig.colorbar(im, ax=ax, orientation="vertical", fraction=0.046, pad=0.025)
            cbar.set_ticks(ticks)
            cbar.set_ticklabels([_format_tick(t) for t in ticks])
            cbar.ax.tick_params(labelsize=7.5)
            if is_asym:
                cbar.set_label("asym. scale", fontsize=7, labelpad=2)

    plt.suptitle(
        f"{title_prefix} — Hidden & Bottleneck Neuron Activations (per-subplot color scales, 1st–99th pct)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.09, right=0.97, top=0.90, bottom=0.07, wspace=0.30, hspace=0.36)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    
    
def compute_pca_2d(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project bottleneck codes z (N, D) to 2D using pure-NumPy centered SVD."""
    z_f64 = np.asarray(z, dtype=np.float64)
    z_centered = z_f64 - np.mean(z_f64, axis=0, keepdims=True)

    _, singular_values, vt = np.linalg.svd(z_centered, full_matrices=False)
    z_2d = z_centered @ vt[:2].T

    variances = singular_values ** 2
    total_var = float(np.sum(variances))
    evr = (variances / total_var) if total_var > 0.0 else np.zeros_like(variances)

    return z_2d, evr


def plot_pca_bottleneck(
    model,
    val_x: np.ndarray,
    val_y: np.ndarray,
    title: str = "Bottleneck Latent Space (2D PCA)",
    save_path: str | None = FOLDER+"pca_bottleneck.png",
    ax=None,
    show_legend: bool = True,
    show_centroids: bool = True,
):
    """Extract end-of-training bottleneck codes z, project to 2D via PCA, and scatter by category."""
    _, states = model.forward_with_states(val_x)
    z = states[1]  # [h0, z, h1, x_hat]
    z_2d, evr = compute_pca_2d(z)

    brightness = np.mean(val_x, axis=1)
    if np.std(z_2d[:, 0]) > 0 and np.std(brightness) > 0:
        pc1_brightness_corr = float(np.corrcoef(z_2d[:, 0], brightness)[0, 1])
    else:
        pc1_brightness_corr = 0.0

    cum_2d = 100.0 * float(evr[0] + evr[1])
    cum_5d = 100.0 * float(np.sum(evr[:5]))
    print(
        f"[{title}] PC1: {100 * evr[0]:.1f}% | PC2: {100 * evr[1]:.1f}% | "
        f"2D Total: {cum_2d:.1f}% | 5D Total: {cum_5d:.1f}% | "
        f"|corr(PC1, mean brightness)|: {abs(pc1_brightness_corr):.3f}"
    )

    created_fig = ax is None
    if created_fig:
        fig, ax = plt.subplots(figsize=(8.8, 6.4))

    cmap = plt.get_cmap("tab10")
    for c in range(10):
        mask = val_y == c
        color = cmap(c)
        ax.scatter(
            z_2d[mask, 0],
            z_2d[mask, 1],
            s=14,
            alpha=0.6,
            color=color,
            edgecolors="none",
            label=CLASS_NAMES[c],
        )
        if show_centroids:
            centroid = np.mean(z_2d[mask], axis=0)
            ax.scatter(
                centroid[0],
                centroid[1],
                s=95,
                marker="X",
                color=color,
                edgecolors="black",
                linewidths=0.8,
                zorder=4,
            )

    ax.set_xlabel(f"PC1 ({100 * evr[0]:.1f}% variance)", fontsize=10.5)
    ax.set_ylabel(f"PC2 ({100 * evr[1]:.1f}% variance)", fontsize=10.5)
    ax.set_title(f"{title}\n(2D explained variance: {cum_2d:.1f}%)", fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.5)

    if show_legend:
        ax.legend(
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            frameon=True,
            markerscale=2.0,
            fontsize=8.5,
            title="Category (X = centroid)",
            title_fontsize=8.5,
        )

    if created_fig:
        plt.tight_layout()
        if save_path is not None:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.show()

    return z_2d, evr


def plot_pca_comparison(
    best_model,
    worst_model,
    val_x: np.ndarray,
    val_y: np.ndarray,
    save_path: str = FOLDER+"pca_comparison.png",
):
    """Plot Best vs. Worst bottleneck PCA projections side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2))

    plot_pca_bottleneck(
        best_model, val_x, val_y,
        title="Best B.2 Model",
        ax=axes[0],
        show_legend=False,
    )
    plot_pca_bottleneck(
        worst_model, val_x, val_y,
        title="Worst B.2 Model",
        ax=axes[1],
        show_legend=False,
    )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="center left",
        bbox_to_anchor=(0.885, 0.5),
        frameon=True,
        markerscale=2.0,
        fontsize=9,
        title="Category (X = centroid)",
        title_fontsize=9,
    )

    plt.suptitle("Bottleneck Latent Space (z) Projected to 2D via PCA", fontsize=13, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.06, right=0.87, top=0.86, bottom=0.11, wspace=0.22)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    
    
def plot_parallel_coordinates(
    results: list[dict],
    save_path: str = FOLDER+"parallel_coordinates.png",
):
    """Plot a Parallel Coordinates Plot with continuous colorbar mapped to validation MSE."""
    axes_spec = [
        ("bottleneck_size", "Bottleneck\nSize (z)", "log2", [4, 8, 16, 32, 64]),
        ("depth", "Hidden Layers\n(per side)", "cat", [1, 2]),
        ("hidden_dim", "First Hidden\nWidth", "cat", [64, 128, 256]),
        ("hidden_act", "Hidden\nActivation", "cat", ["relu", "leaky_relu", "tanh"]),
        ("loss", "Training\nLoss", "cat", ["bce", "mse"]),
        ("lr", "Learning\nRate", "log10", [1e-3, 5e-3, 1e-2, 5e-2]),
        ("batch_size", "Batch\nSize", "cat", [32, 64, 128]),
        ("val_mse", "Validation\nMSE", "log_mse", None),
    ]

    mses = np.array([r["val_mse"] for r in results], dtype=np.float64)
    vmin, vmax = float(np.min(mses)), float(np.max(mses))
    log_min, log_max = np.log10(vmin), np.log10(vmax)

    def _map_val(val, mode, ticks):
        if mode == "cat":
            idx = ticks.index(val)
            return idx / max(len(ticks) - 1, 1)
        if mode == "log2":
            lo, hi = np.log2(ticks[0]), np.log2(ticks[-1])
            return (np.log2(val) - lo) / (hi - lo)
        if mode == "log10":
            lo, hi = np.log10(ticks[0]), np.log10(ticks[-1])
            return (np.log10(val) - lo) / (hi - lo)
        if mode == "log_mse":
            return (np.log10(val) - log_min) / max(log_max - log_min, 1e-12)
        raise ValueError(mode)

    # Sort descending so the best (lowest MSE) lines are drawn last on top
    sorted_results = sorted(results, key=lambda r: r["val_mse"], reverse=True)
    best_entry = sorted_results[-1]
    worst_entry = sorted_results[0]

    cmap = plt.cm.viridis_r
    norm = LogNorm(vmin=vmin, vmax=vmax)

    fig, ax = plt.subplots(figsize=(15.5, 6.4))
    xs = np.arange(len(axes_spec))

    # Draw polylines
    for entry in sorted_results:
        ys = [_map_val(entry[k], mode, ticks) for k, _, mode, ticks in axes_spec]
        color = cmap(norm(entry["val_mse"]))
        is_extreme = entry is best_entry or entry is worst_entry

        if is_extreme:
            ax.plot(xs, ys, color="black", linewidth=3.4, alpha=0.85, zorder=4)
            ax.plot(
                xs, ys, color=color, linewidth=2.2,
                linestyle="-" if entry is best_entry else "--",
                zorder=5,
                label=f"{'Best' if entry is best_entry else 'Worst'} (MSE={entry['val_mse']:.4f}, z={entry['bottleneck_size']})",
            )
        else:
            ax.plot(xs, ys, color=color, linewidth=1.35, alpha=0.72, zorder=2)

    # Draw vertical axes and ticks
    for col, (key, title, mode, ticks) in enumerate(axes_spec):
        ax.plot([col, col], [0.0, 1.0], color="#333333", linewidth=1.2, zorder=3)
        ax.text(col, 1.06, title, ha="center", va="bottom", fontsize=9.5, fontweight="bold")

        if mode == "log_mse":
            tick_vals = np.geomspace(vmin, vmax, num=6)
            tick_ys = [_map_val(v, mode, None) for v in tick_vals]
            tick_labels = [f"{v:.4f}" for v in tick_vals]
        else:
            tick_ys = [_map_val(t, mode, ticks) for t in ticks]
            tick_labels = [f"{t:g}" if isinstance(t, float) else str(t) for t in ticks]

        for ty, tl in zip(tick_ys, tick_labels):
            ax.plot([col - 0.05, col + 0.05], [ty, ty], color="#333333", linewidth=1.0, zorder=3)
            offset = 0.08 if col == len(axes_spec) - 1 else -0.07
            ha = "left" if col == len(axes_spec) - 1 else "right"
            ax.text(
                col + offset, ty, tl,
                ha=ha, va="center", fontsize=8.3,
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.75),
                zorder=6,
            )

    ax.set_xlim(-0.45, len(axes_spec) - 0.45)
    ax.set_ylim(-0.06, 1.18)
    ax.axis("off")

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.02, pad=0.03)
    cbar.set_label("Validation MSE (log scale)", fontsize=10)

    ax.legend(loc="lower center", bbox_to_anchor=(0.48, -0.05), ncol=2, frameon=True, fontsize=9)
    plt.suptitle(
        "Hyperparameter Optimization — Parallel Coordinates Plot (Valid Runs)",
        fontsize=13, fontweight="bold", y=0.98,
    )
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


def plot_b4_best_worst_losses(best_res: dict, worst_res: dict, save_path: str = FOLDER+"best_worst_losses.png"):
    """Plot separate training and validation loss curves for the best and worst B.4 models."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    for ax, res, label in zip(axes, [best_res, worst_res], ["Best Model", "Worst Valid Model"]):
        tr = res["history"]["train_loss"]
        va = res["history"]["val_loss"]
        epochs = np.arange(1, len(tr) + 1)
        loss_upper = res["loss"].upper()

        ax.plot(epochs, tr, label=f"Train {loss_upper}", linewidth=2)
        ax.plot(epochs, va, label=f"Val {loss_upper}", linewidth=2, linestyle="--")
        ax.axvline(res["best_epoch"], color="gray", linestyle=":", label=f"Restored Ep {res['best_epoch']}")

        ax.set_title(
            f"{label} — Val MSE: {res['val_mse']:.5f}\n"
            f"(z={res['bottleneck_size']}, d={res['depth']}, w={res['hidden_dim']}, "
            f"{res['hidden_act']}, {loss_upper}, lr={res['lr']:g}, bs={res['batch_size']})",
            fontsize=9.5,
        )
        ax.set_xlabel("Epoch")
        ax.set_ylabel(f"Loss ({loss_upper})")
        ax.legend(fontsize=8.5)
        ax.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.show()


def plot_b4_best_worst_recons(
    best_model, worst_model, val_x: np.ndarray, val_y: np.ndarray, save_path: str = FOLDER+"best_worst_recons.png"
):
    """Show Original, Best B.4, and Worst B.4 reconstructions across all 10 categories."""
    fig, axes = plt.subplots(3, 10, figsize=(16, 5.2))

    for c in range(10):
        idx = np.where(val_y == c)[0][0]
        orig = val_x[idx : idx + 1]
        rec_b = best_model.forward(orig)
        rec_w = worst_model.forward(orig)

        for row, img in enumerate([orig, rec_b, rec_w]):
            axes[row, c].imshow(img.reshape(28, 28), cmap="gray", vmin=0.0, vmax=1.0)
            axes[row, c].axis("off")
            if row == 0:
                axes[row, c].set_title(CLASS_NAMES[c], fontsize=8.5)
            else:
                mse = float(np.mean((orig - img) ** 2))
                axes[row, c].set_title(f"MSE {mse:.4f}", fontsize=7.5)

    for row, lbl in enumerate(["Original", "Best B.4", "Worst B.4"]):
        fig.text(0.01, [0.80, 0.49, 0.18][row], lbl, va="center", rotation="vertical", fontsize=10.5, fontweight="bold")

    plt.suptitle("Validation Reconstructions: Best vs. Worst B.4 Models", fontsize=13, y=1.01)
    plt.tight_layout(rect=[0.025, 0, 1, 1])
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()

