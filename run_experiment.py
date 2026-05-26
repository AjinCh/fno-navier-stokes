"""
Full experiment pipeline for the EELISA FNO project.

Research question: How much computational cost can FNOs save over classical
spectral solvers for 2D Navier-Stokes, and at what accuracy trade-off?
Can an FNO trained on coarse (64x64) generalize to finer grids without retraining?

Steps:
  1. Generate data at 64, 128, 256 resolutions
  2. Train FNO on 64x64 only
  3. Zero-shot cross-resolution evaluation (64->128, 64->256)
  4. Timing benchmarks (FNO vs spectral solver)
  5. Generate all deliverable plots and tables

Usage:
    python run_experiment.py              # Run full pipeline
    python run_experiment.py --skip_gen   # Skip data generation (if already generated)
    python run_experiment.py --skip_train # Skip training (use existing checkpoint)
    python run_experiment.py --eval_only  # Only run evaluation + plots
"""

import argparse
import json
import os
import time
import numpy as np
import torch

from data.generate_ns import generate_dataset, save_hdf5, solve_ns_spectral, \
    get_forcing, random_vorticity_ic
from data.loader import load_navier_stokes, GaussianNormalizer
from Model.fno2d import FNO2d
from train.trainer import train_fno
from utils.loss import RelativeL2Loss

# ── Config ────────────────────────────────────────────────────────────────

TRAIN_RES = 64
TEST_RESOLUTIONS = [64, 128, 256]
N_TRAIN = 4096
N_TEST = 200
VISCOSITY = 1e-3
SEED = 42
RESULTS_DIR = "results"
CHECKPOINT_DIR = "checkpoints"
CHECKPOINT_64 = os.path.join(CHECKPOINT_DIR, "best_model_64.pt")

# Training hyperparams
MODES = 12
WIDTH = 64
N_LAYERS = 4
EPOCHS = 300
BATCH_SIZE = 32
LR = 1e-3
PATIENCE = 50


def data_paths(resolution, n_samples=None):
    tag = f"_{n_samples}" if n_samples else ""
    return (
        f"data/NavierStokes_{resolution}x{resolution}{tag}_IN.h5",
        f"data/NavierStokes_{resolution}x{resolution}{tag}_OUT.h5",
    )


# ── Step 1: Data generation ──────────────────────────────────────────────

def generate_all_data():
    print("\n" + "=" * 70)
    print("STEP 1: Data Generation")
    print("=" * 70)

    configs = [
        (TRAIN_RES, N_TRAIN, SEED),         # 64x64 training
        (128, N_TEST, SEED + 1),             # 128x128 test
        (256, N_TEST, SEED + 2),             # 256x256 test
    ]

    for res, n, seed in configs:
        in_path, out_path = data_paths(res)
        if os.path.exists(in_path) and os.path.exists(out_path):
            print(f"  [{res}x{res}] Already exists, skipping.")
            continue

        print(f"\n  Generating {n} samples at {res}x{res} (seed={seed})...")
        t0 = time.time()
        inputs, outputs = generate_dataset(
            n_samples=n, resolution=res, viscosity=VISCOSITY,
            T_start=10.0, T_end=11.0, dt=1e-2, seed=seed,
            n_input_steps=10,
        )
        elapsed = time.time() - t0
        print(f"  [{res}x{res}] Generated in {elapsed:.1f}s")
        print(f"    Input shape: {inputs.shape}, Output shape: {outputs.shape}")

        save_hdf5(inputs, outputs, in_path, out_path)
        print(f"    Saved: {in_path}, {out_path}")

    # Also generate a small 64x64 test set (split from training data handled later)
    print("\nData generation complete.")


# ── Step 2: Train on 64x64 ───────────────────────────────────────────────

def train_on_64():
    print("\n" + "=" * 70)
    print("STEP 2: Train FNO on 64x64")
    print("=" * 70)

    if os.path.exists(CHECKPOINT_64):
        print(f"  Checkpoint already exists: {CHECKPOINT_64}")
        print("  Delete it to retrain, or use --skip_train.")
        return

    in_path, out_path = data_paths(TRAIN_RES)
    x, y = load_navier_stokes(in_path, out_path)

    # Split: train / val / test
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    n = len(x)
    indices = np.random.permutation(n)
    n_test = int(0.15 * n)
    n_val = int(0.15 * n)
    train_idx = indices[n_test + n_val:]
    val_idx = indices[n_test:n_test + n_val]

    x_train, y_train = x[train_idx], y[train_idx]
    x_val, y_val = x[val_idx], y[val_idx]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_norm = GaussianNormalizer(x_train).to(device)
    y_norm = GaussianNormalizer(y_train).to(device)

    x_train = x_norm.encode(x_train.to(device))
    x_val_enc = x_norm.encode(x_val.to(device))
    y_train = y_norm.encode(y_train.to(device))
    y_val_orig = y_val.to(device)
    y_val_enc = y_norm.encode(y_val.to(device))

    in_channels = x_train.shape[-1] if x_train.dim() == 4 else 1

    print(f"  Train: {len(x_train)}, Val: {len(x_val)}")
    print(f"  Modes: {MODES}, Width: {WIDTH}, Layers: {N_LAYERS}")

    t0 = time.time()
    model, history = train_fno(
        x_train, y_train, x_val_enc, y_val_enc,
        y_normalizer=y_norm, y_val_original=y_val_orig,
        modes=MODES, width=WIDTH, n_layers=N_LAYERS,
        in_channels=in_channels,
        epochs=EPOCHS, batch_size=BATCH_SIZE,
        lr=LR, weight_decay=1e-4,
        patience=PATIENCE,
        scheduler_type='onecycle',
        loss_type='rel_l2',
        grad_clip=8.0,
        checkpoint_dir=CHECKPOINT_DIR,
        seed=SEED,
        use_amp=True,
        spectral_dropout=0.0,
        augment=True,
    )
    train_time = time.time() - t0
    print(f"\n  Training completed in {train_time:.1f}s ({train_time / 60:.1f} min)")

    # Rename checkpoint to our specific name
    default_ckpt = os.path.join(CHECKPOINT_DIR, "best_model.pt")
    if os.path.exists(default_ckpt) and not os.path.exists(CHECKPOINT_64):
        os.rename(default_ckpt, CHECKPOINT_64)
        print(f"  Saved checkpoint: {CHECKPOINT_64}")

    # Save training history
    os.makedirs(RESULTS_DIR, exist_ok=True)
    history_serializable = {k: [float(v) for v in vs] for k, vs in history.items()}
    with open(os.path.join(RESULTS_DIR, "training_history.json"), "w") as f:
        json.dump(history_serializable, f, indent=2)
    print(f"  Training history saved to {RESULTS_DIR}/training_history.json")

    # Save training time
    with open(os.path.join(RESULTS_DIR, "training_time.json"), "w") as f:
        json.dump({"train_time_seconds": train_time, "epochs": len(history['train_loss'])}, f, indent=2)


# ── Step 3: Cross-resolution evaluation ──────────────────────────────────

def load_trained_model(device):
    ckpt = torch.load(CHECKPOINT_64, map_location=device, weights_only=True)
    model = FNO2d(
        ckpt.get('modes', MODES),
        ckpt.get('modes', MODES),
        ckpt.get('width', WIDTH),
        n_layers=ckpt.get('n_layers', N_LAYERS),
        spectral_dropout=0.0,  # no dropout at inference
        in_channels=ckpt.get('in_channels', 10),
    ).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    print(f"  Loaded model from {CHECKPOINT_64} (epoch {ckpt.get('epoch', '?')})")
    return model


def get_train_normalizers(device):
    """Load 64x64 training data to compute normalizers (same ones used during training)."""
    in_path, out_path = data_paths(TRAIN_RES)
    x, y = load_navier_stokes(in_path, out_path)

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    n = len(x)
    indices = np.random.permutation(n)
    n_test = int(0.15 * n)
    n_val = int(0.15 * n)
    train_idx = indices[n_test + n_val:]

    x_norm = GaussianNormalizer(x[train_idx]).to(device)
    y_norm = GaussianNormalizer(y[train_idx]).to(device)
    return x_norm, y_norm


def evaluate_at_resolution(model, resolution, x_norm, y_norm, device):
    """Evaluate the trained model on data at the given resolution."""
    in_path, out_path = data_paths(resolution)

    if not os.path.exists(in_path):
        print(f"    Data not found for {resolution}x{resolution}, skipping.")
        return None

    x, y = load_navier_stokes(in_path, out_path)

    # If evaluating at training resolution, use the test split
    if resolution == TRAIN_RES:
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        n = len(x)
        indices = np.random.permutation(n)
        n_test = int(0.15 * n)
        test_idx = indices[:n_test]
        x, y = x[test_idx], y[test_idx]

    x = x.to(device)
    y = y.to(device)

    # Normalize input with training set statistics
    x_enc = x_norm.encode(x)

    rel_l2_fn = RelativeL2Loss()
    mse_fn = torch.nn.MSELoss()

    model.eval()
    with torch.no_grad():
        # Process in batches to avoid OOM at high resolutions
        batch_size = min(32, len(x))
        preds = []
        for i in range(0, len(x), batch_size):
            bx = x_enc[i:i + batch_size]
            bp = y_norm.decode(model(bx))
            preds.append(bp)
        y_pred = torch.cat(preds, dim=0)

        mse = mse_fn(y_pred, y).item()
        rmse = np.sqrt(mse)
        mae = torch.mean(torch.abs(y_pred - y)).item()
        rel_l2 = rel_l2_fn(y_pred, y).item()

    metrics = {
        'resolution': resolution,
        'n_samples': len(y),
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'rel_l2': rel_l2,
    }

    print(f"    {resolution}x{resolution} ({len(y)} samples):")
    print(f"      MSE: {mse:.6f}  RMSE: {rmse:.6f}  MAE: {mae:.6f}  Rel L2: {rel_l2:.4f} ({rel_l2*100:.2f}%)")

    return metrics, y_pred.cpu(), y.cpu(), x.cpu()


def cross_resolution_eval():
    print("\n" + "=" * 70)
    print("STEP 3: Cross-Resolution Evaluation")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_trained_model(device)
    x_norm, y_norm = get_train_normalizers(device)

    all_metrics = {}
    all_predictions = {}

    for res in TEST_RESOLUTIONS:
        result = evaluate_at_resolution(model, res, x_norm, y_norm, device)
        if result is not None:
            metrics, y_pred, y_true, x_input = result
            all_metrics[res] = metrics
            all_predictions[res] = (y_pred, y_true, x_input)

    # Save metrics
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "cross_resolution_metrics.json"), "w") as f:
        json.dump(all_metrics, f, indent=2)

    # Print summary table
    print(f"\n  {'Resolution':>12} | {'Rel L2':>10} | {'MSE':>12} | {'RMSE':>10} | {'MAE':>10}")
    print("  " + "-" * 62)
    for res in TEST_RESOLUTIONS:
        if res in all_metrics:
            m = all_metrics[res]
            print(f"  {res:>4}x{res:<4}     | {m['rel_l2']:>9.4f}  | {m['mse']:>11.6f} | {m['rmse']:>9.6f} | {m['mae']:>9.6f}")

    return all_metrics, all_predictions


# ── Step 4: Timing benchmarks ────────────────────────────────────────────

def timing_benchmarks(n_timing_samples=20, n_warmup=5):
    print("\n" + "=" * 70)
    print("STEP 4: Timing Benchmarks (FNO vs Spectral Solver)")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_trained_model(device)
    x_norm, y_norm = get_train_normalizers(device)

    timing_results = {}

    for res in TEST_RESOLUTIONS:
        print(f"\n  [{res}x{res}]")

        # --- FNO inference time ---
        in_path, out_path = data_paths(res)
        if not os.path.exists(in_path):
            print(f"    Data not found, skipping.")
            continue

        x, y = load_navier_stokes(in_path, out_path)
        x_sample = x_norm.encode(x[:n_timing_samples].to(device))

        # Warmup
        model.eval()
        with torch.no_grad():
            for _ in range(n_warmup):
                _ = model(x_sample[:1])
            if device.type == "cuda":
                torch.cuda.synchronize()

        # Timed runs
        fno_times = []
        with torch.no_grad():
            for i in range(n_timing_samples):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = y_norm.decode(model(x_sample[i:i+1]))
                if device.type == "cuda":
                    torch.cuda.synchronize()
                fno_times.append(time.perf_counter() - t0)

        fno_mean = np.mean(fno_times)
        fno_std = np.std(fno_times)

        # --- Spectral solver time ---
        # Fair comparison: the FNO predicts the output snapshot in one forward
        # pass. The equivalent solver work is generating the 10 input snapshots
        # + 1 output snapshot from scratch (the full evolution from T_start to
        # T_end), which is what the data generation pipeline does per sample.
        rng = np.random.default_rng(SEED + 100)
        forcing_hat = get_forcing(res)

        delta_t = (11.0 - 10.0) / 10  # same as n_input_steps=10
        steps_per_snapshot = max(1, int(delta_t / 1e-2))
        n_snapshots = 11  # 10 input + 1 output snapshot

        solver_times = []
        for i in range(n_timing_samples):
            omega0 = random_vorticity_ic(res, rng)
            t0 = time.perf_counter()
            # Evolve through all snapshots (same work as data generation)
            omega = omega0
            for _ in range(n_snapshots):
                omega = solve_ns_spectral(omega, VISCOSITY, 1e-2,
                                          steps_per_snapshot, res, forcing_hat)
            solver_times.append(time.perf_counter() - t0)

        solver_mean = np.mean(solver_times)
        solver_std = np.std(solver_times)
        speedup = solver_mean / fno_mean if fno_mean > 0 else float('inf')

        timing_results[res] = {
            'fno_mean_s': fno_mean,
            'fno_std_s': fno_std,
            'solver_mean_s': solver_mean,
            'solver_std_s': solver_std,
            'speedup': speedup,
        }

        print(f"    FNO:     {fno_mean*1000:.2f} ± {fno_std*1000:.2f} ms/sample")
        print(f"    Solver:  {solver_mean*1000:.2f} ± {solver_std*1000:.2f} ms/sample")
        print(f"    Speedup: {speedup:.1f}x")

    # Save timing results
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "timing_benchmarks.json"), "w") as f:
        json.dump(timing_results, f, indent=2)

    # Print summary table
    print(f"\n  {'Resolution':>12} | {'FNO (ms)':>12} | {'Solver (ms)':>12} | {'Speedup':>8}")
    print("  " + "-" * 55)
    for res in TEST_RESOLUTIONS:
        if res in timing_results:
            t = timing_results[res]
            print(f"  {res:>4}x{res:<4}     | {t['fno_mean_s']*1000:>11.2f} | {t['solver_mean_s']*1000:>11.2f} | {t['speedup']:>7.1f}x")

    return timing_results


# ── Step 5: Generate all deliverable plots ────────────────────────────────

def generate_plots(all_metrics, all_predictions, timing_results):
    print("\n" + "=" * 70)
    print("STEP 5: Generating Plots & Tables")
    print("=" * 70)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ── Plot 1: Training curves ──
    history_path = os.path.join(RESULTS_DIR, "training_history.json")
    if os.path.exists(history_path):
        with open(history_path) as f:
            history = json.load(f)

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))

        axes[0].plot(history['train_loss'], label='Train', alpha=0.8)
        axes[0].plot(history['val_loss'], label='Val', alpha=0.8)
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training & Validation Loss')
        axes[0].legend()
        axes[0].set_yscale('log')
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(history['val_rel_l2'], color='tab:red', alpha=0.8)
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Relative L2')
        axes[1].set_title('Validation Relative L2 Error')
        axes[1].grid(True, alpha=0.3)

        axes[2].plot(history['lr'], color='tab:green', alpha=0.8)
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('Learning Rate')
        axes[2].set_title('Learning Rate Schedule')
        axes[2].set_yscale('log')
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        path = os.path.join(RESULTS_DIR, "training_curves.png")
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {path}")

    # ── Plot 2: Accuracy vs Resolution table/bar chart ──
    if all_metrics:
        resolutions = sorted(all_metrics.keys())
        rel_l2_vals = [all_metrics[r]['rel_l2'] * 100 for r in resolutions]
        mse_vals = [all_metrics[r]['mse'] for r in resolutions]

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))

        colors = ['#2ecc71', '#3498db', '#e74c3c']
        labels = [f'{r}x{r}' for r in resolutions]

        bars = axes[0].bar(labels, rel_l2_vals, color=colors[:len(resolutions)], edgecolor='black', linewidth=0.5)
        axes[0].set_ylabel('Relative L2 Error (%)')
        axes[0].set_title(f'Accuracy vs Resolution\n(Trained on {TRAIN_RES}x{TRAIN_RES})')
        axes[0].grid(True, alpha=0.3, axis='y')
        for bar, val in zip(bars, rel_l2_vals):
            axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                        f'{val:.2f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')

        bars = axes[1].bar(labels, mse_vals, color=colors[:len(resolutions)], edgecolor='black', linewidth=0.5)
        axes[1].set_ylabel('MSE')
        axes[1].set_title(f'MSE vs Resolution\n(Trained on {TRAIN_RES}x{TRAIN_RES})')
        axes[1].grid(True, alpha=0.3, axis='y')
        axes[1].ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))

        plt.tight_layout()
        path = os.path.join(RESULTS_DIR, "accuracy_vs_resolution.png")
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {path}")

    # ── Plot 3: Speedup vs Accuracy Pareto plot ──
    if timing_results and all_metrics:
        fig, ax = plt.subplots(figsize=(8, 6))

        common_res = sorted(set(timing_results.keys()) & set(all_metrics.keys()))
        for i, res in enumerate(common_res):
            speedup = timing_results[res]['speedup']
            rel_l2 = all_metrics[res]['rel_l2'] * 100
            color = colors[i] if i < len(colors) else 'gray'
            ax.scatter(rel_l2, speedup, s=200, c=color, edgecolors='black',
                      linewidth=1, zorder=5, label=f'{res}x{res}')
            ax.annotate(f'{res}x{res}\n({rel_l2:.1f}%, {speedup:.0f}x)',
                       (rel_l2, speedup), textcoords="offset points",
                       xytext=(15, 5), fontsize=9)

        ax.set_xlabel('Relative L2 Error (%)', fontsize=12)
        ax.set_ylabel('Speedup over Spectral Solver', fontsize=12)
        ax.set_title('FNO Speedup vs Accuracy Trade-off\n(Pareto Frontier)', fontsize=13)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_axisbelow(True)

        plt.tight_layout()
        path = os.path.join(RESULTS_DIR, "speedup_vs_accuracy.png")
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {path}")

    # ── Plot 4: Error heatmaps at each resolution ──
    if all_predictions:
        n_res = len(all_predictions)
        n_show = 3  # show 3 samples per resolution

        fig = plt.figure(figsize=(5 * 4, 4 * n_res * n_show))
        plot_idx = 1
        total_plots = n_res * n_show * 4

        for res in sorted(all_predictions.keys()):
            y_pred, y_true, x_input = all_predictions[res]
            errors = (y_pred - y_true).abs()
            mse_per = ((y_pred - y_true) ** 2).mean(dim=(1, 2))

            # Pick best, median, worst
            order = torch.argsort(mse_per)
            sample_indices = [
                order[0].item(),                    # best
                order[len(order) // 2].item(),      # median
                order[-1].item(),                    # worst
            ]

            for si, idx in enumerate(sample_indices):
                quality = ['Best', 'Median', 'Worst'][si]

                # Handle multi-timestep input: show last timestep
                if x_input.dim() == 4:
                    x_show = x_input[idx, :, :, -1].numpy()
                else:
                    x_show = x_input[idx].numpy()

                panels = [
                    (x_show, f'Input (last t)', 'RdYlBu_r'),
                    (y_true[idx].numpy(), 'Ground Truth', 'RdYlBu_r'),
                    (y_pred[idx].numpy(), 'FNO Prediction', 'RdYlBu_r'),
                    (errors[idx].numpy(), f'|Error| ({quality})', 'hot'),
                ]

                for pi, (arr, title, cmap) in enumerate(panels):
                    ax = fig.add_subplot(n_res * n_show, 4, plot_idx)
                    im = ax.imshow(arr, cmap=cmap)
                    ax.set_title(f'{res}x{res} — {title}', fontsize=9)
                    ax.axis('off')
                    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                    plot_idx += 1

        fig.suptitle(f'FNO Predictions Across Resolutions (Trained on {TRAIN_RES}x{TRAIN_RES})',
                     fontsize=14, fontweight='bold', y=1.01)
        plt.tight_layout()
        path = os.path.join(RESULTS_DIR, "error_heatmaps.png")
        plt.savefig(path, dpi=120, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {path}")

    # ── Plot 5: Timing comparison bar chart ──
    if timing_results:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        resolutions = sorted(timing_results.keys())
        labels = [f'{r}x{r}' for r in resolutions]
        fno_times = [timing_results[r]['fno_mean_s'] * 1000 for r in resolutions]
        solver_times = [timing_results[r]['solver_mean_s'] * 1000 for r in resolutions]
        speedups = [timing_results[r]['speedup'] for r in resolutions]

        x_pos = np.arange(len(resolutions))
        width = 0.35
        axes[0].bar(x_pos - width/2, solver_times, width, label='Spectral Solver',
                    color='#e74c3c', edgecolor='black', linewidth=0.5)
        axes[0].bar(x_pos + width/2, fno_times, width, label='FNO',
                    color='#2ecc71', edgecolor='black', linewidth=0.5)
        axes[0].set_xlabel('Resolution')
        axes[0].set_ylabel('Time per sample (ms)')
        axes[0].set_title('Inference Time Comparison')
        axes[0].set_xticks(x_pos)
        axes[0].set_xticklabels(labels)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3, axis='y')
        axes[0].set_yscale('log')

        bars = axes[1].bar(labels, speedups, color=['#2ecc71', '#3498db', '#e74c3c'][:len(resolutions)],
                          edgecolor='black', linewidth=0.5)
        axes[1].set_xlabel('Resolution')
        axes[1].set_ylabel('Speedup (x)')
        axes[1].set_title('FNO Speedup over Spectral Solver')
        axes[1].grid(True, alpha=0.3, axis='y')
        for bar, val in zip(bars, speedups):
            axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                        f'{val:.1f}x', ha='center', va='bottom', fontsize=11, fontweight='bold')

        plt.tight_layout()
        path = os.path.join(RESULTS_DIR, "timing_comparison.png")
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {path}")

    # ── Save comprehensive results table as text ──
    summary_path = os.path.join(RESULTS_DIR, "experiment_summary.txt")
    with open(summary_path, "w") as f:
        f.write("=" * 70 + "\n")
        f.write("EELISA FNO Experiment — Full Results Summary\n")
        f.write("=" * 70 + "\n\n")

        f.write(f"Training resolution: {TRAIN_RES}x{TRAIN_RES}\n")
        f.write(f"Training samples: {N_TRAIN}\n")
        f.write(f"Model: FNO2d (modes={MODES}, width={WIDTH}, layers={N_LAYERS})\n")
        f.write(f"Viscosity: {VISCOSITY}\n\n")

        if all_metrics:
            f.write("Accuracy Table (trained on 64x64, zero-shot on others):\n")
            f.write(f"  {'Resolution':>12} | {'Rel L2 (%)':>10} | {'MSE':>12} | {'RMSE':>10} | {'MAE':>10}\n")
            f.write("  " + "-" * 62 + "\n")
            for res in sorted(all_metrics.keys()):
                m = all_metrics[res]
                f.write(f"  {res:>4}x{res:<4}     | {m['rel_l2']*100:>9.2f}  | {m['mse']:>11.6f} | {m['rmse']:>9.6f} | {m['mae']:>9.6f}\n")
            f.write("\n")

        if timing_results:
            f.write("Timing Benchmarks:\n")
            f.write(f"  {'Resolution':>12} | {'FNO (ms)':>12} | {'Solver (ms)':>12} | {'Speedup':>8}\n")
            f.write("  " + "-" * 55 + "\n")
            for res in sorted(timing_results.keys()):
                t = timing_results[res]
                f.write(f"  {res:>4}x{res:<4}     | {t['fno_mean_s']*1000:>11.2f} | {t['solver_mean_s']*1000:>11.2f} | {t['speedup']:>7.1f}x\n")

    print(f"  Saved: {summary_path}")
    print(f"\n  All results saved to {RESULTS_DIR}/")


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Run full EELISA FNO experiment')
    parser.add_argument('--skip_gen', action='store_true', help='Skip data generation')
    parser.add_argument('--skip_train', action='store_true', help='Skip training (use existing checkpoint)')
    parser.add_argument('--eval_only', action='store_true', help='Only run evaluation + plots')
    args = parser.parse_args()

    print("=" * 70)
    print("EELISA FNO Experiment Pipeline")
    print(f"  Train: {TRAIN_RES}x{TRAIN_RES} ({N_TRAIN} samples)")
    print(f"  Test:  {TEST_RESOLUTIONS} ({N_TEST} samples each)")
    print(f"  Model: FNO2d (modes={MODES}, width={WIDTH}, layers={N_LAYERS})")
    print("=" * 70)

    if args.eval_only:
        args.skip_gen = True
        args.skip_train = True

    # Step 1
    if not args.skip_gen:
        generate_all_data()
    else:
        print("\n[Skipping data generation]")

    # Step 2
    if not args.skip_train:
        train_on_64()
    else:
        print("\n[Skipping training]")

    # Step 3
    all_metrics, all_predictions = cross_resolution_eval()

    # Step 4
    timing_results = timing_benchmarks()

    # Step 5
    generate_plots(all_metrics, all_predictions, timing_results)

    print("\n" + "=" * 70)
    print("EXPERIMENT COMPLETE")
    print(f"All results in: {RESULTS_DIR}/")
    print("=" * 70)


if __name__ == '__main__':
    main()
