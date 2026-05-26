"""
EELISA FNO Project — Improvements Script

Three targeted improvements:
  1. Diagnostic analysis: WHY does higher-res give lower error?
  2. Lower viscosity test (ν=1e-4): does the model generalize across physics?
  3. Multi-seed training (3 seeds): add error bars for statistical rigor

Usage:
    python run_improvements.py                  # Run all 3 improvements
    python run_improvements.py --diagnose       # Only run diagnostics (fast)
    python run_improvements.py --low_visc       # Only run low-viscosity test
    python run_improvements.py --multi_seed     # Only run multi-seed training
    python run_improvements.py --skip_gen       # Skip data generation steps
    python run_improvements.py --skip_train     # Skip training (use checkpoints)
"""

import argparse
import json
import os
import time
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from data.generate_ns import generate_dataset, save_hdf5
from data.loader import load_navier_stokes, GaussianNormalizer
from Model.fno2d import FNO2d
from train.trainer import train_fno
from utils.loss import RelativeL2Loss

# ── Config ────────────────────────────────────────────────────────────────

TRAIN_RES = 64
TEST_RESOLUTIONS = [64, 128, 256]
N_TRAIN = 4096
N_TEST = 200
VISCOSITY_HIGH = 1e-3   # original
VISCOSITY_LOW = 1e-4    # new — higher Reynolds, more turbulent
SEED = 42
SEEDS = [42, 137, 256]  # 3 seeds for multi-seed experiment
RESULTS_DIR = "results"
CHECKPOINT_DIR = "checkpoints"
CHECKPOINT_64 = os.path.join(CHECKPOINT_DIR, "best_model_64.pt")

# Training hyperparams (same as original)
MODES = 12
WIDTH = 64
N_LAYERS = 4
EPOCHS = 300
BATCH_SIZE = 32
LR = 1e-3
PATIENCE = 50


def data_paths(resolution, viscosity=VISCOSITY_HIGH):
    if viscosity == VISCOSITY_HIGH:
        return (
            f"data/NavierStokes_{resolution}x{resolution}_IN.h5",
            f"data/NavierStokes_{resolution}x{resolution}_OUT.h5",
        )
    else:
        visc_tag = f"_v{viscosity:.0e}".replace("+", "").replace("-", "m")
        return (
            f"data/NavierStokes_{resolution}x{resolution}{visc_tag}_IN.h5",
            f"data/NavierStokes_{resolution}x{resolution}{visc_tag}_OUT.h5",
        )


# ══════════════════════════════════════════════════════════════════════════
# IMPROVEMENT 1: Diagnostic analysis — why does higher-res give lower error?
# ══════════════════════════════════════════════════════════════════════════

def run_diagnostics():
    """Investigate why 128×128 and 256×256 have lower error than 64×64.

    Hypotheses tested:
      H1: Sample difficulty — the 200 test samples at 128/256 are "easier"
          than the 614 test samples at 64×64 (different seeds).
      H2: Spectral content — higher-res data has same low-k energy but more
          high-k energy that the FNO ignores; Rel L2 normalizes by ||y||
          which grows with high-k energy, deflating the ratio.
      H3: Aliasing — 64×64 is near the Kolmogorov scale for ν=1e-3, causing
          aliasing artifacts that hurt prediction quality.
    """
    print("\n" + "=" * 70)
    print("IMPROVEMENT 1: Diagnostic Analysis")
    print("Why does the FNO perform BETTER at unseen higher resolutions?")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model and normalizers
    model = _load_model(device)
    x_norm, y_norm = _get_train_normalizers(device)

    rel_l2_fn = RelativeL2Loss()
    diagnostics = {}

    for res in TEST_RESOLUTIONS:
        in_path, out_path = data_paths(res)
        if not os.path.exists(in_path):
            print(f"  [{res}x{res}] Data not found, skipping.")
            continue

        x, y = load_navier_stokes(in_path, out_path)

        # Use same test split logic as run_experiment.py
        if res == TRAIN_RES:
            torch.manual_seed(SEED)
            np.random.seed(SEED)
            n = len(x)
            indices = np.random.permutation(n)
            n_test = int(0.15 * n)
            test_idx = indices[:n_test]
            x, y = x[test_idx], y[test_idx]

        x_dev = x.to(device)
        y_dev = y.to(device)

        # --- Field statistics ---
        y_np = y.numpy()
        y_mean = y_np.mean()
        y_std = y_np.std()
        y_min = y_np.min()
        y_max = y_np.max()

        # --- Energy spectrum (azimuthally averaged) ---
        spectra = []
        for i in range(min(50, len(y_np))):
            fhat = np.fft.rfft2(y_np[i])
            power = np.abs(fhat) ** 2
            kx = np.fft.fftfreq(res, d=1.0 / res)
            ky = np.fft.rfftfreq(res, d=1.0 / res)
            KX, KY = np.meshgrid(kx, ky, indexing='ij')
            k_mag = np.sqrt(KX ** 2 + KY ** 2)
            k_bins = np.arange(0.5, res // 2 + 1, 1.0)
            spectrum = np.zeros(len(k_bins) - 1)
            for j in range(len(k_bins) - 1):
                mask = (k_mag >= k_bins[j]) & (k_mag < k_bins[j + 1])
                spectrum[j] = power[mask].sum() if mask.any() else 0.0
            spectra.append(spectrum)
        mean_spectrum = np.mean(spectra, axis=0)

        # Energy in modes 0-11 (what FNO uses) vs total
        energy_low = mean_spectrum[:min(12, len(mean_spectrum))].sum()
        energy_total = mean_spectrum.sum()
        energy_frac = energy_low / energy_total if energy_total > 0 else 0

        # --- Per-sample Rel L2 distribution ---
        x_enc = x_norm.encode(x_dev)
        model.eval()
        with torch.no_grad():
            preds = []
            bs = min(32, len(x_dev))
            for i in range(0, len(x_dev), bs):
                bp = y_norm.decode(model(x_enc[i:i + bs]))
                preds.append(bp)
            y_pred = torch.cat(preds, dim=0)

        # Per-sample metrics
        diff = (y_pred - y_dev).reshape(len(y_dev), -1)
        tgt = y_dev.reshape(len(y_dev), -1)
        per_sample_rel_l2 = (torch.norm(diff, dim=1) / torch.norm(tgt, dim=1)).cpu().numpy()
        per_sample_mse = (diff ** 2).mean(dim=1).cpu().numpy()

        # L2 norm of ground truth (denominator of Rel L2)
        per_sample_y_norm = torch.norm(tgt, dim=1).cpu().numpy()

        diag = {
            'n_samples': len(y),
            'y_mean': float(y_mean),
            'y_std': float(y_std),
            'y_range': [float(y_min), float(y_max)],
            'energy_in_modes_0_11': float(energy_frac),
            'rel_l2_mean': float(per_sample_rel_l2.mean()),
            'rel_l2_std': float(per_sample_rel_l2.std()),
            'rel_l2_median': float(np.median(per_sample_rel_l2)),
            'mse_mean': float(per_sample_mse.mean()),
            'mse_std': float(per_sample_mse.std()),
            'y_norm_mean': float(per_sample_y_norm.mean()),
            'y_norm_std': float(per_sample_y_norm.std()),
        }
        diagnostics[res] = diag
        diagnostics[res]['_spectrum'] = mean_spectrum.tolist()
        diagnostics[res]['_per_sample_rel_l2'] = per_sample_rel_l2.tolist()

        print(f"\n  [{res}x{res}] ({len(y)} samples)")
        print(f"    Field stats: mean={y_mean:.4f}, std={y_std:.4f}, range=[{y_min:.3f}, {y_max:.3f}]")
        print(f"    Energy in modes 0-11: {energy_frac*100:.1f}% of total")
        print(f"    ||y_true||₂ per sample: {per_sample_y_norm.mean():.2f} ± {per_sample_y_norm.std():.2f}")
        print(f"    Rel L2: {per_sample_rel_l2.mean()*100:.3f}% ± {per_sample_rel_l2.std()*100:.3f}%")
        print(f"    MSE:    {per_sample_mse.mean():.6f} ± {per_sample_mse.std():.6f}")

    # --- Generate diagnostic figure ---
    _plot_diagnostics(diagnostics)

    # --- Print conclusion ---
    print("\n" + "-" * 70)
    print("DIAGNOSIS:")
    if 64 in diagnostics and 256 in diagnostics:
        e64 = diagnostics[64]['energy_in_modes_0_11']
        e256 = diagnostics[256]['energy_in_modes_0_11']
        n64 = diagnostics[64]['y_norm_mean']
        n256 = diagnostics[256]['y_norm_mean']
        mse64 = diagnostics[64]['mse_mean']
        mse256 = diagnostics[256]['mse_mean']

        print(f"  1. Energy fraction in modes 0-11: {e64*100:.1f}% (64) vs {e256*100:.1f}% (256)")
        print(f"     → At 256×256, more energy is in high-k modes the FNO ignores.")
        print(f"     → But ||y_true||₂ grows ({n64:.1f} vs {n256:.1f}), inflating the denominator.")
        print(f"  2. MSE (absolute error): {mse64:.6f} (64) vs {mse256:.6f} (256)")
        print(f"     → If MSE is similar, then Rel L2 drops simply because ||y||₂ grows.")
        print(f"  3. Different test sets: 64×64 uses {diagnostics[64]['n_samples']} held-out training")
        print(f"     samples, 256×256 uses {diagnostics[256]['n_samples']} independently generated samples.")
        print(f"     → Seed differences may also contribute.")
    print("-" * 70)

    # Save diagnostics (without large arrays)
    diag_save = {}
    for res, d in diagnostics.items():
        diag_save[str(res)] = {k: v for k, v in d.items() if not k.startswith('_')}
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "diagnostics.json"), "w") as f:
        json.dump(diag_save, f, indent=2)
    print(f"\n  Saved: {RESULTS_DIR}/diagnostics.json")

    return diagnostics


def _plot_diagnostics(diagnostics):
    """Generate diagnostic figure with 4 panels."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    colors = {'64': '#2ecc71', '128': '#3498db', '256': '#e74c3c'}
    resolutions = sorted(diagnostics.keys())

    # Panel 1: Energy spectra
    ax = axes[0, 0]
    for res in resolutions:
        spectrum = diagnostics[res]['_spectrum']
        k = np.arange(1, len(spectrum) + 1)
        ax.loglog(k, spectrum, label=f'{res}×{res}', color=colors.get(str(res), 'gray'))
    ax.axvline(x=12, color='black', linestyle='--', alpha=0.5, label='FNO modes cutoff (k=12)')
    ax.set_xlabel('Wavenumber k')
    ax.set_ylabel('Energy E(k)')
    ax.set_title('Energy Spectra of Ground Truth')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Panel 2: Energy fraction in FNO modes
    ax = axes[0, 1]
    res_labels = [f'{r}×{r}' for r in resolutions]
    fracs = [diagnostics[r]['energy_in_modes_0_11'] * 100 for r in resolutions]
    bars = ax.bar(res_labels, fracs,
                  color=[colors.get(str(r), 'gray') for r in resolutions],
                  edgecolor='black', linewidth=0.5)
    for bar, val in zip(bars, fracs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax.set_ylabel('Energy in modes 0–11 (%)')
    ax.set_title('Fraction of Energy Captured by FNO')
    ax.grid(True, alpha=0.3, axis='y')

    # Panel 3: Per-sample Rel L2 distributions (box plot)
    ax = axes[1, 0]
    data_for_box = []
    labels_for_box = []
    for res in resolutions:
        arr = np.array(diagnostics[res]['_per_sample_rel_l2']) * 100
        data_for_box.append(arr)
        labels_for_box.append(f'{res}×{res}')
    bp = ax.boxplot(data_for_box, tick_labels=labels_for_box, patch_artist=True)
    for patch, res in zip(bp['boxes'], resolutions):
        patch.set_facecolor(colors.get(str(res), 'gray'))
        patch.set_alpha(0.7)
    ax.set_ylabel('Relative L2 Error (%)')
    ax.set_title('Per-Sample Error Distribution')
    ax.grid(True, alpha=0.3, axis='y')

    # Panel 4: ||y_true||₂ vs MSE decomposition
    ax = axes[1, 1]
    y_norms = [diagnostics[r]['y_norm_mean'] for r in resolutions]
    mses = [diagnostics[r]['mse_mean'] * 1e6 for r in resolutions]  # scale for visibility

    x_pos = np.arange(len(resolutions))
    width = 0.35
    ax2 = ax.twinx()

    b1 = ax.bar(x_pos - width / 2, y_norms, width, label='||y_true||₂ (mean)',
                color='steelblue', edgecolor='black', linewidth=0.5)
    b2 = ax2.bar(x_pos + width / 2, mses, width, label='MSE (×10⁻⁶)',
                 color='coral', edgecolor='black', linewidth=0.5)

    ax.set_xticks(x_pos)
    ax.set_xticklabels([f'{r}×{r}' for r in resolutions])
    ax.set_ylabel('||y_true||₂', color='steelblue')
    ax2.set_ylabel('MSE (×10⁻⁶)', color='coral')
    ax.set_title('Rel L2 Decomposition: Numerator vs Denominator')

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
    ax.grid(True, alpha=0.3, axis='y')

    fig.suptitle('Diagnostic: Why Higher Resolution → Lower Error?', fontsize=14, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "diagnostics.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Saved: {path}")


# ══════════════════════════════════════════════════════════════════════════
# IMPROVEMENT 2: Lower viscosity test (ν=1e-4)
# ══════════════════════════════════════════════════════════════════════════

def generate_low_viscosity_data():
    """Generate test data at ν=1e-4 (10× lower viscosity = more turbulent)."""
    print("\n" + "=" * 70)
    print("IMPROVEMENT 2a: Generate Low-Viscosity Data (ν=1e-4)")
    print("=" * 70)

    # Use smaller dt for stability at lower viscosity
    dt = 5e-3

    for res in TEST_RESOLUTIONS:
        in_path, out_path = data_paths(res, viscosity=VISCOSITY_LOW)

        if os.path.exists(in_path) and os.path.exists(out_path):
            print(f"  [{res}x{res}] Already exists, skipping.")
            continue

        n = N_TEST
        seed = SEED + 10 + TEST_RESOLUTIONS.index(res)

        print(f"\n  Generating {n} samples at {res}×{res}, ν={VISCOSITY_LOW} (seed={seed})...")
        t0 = time.time()
        inputs, outputs = generate_dataset(
            n_samples=n, resolution=res, viscosity=VISCOSITY_LOW,
            T_start=10.0, T_end=11.0, dt=dt, seed=seed,
            n_input_steps=10,
        )
        elapsed = time.time() - t0
        print(f"  [{res}x{res}] Generated in {elapsed:.1f}s")
        print(f"    Input shape: {inputs.shape}, Output shape: {outputs.shape}")

        save_hdf5(inputs, outputs, in_path, out_path)
        print(f"    Saved: {in_path}, {out_path}")


def evaluate_low_viscosity():
    """Evaluate the model (trained on ν=1e-3) on ν=1e-4 data."""
    print("\n" + "=" * 70)
    print("IMPROVEMENT 2b: Cross-Viscosity Evaluation")
    print("  Model trained on ν=1e-3, tested on ν=1e-4")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_model(device)
    x_norm, y_norm = _get_train_normalizers(device)

    rel_l2_fn = RelativeL2Loss()
    mse_fn = torch.nn.MSELoss()

    results = {}

    for res in TEST_RESOLUTIONS:
        in_path, out_path = data_paths(res, viscosity=VISCOSITY_LOW)
        if not os.path.exists(in_path):
            print(f"  [{res}x{res}] Low-viscosity data not found, skipping.")
            continue

        x, y = load_navier_stokes(in_path, out_path)
        x = x.to(device)
        y = y.to(device)

        x_enc = x_norm.encode(x)

        model.eval()
        with torch.no_grad():
            preds = []
            bs = min(32, len(x))
            for i in range(0, len(x), bs):
                bp = y_norm.decode(model(x_enc[i:i + bs]))
                preds.append(bp)
            y_pred = torch.cat(preds, dim=0)

            mse = mse_fn(y_pred, y).item()
            rmse = np.sqrt(mse)
            mae = torch.mean(torch.abs(y_pred - y)).item()
            rel_l2 = rel_l2_fn(y_pred, y).item()

        results[res] = {
            'resolution': res,
            'viscosity': VISCOSITY_LOW,
            'n_samples': len(y),
            'mse': mse, 'rmse': rmse, 'mae': mae, 'rel_l2': rel_l2,
        }

        print(f"  [{res}x{res}] (ν={VISCOSITY_LOW}): Rel L2 = {rel_l2*100:.2f}%, MSE = {mse:.6f}")

    # Load original ν=1e-3 results for comparison
    orig_path = os.path.join(RESULTS_DIR, "cross_resolution_metrics.json")
    orig_metrics = {}
    if os.path.exists(orig_path):
        with open(orig_path) as f:
            orig_metrics = json.load(f)

    # Print comparison table
    print(f"\n  {'Resolution':>12} | {'ν=1e-3 Rel L2':>14} | {'ν=1e-4 Rel L2':>14} | {'Degradation':>12}")
    print("  " + "-" * 62)
    for res in TEST_RESOLUTIONS:
        orig_rl2 = orig_metrics.get(str(res), {}).get('rel_l2', float('nan'))
        new_rl2 = results.get(res, {}).get('rel_l2', float('nan'))
        if not np.isnan(orig_rl2) and not np.isnan(new_rl2):
            ratio = new_rl2 / orig_rl2 if orig_rl2 > 0 else float('inf')
            print(f"  {res:>4}x{res:<4}     | {orig_rl2*100:>13.2f}% | {new_rl2*100:>13.2f}% | {ratio:>10.1f}×")

    # Save results
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "low_viscosity_metrics.json"), "w") as f:
        json.dump({str(k): v for k, v in results.items()}, f, indent=2)
    print(f"\n  Saved: {RESULTS_DIR}/low_viscosity_metrics.json")

    # Generate comparison plot
    _plot_viscosity_comparison(orig_metrics, results)

    return results


def _plot_viscosity_comparison(orig_metrics, low_visc_metrics):
    """Bar chart comparing ν=1e-3 vs ν=1e-4 accuracy."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    resolutions = sorted(low_visc_metrics.keys())
    labels = [f'{r}×{r}' for r in resolutions]
    x_pos = np.arange(len(resolutions))
    width = 0.35

    # Rel L2
    orig_rl2 = [orig_metrics.get(str(r), {}).get('rel_l2', 0) * 100 for r in resolutions]
    new_rl2 = [low_visc_metrics.get(r, {}).get('rel_l2', 0) * 100 for r in resolutions]

    axes[0].bar(x_pos - width / 2, orig_rl2, width, label='ν=1e-3 (training)',
                color='#2ecc71', edgecolor='black', linewidth=0.5)
    axes[0].bar(x_pos + width / 2, new_rl2, width, label='ν=1e-4 (unseen)',
                color='#e74c3c', edgecolor='black', linewidth=0.5)
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel('Relative L2 Error (%)')
    axes[0].set_title('Cross-Viscosity Generalization\n(Trained on ν=1e-3)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis='y')

    # MSE
    orig_mse = [orig_metrics.get(str(r), {}).get('mse', 0) for r in resolutions]
    new_mse = [low_visc_metrics.get(r, {}).get('mse', 0) for r in resolutions]

    axes[1].bar(x_pos - width / 2, orig_mse, width, label='ν=1e-3 (training)',
                color='#2ecc71', edgecolor='black', linewidth=0.5)
    axes[1].bar(x_pos + width / 2, new_mse, width, label='ν=1e-4 (unseen)',
                color='#e74c3c', edgecolor='black', linewidth=0.5)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel('MSE')
    axes[1].set_title('MSE Comparison Across Viscosities')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, axis='y')
    axes[1].ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "viscosity_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


# ══════════════════════════════════════════════════════════════════════════
# IMPROVEMENT 3: Multi-seed training with error bars
# ══════════════════════════════════════════════════════════════════════════

def train_multi_seed(skip_existing=True):
    """Train 3 models with different seeds and evaluate each.
    
    By default, skips seeds whose checkpoint already exists.
    """
    print("\n" + "=" * 70)
    print("IMPROVEMENT 3: Multi-Seed Training (3 seeds)")
    print(f"  Seeds: {SEEDS}")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    in_path, out_path = data_paths(TRAIN_RES)
    x_all, y_all = load_navier_stokes(in_path, out_path)

    all_seed_metrics = {}

    for seed_idx, seed in enumerate(SEEDS):
        ckpt_path = os.path.join(CHECKPOINT_DIR, f"best_model_64_seed{seed}.pt")

        print(f"\n{'─' * 50}")
        print(f"  Seed {seed} ({seed_idx + 1}/{len(SEEDS)})")
        print(f"{'─' * 50}")

        # Reuse original checkpoint for seed 42 if it exists
        if seed == SEED and not os.path.exists(ckpt_path) and os.path.exists(CHECKPOINT_64):
            import shutil
            shutil.copy2(CHECKPOINT_64, ckpt_path)
            print(f"  Copied existing checkpoint {CHECKPOINT_64} → {ckpt_path}")

        # --- Train ---
        if os.path.exists(ckpt_path) and skip_existing:
            print(f"  Checkpoint exists: {ckpt_path}, skipping training.")
        else:
            # Split data with this seed
            torch.manual_seed(seed)
            np.random.seed(seed)
            n = len(x_all)
            indices = np.random.permutation(n)
            n_test = int(0.15 * n)
            n_val = int(0.15 * n)
            train_idx = indices[n_test + n_val:]
            val_idx = indices[n_test:n_test + n_val]

            x_train, y_train = x_all[train_idx], y_all[train_idx]
            x_val, y_val = x_all[val_idx], y_all[val_idx]

            x_norm = GaussianNormalizer(x_train).to(device)
            y_norm = GaussianNormalizer(y_train).to(device)

            x_train_enc = x_norm.encode(x_train.to(device))
            x_val_enc = x_norm.encode(x_val.to(device))
            y_train_enc = y_norm.encode(y_train.to(device))
            y_val_orig = y_val.to(device)
            y_val_enc = y_norm.encode(y_val.to(device))

            in_channels = x_train_enc.shape[-1] if x_train_enc.dim() == 4 else 1

            t0 = time.time()
            model, history = train_fno(
                x_train_enc, y_train_enc, x_val_enc, y_val_enc,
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
                seed=seed,
                use_amp=True,
                spectral_dropout=0.0,
                augment=True,
            )
            train_time = time.time() - t0
            print(f"  Training time: {train_time:.1f}s ({train_time / 60:.1f} min)")

            # Save with seed-specific name
            default_ckpt = os.path.join(CHECKPOINT_DIR, "best_model.pt")
            if os.path.exists(default_ckpt):
                os.replace(default_ckpt, ckpt_path)
            print(f"  Saved: {ckpt_path}")

        # --- Evaluate across resolutions ---
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model = FNO2d(
            ckpt.get('modes', MODES), ckpt.get('modes', MODES),
            ckpt.get('width', WIDTH),
            n_layers=ckpt.get('n_layers', N_LAYERS),
            spectral_dropout=0.0,
            in_channels=ckpt.get('in_channels', 10),
        ).to(device)
        model.load_state_dict(ckpt['model_state_dict'])
        model.eval()

        # Rebuild normalizers for this seed's split
        torch.manual_seed(seed)
        np.random.seed(seed)
        n = len(x_all)
        indices = np.random.permutation(n)
        n_test = int(0.15 * n)
        n_val = int(0.15 * n)
        train_idx = indices[n_test + n_val:]

        x_norm = GaussianNormalizer(x_all[train_idx]).to(device)
        y_norm = GaussianNormalizer(y_all[train_idx]).to(device)

        seed_metrics = {}
        rel_l2_fn = RelativeL2Loss()
        mse_fn = torch.nn.MSELoss()

        for res in TEST_RESOLUTIONS:
            in_p, out_p = data_paths(res)
            if not os.path.exists(in_p):
                continue

            x, y = load_navier_stokes(in_p, out_p)

            if res == TRAIN_RES:
                # Use this seed's test split
                torch.manual_seed(seed)
                np.random.seed(seed)
                indices = np.random.permutation(len(x))
                n_test = int(0.15 * len(x))
                test_idx = indices[:n_test]
                x, y = x[test_idx], y[test_idx]

            x_dev = x.to(device)
            y_dev = y.to(device)
            x_enc = x_norm.encode(x_dev)

            with torch.no_grad():
                preds = []
                bs = min(32, len(x_dev))
                for i in range(0, len(x_dev), bs):
                    bp = y_norm.decode(model(x_enc[i:i + bs]))
                    preds.append(bp)
                y_pred = torch.cat(preds, dim=0)

                mse = mse_fn(y_pred, y_dev).item()
                rel_l2 = rel_l2_fn(y_pred, y_dev).item()

            seed_metrics[res] = {'rel_l2': rel_l2, 'mse': mse}
            print(f"    {res}x{res}: Rel L2 = {rel_l2*100:.3f}%, MSE = {mse:.6f}")

        all_seed_metrics[seed] = seed_metrics

    # --- Aggregate results ---
    print("\n" + "=" * 70)
    print("MULTI-SEED RESULTS (mean ± std across 3 seeds)")
    print("=" * 70)

    summary = {}
    for res in TEST_RESOLUTIONS:
        rl2_vals = [all_seed_metrics[s][res]['rel_l2'] for s in SEEDS if res in all_seed_metrics.get(s, {})]
        mse_vals = [all_seed_metrics[s][res]['mse'] for s in SEEDS if res in all_seed_metrics.get(s, {})]

        if rl2_vals:
            summary[res] = {
                'rel_l2_mean': float(np.mean(rl2_vals)),
                'rel_l2_std': float(np.std(rl2_vals)),
                'mse_mean': float(np.mean(mse_vals)),
                'mse_std': float(np.std(mse_vals)),
                'rel_l2_values': [float(v) for v in rl2_vals],
                'mse_values': [float(v) for v in mse_vals],
            }
            print(f"  {res}x{res}: Rel L2 = {np.mean(rl2_vals)*100:.3f}% ± {np.std(rl2_vals)*100:.3f}%"
                  f"  |  MSE = {np.mean(mse_vals):.6f} ± {np.std(mse_vals):.6f}")

    # Save
    os.makedirs(RESULTS_DIR, exist_ok=True)
    save_data = {
        'seeds': SEEDS,
        'per_seed': {str(s): {str(r): v for r, v in m.items()} for s, m in all_seed_metrics.items()},
        'summary': {str(r): v for r, v in summary.items()},
    }
    with open(os.path.join(RESULTS_DIR, "multi_seed_metrics.json"), "w") as f:
        json.dump(save_data, f, indent=2)
    print(f"\n  Saved: {RESULTS_DIR}/multi_seed_metrics.json")

    # Plot
    _plot_multi_seed(summary)

    return all_seed_metrics, summary


def _plot_multi_seed(summary):
    """Bar chart with error bars for multi-seed results."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    resolutions = sorted(summary.keys())
    labels = [f'{r}×{r}' for r in resolutions]
    colors = ['#2ecc71', '#3498db', '#e74c3c']

    # Rel L2 with error bars
    means = [summary[r]['rel_l2_mean'] * 100 for r in resolutions]
    stds = [summary[r]['rel_l2_std'] * 100 for r in resolutions]

    bars = axes[0].bar(labels, means, yerr=stds, capsize=8,
                       color=colors[:len(resolutions)], edgecolor='black', linewidth=0.5,
                       error_kw={'linewidth': 2, 'capthick': 2})
    for bar, m, s in zip(bars, means, stds):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + s + 0.005,
                     f'{m:.3f}%\n±{s:.3f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
    axes[0].set_ylabel('Relative L2 Error (%)')
    axes[0].set_title(f'Accuracy with Error Bars\n(3 seeds: {SEEDS})')
    axes[0].grid(True, alpha=0.3, axis='y')

    # MSE with error bars
    means_mse = [summary[r]['mse_mean'] for r in resolutions]
    stds_mse = [summary[r]['mse_std'] for r in resolutions]

    bars = axes[1].bar(labels, means_mse, yerr=stds_mse, capsize=8,
                       color=colors[:len(resolutions)], edgecolor='black', linewidth=0.5,
                       error_kw={'linewidth': 2, 'capthick': 2})
    axes[1].set_ylabel('MSE')
    axes[1].set_title(f'MSE with Error Bars\n(3 seeds: {SEEDS})')
    axes[1].grid(True, alpha=0.3, axis='y')
    axes[1].ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "multi_seed_results.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


# ══════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════

def _load_model(device):
    ckpt = torch.load(CHECKPOINT_64, map_location=device, weights_only=True)
    model = FNO2d(
        ckpt.get('modes', MODES), ckpt.get('modes', MODES),
        ckpt.get('width', WIDTH),
        n_layers=ckpt.get('n_layers', N_LAYERS),
        spectral_dropout=0.0,
        in_channels=ckpt.get('in_channels', 10),
    ).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    print(f"  Loaded model from {CHECKPOINT_64} (epoch {ckpt.get('epoch', '?')})")
    return model


def _get_train_normalizers(device):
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


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='EELISA FNO — Improvements')
    parser.add_argument('--diagnose', action='store_true',
                        help='Only run diagnostic analysis (fast, no training)')
    parser.add_argument('--low_visc', action='store_true',
                        help='Only run low-viscosity test')
    parser.add_argument('--multi_seed', action='store_true',
                        help='Only run multi-seed training')
    parser.add_argument('--skip_gen', action='store_true',
                        help='Skip data generation')
    parser.add_argument('--skip_train', action='store_true',
                        help='Skip training (use existing checkpoints)')
    args = parser.parse_args()

    run_all = not (args.diagnose or args.low_visc or args.multi_seed)

    print("=" * 70)
    print("EELISA FNO — Improvements Pipeline")
    print("=" * 70)

    # Improvement 1: Diagnostics (always fast)
    if args.diagnose or run_all:
        run_diagnostics()

    # Improvement 2: Low viscosity
    if args.low_visc or run_all:
        if not args.skip_gen:
            generate_low_viscosity_data()
        evaluate_low_viscosity()

    # Improvement 3: Multi-seed
    if args.multi_seed or run_all:
        train_multi_seed(skip_existing=not args.skip_train if hasattr(args, 'retrain') else True)

    print("\n" + "=" * 70)
    print("IMPROVEMENTS COMPLETE")
    print(f"All results in: {RESULTS_DIR}/")
    print("=" * 70)


if __name__ == '__main__':
    main()
