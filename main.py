import argparse
import torch
import numpy as np
import os

from data.loader import load_navier_stokes, GaussianNormalizer
from train.trainer import train_fno
from utils.loss import RelativeL2Loss


def _data_paths(resolution):
    return (
        f"data/NavierStokes_{resolution}x{resolution}_IN.h5",
        f"data/NavierStokes_{resolution}x{resolution}_OUT.h5",
    )


def prepare_data(resolution=128, seed=42, test_ratio=0.15, val_ratio=0.15):
    """Load, split, and normalize data. Returns everything needed for train/eval."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    data_in, data_out = _data_paths(resolution)
    x, y = load_navier_stokes(data_in, data_out)
    n = len(x)
    indices = np.random.permutation(n)

    n_test = int(test_ratio * n)
    n_val = int(val_ratio * n)

    test_idx = indices[:n_test]
    val_idx = indices[n_test:n_test + n_val]
    train_idx = indices[n_test + n_val:]

    x_train, y_train = x[train_idx], y[train_idx]
    x_val, y_val = x[val_idx], y[val_idx]
    x_test, y_test = x[test_idx], y[test_idx]

    print(f"Split — Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x_norm = GaussianNormalizer(x_train).to(device)
    y_norm = GaussianNormalizer(y_train).to(device)

    x_train = x_norm.encode(x_train.to(device))
    x_val = x_norm.encode(x_val.to(device))
    x_test = x_norm.encode(x_test.to(device))
    y_train = y_norm.encode(y_train.to(device))
    y_val_original = y_val.to(device)  # keep original scale for rel L2 metric
    y_val = y_norm.encode(y_val.to(device))
    y_test = y_test.to(device)  # keep original scale for final eval

    return {
        'x_train': x_train, 'y_train': y_train,
        'x_val': x_val, 'y_val': y_val, 'y_val_original': y_val_original,
        'x_test': x_test, 'y_test': y_test,
        'x_norm': x_norm, 'y_norm': y_norm,
        'device': device,
    }


# ── Train ─────────────────────────────────────────────────────────────────

def cmd_train(args):
    data = prepare_data(resolution=args.resolution, seed=args.seed)

    # Detect input channels from data shape
    in_channels = data['x_train'].shape[-1] if data['x_train'].dim() == 4 else 1

    model, history = train_fno(
        data['x_train'], data['y_train'],
        data['x_val'], data['y_val'],
        y_normalizer=data['y_norm'], y_val_original=data['y_val_original'],
        modes=args.modes, width=args.width, n_layers=args.n_layers,
        in_channels=in_channels,
        epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, weight_decay=args.weight_decay,
        patience=args.patience,
        scheduler_type=args.scheduler,
        loss_type=args.loss,
        grad_clip=args.grad_clip,
        checkpoint_dir=args.checkpoint_dir,
        seed=args.seed,
        use_amp=args.amp,
        spectral_dropout=args.spectral_dropout,
        augment=args.augment,
    )

    # Test evaluation in original scale
    _test_eval(model, data)


# ── Evaluate ──────────────────────────────────────────────────────────────

def cmd_eval(args):
    data = prepare_data(resolution=args.resolution, seed=args.seed)
    model = _load_model(args.checkpoint, data['device'], args)
    _test_eval(model, data)


# ── Visualize ─────────────────────────────────────────────────────────────

def cmd_visualize(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    data = prepare_data(resolution=args.resolution, seed=args.seed)
    model = _load_model(args.checkpoint, data['device'], args)

    model.eval()
    with torch.no_grad():
        y_pred = data['y_norm'].decode(model(data['x_test']))

    y_pred_np = y_pred.cpu().numpy()
    y_test_np = data['y_test'].cpu().numpy()

    # Decode test inputs back to original scale for display
    x_test_decoded = data['x_norm'].decode(data['x_test']).cpu().numpy()
    # For multi-timestep inputs [N,H,W,T], show the last timestep
    if x_test_decoded.ndim == 4:
        x_test_np = x_test_decoded[:, :, :, -1]
    else:
        x_test_np = x_test_decoded

    mse_per = np.mean((y_pred_np - y_test_np) ** 2, axis=(1, 2))
    order = np.argsort(mse_per)

    n_show = min(args.n_samples, len(y_test_np))
    third = max(n_show // 3, 1)
    show_idx = np.concatenate([
        order[:third],
        order[len(order) // 2: len(order) // 2 + third],
        order[-third:],
    ])[:n_show]

    fig = plt.figure(figsize=(20, 4 * n_show))
    gs = GridSpec(n_show, 4, figure=fig, hspace=0.35, wspace=0.3)

    for row, idx in enumerate(show_idx):
        for col, (arr, title, cmap) in enumerate([
            (x_test_np[idx],   f'Input t=-1 (#{idx})',  'RdYlBu_r'),
            (y_test_np[idx],   'Ground Truth',     'RdYlBu_r'),
            (y_pred_np[idx],   'Prediction',       'RdYlBu_r'),
            (np.abs(y_pred_np[idx] - y_test_np[idx]), f'|Error| MSE={mse_per[idx]:.5f}', 'hot'),
        ]):
            ax = fig.add_subplot(gs[row, col])
            im = ax.imshow(arr, cmap=cmap)
            ax.set_title(title, fontsize=10)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle('FNO2D — Test Set Predictions', fontsize=14, fontweight='bold')
    out = args.output
    plt.savefig(out, dpi=150, bbox_inches='tight')
    print(f"Saved visualization to {out}")


# ── Helpers ───────────────────────────────────────────────────────────────

def _load_model(ckpt_path, device, args):
    from Model.fno2d import FNO2d

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = FNO2d(
        ckpt.get('modes', args.modes),
        ckpt.get('modes', args.modes),
        ckpt.get('width', args.width),
        n_layers=ckpt.get('n_layers', args.n_layers),
        spectral_dropout=ckpt.get('spectral_dropout', 0.0),
        in_channels=ckpt.get('in_channels', 1),
    ).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    print(f"Loaded checkpoint from {ckpt_path} (epoch {ckpt.get('epoch', '?')})")
    return model


def _test_eval(model, data):
    model.eval()
    rel_l2_fn = RelativeL2Loss()
    mse_fn = torch.nn.MSELoss()

    with torch.no_grad():
        y_pred = data['y_norm'].decode(model(data['x_test']))
        y_test = data['y_test']

        mse = mse_fn(y_pred, y_test).item()
        rmse = np.sqrt(mse)
        mae = torch.mean(torch.abs(y_pred - y_test)).item()
        rel_l2 = rel_l2_fn(y_pred, y_test).item()

    n = len(y_test)
    print(f"\nTest Metrics ({n} samples, original scale):")
    print(f"  MSE:         {mse:.6f}")
    print(f"  RMSE:        {rmse:.6f}")
    print(f"  MAE:         {mae:.6f}")
    print(f"  Relative L2: {rel_l2:.4f} ({rel_l2 * 100:.2f}%)")

    sample_mse = np.mean((y_pred.cpu().numpy() - y_test.cpu().numpy()) ** 2, axis=(1, 2))
    print(f"\nPer-sample MSE — min: {sample_mse.min():.6f}, "
          f"median: {np.median(sample_mse):.6f}, max: {sample_mse.max():.6f}")


# ── CLI ───────────────────────────────────────────────────────────────────

def _add_common(p):
    p.add_argument('--modes',     type=int,   default=20)
    p.add_argument('--width',     type=int,   default=128)
    p.add_argument('--n_layers',  type=int,   default=4)
    p.add_argument('--seed',      type=int,   default=42)
    p.add_argument('--resolution', type=int,  default=128,
                   help='Data resolution (matches filename NavierStokes_RxR_*.h5)')


def main():
    parser = argparse.ArgumentParser(description='FNO2D for Navier-Stokes')
    sub = parser.add_subparsers(dest='command', required=True)

    # train
    p_train = sub.add_parser('train', help='Train the FNO model')
    _add_common(p_train)
    p_train.add_argument('--epochs',      type=int,   default=300)
    p_train.add_argument('--batch_size',  type=int,   default=32)
    p_train.add_argument('--lr',          type=float, default=1e-3)
    p_train.add_argument('--weight_decay', type=float, default=1e-4)
    p_train.add_argument('--patience',    type=int,   default=50)
    p_train.add_argument('--scheduler',   default='onecycle', choices=['onecycle', 'cosine', 'plateau'])
    p_train.add_argument('--loss',        default='rel_l2', choices=['combined', 'h1', 'rel_l2', 'mse'])
    p_train.add_argument('--grad_clip',   type=float, default=8.0)
    p_train.add_argument('--checkpoint_dir', default='checkpoints')
    p_train.add_argument('--amp',         action='store_true', default=True, help='Use mixed precision (AMP)')
    p_train.add_argument('--no-amp',      dest='amp', action='store_false', help='Disable mixed precision')
    p_train.add_argument('--spectral_dropout', type=float, default=0.0, help='Spectral dropout rate')
    p_train.add_argument('--augment',     action='store_true', default=True, help='Use data augmentation')
    p_train.add_argument('--no-augment',  dest='augment', action='store_false', help='Disable data augmentation')

    # eval
    p_eval = sub.add_parser('eval', help='Evaluate a trained checkpoint')
    _add_common(p_eval)
    p_eval.add_argument('--checkpoint', required=True, help='Path to .pt checkpoint')

    # visualize
    p_vis = sub.add_parser('visualize', help='Generate prediction visualizations')
    _add_common(p_vis)
    p_vis.add_argument('--checkpoint', required=True, help='Path to .pt checkpoint')
    p_vis.add_argument('--n_samples', type=int, default=12)
    p_vis.add_argument('--output', default='predictions.png')

    args = parser.parse_args()

    if args.command == 'train':
        cmd_train(args)
    elif args.command == 'eval':
        cmd_eval(args)
    elif args.command == 'visualize':
        cmd_visualize(args)


if __name__ == '__main__':
    main()

