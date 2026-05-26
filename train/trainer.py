import torch
import numpy as np
import os
from Model.fno2d import FNO2d
from utils.loss import RelativeL2Loss, H1Loss, CombinedLoss
from data.loader import augment_periodic


def train_fno(
    x_train, y_train, x_val, y_val,
    y_normalizer=None, y_val_original=None,
    modes=20, width=128, n_layers=4,
    in_channels=1,
    epochs=300, batch_size=32,
    lr=1e-3, weight_decay=1e-4,
    patience=50,
    scheduler_type='onecycle',
    loss_type='combined',
    grad_clip=1.0,
    checkpoint_dir=None,
    seed=42,
    use_amp=True,
    spectral_dropout=0.1,
    augment=True,
):
    """Research-grade FNO training loop with improvements from
    neuraloperator (Li et al.) and FourCastNet (Pathak et al.).

    Key improvements over baseline:
    - Mixed precision training (AMP) following FourCastNet
    - OneCycleLR with warmup (better than plain cosine)
    - Spectral dropout regularization
    - Data augmentation (random flips/rotations for periodic domains)
    - Combined H1+Spectral loss
    - Periodic-aware finite differences in H1Loss (from neuraloperator)

    Args:
        x_train, y_train: Training data tensors.
        x_val, y_val: Validation data tensors.
        modes: Number of Fourier modes to keep per dimension.
        width: Channel width of intermediate layers.
        n_layers: Number of FNO spectral blocks.
        epochs: Maximum training epochs.
        batch_size: Mini-batch size.
        lr: Initial learning rate.
        weight_decay: AdamW weight decay.
        patience: Early stopping patience.
        scheduler_type: 'onecycle', 'cosine', or 'plateau'.
        loss_type: 'combined', 'h1', 'rel_l2', or 'mse'.
        grad_clip: Max gradient norm (0 to disable).
        checkpoint_dir: If set, saves best model checkpoint.
        seed: Random seed for reproducibility.
        use_amp: Whether to use automatic mixed precision.
        spectral_dropout: Dropout rate for spectral (Fourier) modes.
        augment: Whether to apply data augmentation (flips/rotations).

    Returns:
        model: Trained model (best validation state).
        history: Dict with train_loss, val_loss, val_rel_l2, lr per epoch.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = use_amp and device.type == "cuda"
    print(f"Device: {device} | AMP: {use_amp} | Augment: {augment}")

    model = FNO2d(modes, modes, width, n_layers=n_layers,
                  spectral_dropout=spectral_dropout,
                  in_channels=in_channels).to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {param_count:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Scheduler setup (OneCycleLR with warmup is the recommended default)
    steps_per_epoch = (len(x_train) + batch_size - 1) // batch_size
    if scheduler_type == 'onecycle':
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=lr,
            epochs=epochs, steps_per_epoch=steps_per_epoch,
            pct_start=0.1,  # 10% warmup
            anneal_strategy='cos',
            div_factor=10,       # start_lr = max_lr / 10
            final_div_factor=100  # end_lr = max_lr / 1000
        )
        step_per_batch = True
    elif scheduler_type == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        step_per_batch = False
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=patience // 3
        )
        step_per_batch = False

    # Loss functions — combined H1+spectral is the new default
    if loss_type == 'combined':
        loss_fn = CombinedLoss(alpha=1.0, spectral_weight=0.1)
    elif loss_type == 'h1':
        loss_fn = H1Loss(alpha=1.0, periodic=True)
    elif loss_type == 'rel_l2':
        loss_fn = RelativeL2Loss()
    else:
        loss_fn = torch.nn.MSELoss()

    rel_l2_fn = RelativeL2Loss()

    # AMP scaler (following FourCastNet pattern)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    x_train, y_train = x_train.to(device), y_train.to(device)
    x_val, y_val = x_val.to(device), y_val.to(device)

    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None

    history = {'train_loss': [], 'val_loss': [], 'val_rel_l2': [], 'lr': []}

    print(f"\n{'Epoch':>5} | {'Train Loss':>11} | {'Val Loss':>11} | {'Val Rel L2':>10} | {'LR':>10}")
    print("-" * 62)

    for epoch in range(epochs):
        # --- Training ---
        model.train()
        perm = torch.randperm(len(x_train), device=device)
        train_losses = []

        for i in range(0, len(x_train), batch_size):
            idx = perm[i:i + batch_size]
            bx, by = x_train[idx], y_train[idx]

            # Data augmentation for periodic domains
            if augment:
                bx, by = augment_periodic(bx, by)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, enabled=use_amp):
                pred = model(bx)
                loss = loss_fn(pred, by)

            scaler.scale(loss).backward()

            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            scaler.step(optimizer)
            scaler.update()

            if step_per_batch:
                scheduler.step()

            train_losses.append(loss.item())

        train_loss = np.mean(train_losses)

        # --- Validation ---
        model.eval()
        with torch.no_grad():
            with torch.autocast(device_type=device.type, enabled=use_amp):
                val_pred = model(x_val)
                val_loss = loss_fn(val_pred, y_val).item()
            # Compute relative L2 in original scale if normalizer is available
            if y_normalizer is not None and y_val_original is not None:
                val_pred_orig = y_normalizer.decode(val_pred.float())
                val_rel_l2 = rel_l2_fn(val_pred_orig, y_val_original).item()
            else:
                val_rel_l2 = rel_l2_fn(val_pred.float(), y_val).item()

        current_lr = optimizer.param_groups[0]['lr']
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_rel_l2'].append(val_rel_l2)
        history['lr'].append(current_lr)

        if not step_per_batch:
            if scheduler_type == 'cosine':
                scheduler.step()
            else:
                scheduler.step(val_loss)

        if (epoch + 1) % 10 == 0 or epoch < 5 or (epoch + 1) == epochs:
            print(f"{epoch + 1:5d} | {train_loss:11.6f} | {val_loss:11.6f} | {val_rel_l2:10.4f} | {current_lr:.2e}")

        # --- Early stopping ---
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\nEarly stopping at epoch {epoch + 1} (best val loss: {best_val_loss:.6f})")
                break

    model.load_state_dict(best_model_state)

    if checkpoint_dir:
        os.makedirs(checkpoint_dir, exist_ok=True)
        ckpt_path = os.path.join(checkpoint_dir, "best_model.pt")
        torch.save({
            'model_state_dict': best_model_state,
            'modes': modes, 'width': width, 'n_layers': n_layers,
            'spectral_dropout': spectral_dropout,
            'in_channels': in_channels,
            'best_val_loss': best_val_loss,
            'epoch': epoch + 1,
        }, ckpt_path)
        print(f"Checkpoint saved to {ckpt_path}")

    return model, history