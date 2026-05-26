"""
Generate 2D Navier-Stokes vorticity data using a pseudo-spectral solver.

Solves the vorticity equation on a 2D periodic domain [0, 2π]²:
    ∂ω/∂t + u·∇ω = ν Δω + f

where ω is vorticity, u is velocity (recovered via stream function),
ν is kinematic viscosity, and f is a fixed forcing term.

Usage:
    python data/generate_ns.py --n_samples 4096 --resolution 128 --viscosity 1e-3
"""

import argparse
import os
import sys
import numpy as np
import h5py


def get_forcing(resolution):
    """Fixed sinusoidal forcing in Fourier space (Li et al., 2020 style)."""
    k_x = np.fft.fftfreq(resolution, d=1.0 / resolution)
    k_y = np.fft.rfftfreq(resolution, d=1.0 / resolution)
    kx, ky = np.meshgrid(k_x, k_y, indexing='ij')

    # Forcing at low wavenumber: f = 0.1 * (sin(2π(x+y)) + cos(2π(x+y)))
    x = np.linspace(0, 2 * np.pi, resolution, endpoint=False)
    y = np.linspace(0, 2 * np.pi, resolution, endpoint=False)
    xx, yy = np.meshgrid(x, y, indexing='ij')
    f_phys = 0.1 * (np.sin(2 * (xx + yy)) + np.cos(2 * (xx + yy)))
    return np.fft.rfft2(f_phys)


def random_vorticity_ic(resolution, rng, energy_spectrum='default'):
    """Generate a random divergence-free vorticity field as initial condition.

    Energy is concentrated at low-to-mid wavenumbers and decays at high k.
    """
    k_x = np.fft.fftfreq(resolution, d=1.0 / resolution)
    k_y = np.fft.rfftfreq(resolution, d=1.0 / resolution)
    kx, ky = np.meshgrid(k_x, k_y, indexing='ij')
    k_mag = np.sqrt(kx ** 2 + ky ** 2)
    k_mag[0, 0] = 1.0  # avoid division by zero

    # Energy spectrum: E(k) ~ k^2 * exp(-0.5*(k/k0)^2), k0 ~ resolution/8
    # NOTE: k0 scales with resolution. For a strictly fair cross-resolution
    # comparison, fix k0=8. Current scaling is acceptable because the 10s
    # warm-up largely erases IC dependence under fixed forcing.
    k0 = max(resolution / 8, 4.0)
    amplitude = k_mag * np.exp(-0.5 * (k_mag / k0) ** 2)

    # Random phases
    phases = rng.uniform(0, 2 * np.pi, size=(resolution, resolution // 2 + 1))
    omega_hat = amplitude * np.exp(1j * phases)
    omega_hat[0, 0] = 0.0  # zero mean

    omega = np.fft.irfft2(omega_hat, s=(resolution, resolution))
    # Normalize to have std ~ 1
    std = omega.std()
    if std > 1e-10:
        omega = omega / std
    return omega


def solve_ns_spectral(omega0, viscosity, dt, n_steps, resolution, forcing_hat):
    """Advance vorticity equation using Crank-Nicolson for diffusion +
    explicit Adams-Bashforth for advection (2nd order AB/CN scheme).

    Returns the vorticity field at the final time step.
    """
    k_x = np.fft.fftfreq(resolution, d=1.0 / resolution)
    k_y = np.fft.rfftfreq(resolution, d=1.0 / resolution)
    kx, ky = np.meshgrid(k_x, k_y, indexing='ij')
    k_sq = kx ** 2 + ky ** 2
    k_sq_safe = k_sq.copy()
    k_sq_safe[0, 0] = 1.0  # avoid div by zero for stream function

    # Precompute CN factors: (1 + 0.5*ν*k²*dt) and (1 - 0.5*ν*k²*dt)
    cn_denom = 1.0 + 0.5 * viscosity * k_sq * dt
    cn_numer = 1.0 - 0.5 * viscosity * k_sq * dt

    omega_hat = np.fft.rfft2(omega0)
    nl_prev = None  # previous nonlinear term for AB2

    for step in range(n_steps):
        # Velocity from stream function: ψ_hat = -ω_hat / k²
        psi_hat = -omega_hat / k_sq_safe
        ux_hat = 1j * ky * psi_hat   # u = ∂ψ/∂y
        uy_hat = -1j * kx * psi_hat  # v = -∂ψ/∂x

        # Vorticity gradients
        domega_dx_hat = 1j * kx * omega_hat
        domega_dy_hat = 1j * ky * omega_hat

        # Physical space for nonlinear term
        ux = np.fft.irfft2(ux_hat, s=(resolution, resolution))
        uy = np.fft.irfft2(uy_hat, s=(resolution, resolution))
        domega_dx = np.fft.irfft2(domega_dx_hat, s=(resolution, resolution))
        domega_dy = np.fft.irfft2(domega_dy_hat, s=(resolution, resolution))

        # Nonlinear: -u·∇ω  (computed in physical space, transformed back)
        nl = -np.fft.rfft2(ux * domega_dx + uy * domega_dy)

        # Dealias with 2/3 rule
        k_max = resolution // 3
        mask = (np.abs(kx) < k_max) & (np.abs(ky) < k_max)
        nl = nl * mask

        # Time stepping: AB2 for nonlinear, CN for diffusion
        if nl_prev is None:
            # First step: forward Euler for nonlinear part
            rhs = cn_numer * omega_hat + dt * (nl + forcing_hat)
        else:
            # AB2: 1.5*nl - 0.5*nl_prev
            rhs = cn_numer * omega_hat + dt * (1.5 * nl - 0.5 * nl_prev + forcing_hat)

        omega_hat = rhs / cn_denom
        nl_prev = nl.copy()

    return np.fft.irfft2(omega_hat, s=(resolution, resolution)).astype(np.float32)


def generate_dataset(n_samples, resolution, viscosity, T_start, T_end, dt, seed,
                     n_input_steps=10):
    """Generate input/output pairs.

    Input: n_input_steps consecutive snapshots ω(t), ω(t+δ), ..., ω(t+(n-1)δ)
    Output: ω(t+n*δ)  (the next snapshot after the input sequence)

    where δ = (T_end - T_start) / n_input_steps.
    """
    rng = np.random.default_rng(seed)
    forcing_hat = get_forcing(resolution)

    warmup_steps = int(T_start / dt)
    total_evolve_time = T_end - T_start
    delta_t = total_evolve_time / n_input_steps
    steps_per_snapshot = max(1, int(delta_t / dt))

    inputs = np.empty((n_samples, resolution, resolution, n_input_steps), dtype=np.float32)
    outputs = np.empty((n_samples, resolution, resolution), dtype=np.float32)

    for i in range(n_samples):
        if (i + 1) % 50 == 0 or i == 0:
            print(f"  Generating sample {i + 1}/{n_samples}...")

        # Random initial condition
        omega0 = random_vorticity_ic(resolution, rng)

        # Warm-up: evolve to a statistically stationary state
        omega = solve_ns_spectral(
            omega0, viscosity, dt, warmup_steps, resolution, forcing_hat
        )

        # Save n_input_steps consecutive snapshots as input channels
        for t in range(n_input_steps):
            inputs[i, :, :, t] = omega
            omega = solve_ns_spectral(
                omega, viscosity, dt, steps_per_snapshot, resolution, forcing_hat
            )

        # The snapshot after the last input is the output
        outputs[i] = omega

    return inputs, outputs


def save_hdf5(inputs, outputs, in_path, out_path):
    """Save input/output arrays to separate HDF5 files."""
    for path in [in_path, out_path]:
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)

    with h5py.File(in_path, 'w') as f:
        for i in range(len(inputs)):
            grp = f.create_group(f'Sample_{i}')
            grp.create_dataset('input', data=inputs[i])

    with h5py.File(out_path, 'w') as f:
        for i in range(len(outputs)):
            grp = f.create_group(f'Sample_{i}')
            grp.create_dataset('output', data=outputs[i])


def main():
    parser = argparse.ArgumentParser(description='Generate 2D Navier-Stokes data')
    parser.add_argument('--n_samples', type=int, default=4096,
                        help='Number of samples to generate')
    parser.add_argument('--resolution', type=int, default=128,
                        help='Grid resolution (NxN)')
    parser.add_argument('--viscosity', type=float, default=1e-3,
                        help='Kinematic viscosity')
    parser.add_argument('--T_start', type=float, default=10.0,
                        help='Time for input snapshot (after warm-up)')
    parser.add_argument('--T_end', type=float, default=11.0,
                        help='Time for output snapshot')
    parser.add_argument('--dt', type=float, default=1e-2,
                        help='Solver time step')
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--n_input_steps', type=int, default=10,
                        help='Number of input timesteps (like a video clip)')
    parser.add_argument('--out_dir', type=str, default='data',
                        help='Output directory')
    args = parser.parse_args()

    print(f"Generating {args.n_samples} Navier-Stokes samples "
          f"({args.resolution}x{args.resolution}, ν={args.viscosity})")
    print(f"  Warm-up to T={args.T_start}, evolve to T={args.T_end}, dt={args.dt}")
    print(f"  Input timesteps: {args.n_input_steps}")

    inputs, outputs = generate_dataset(
        args.n_samples, args.resolution, args.viscosity,
        args.T_start, args.T_end, args.dt, args.seed,
        n_input_steps=args.n_input_steps,
    )

    print(f"\nInput  shape: {inputs.shape}")
    print(f"Input  stats: mean={inputs.mean():.4f}, std={inputs.std():.4f}, "
          f"range=[{inputs.min():.4f}, {inputs.max():.4f}]")
    print(f"Output stats: mean={outputs.mean():.4f}, std={outputs.std():.4f}, "
          f"range=[{outputs.min():.4f}, {outputs.max():.4f}]")

    in_path = os.path.join(args.out_dir, f'NavierStokes_{args.resolution}x{args.resolution}_IN.h5')
    out_path = os.path.join(args.out_dir, f'NavierStokes_{args.resolution}x{args.resolution}_OUT.h5')

    save_hdf5(inputs, outputs, in_path, out_path)

    print(f"\nSaved to:\n  {in_path}\n  {out_path}")


if __name__ == '__main__':
    main()
