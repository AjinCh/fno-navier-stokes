# Fourier Neural Operator for 2D Navier-Stokes Equations

A PyTorch implementation of Fourier Neural Operators (FNOs) for solving 2D incompressible Navier-Stokes equations. This project investigates FNO's computational efficiency compared to classical spectral solvers and its generalization capability across resolutions.

## Research Context

This project is part of the **EELISA Programme** (Madrid) and addresses the following research question:

> "How much computational cost can FNOs save over classical spectral solvers for 2D Navier-Stokes, and at what accuracy trade-off? Can an FNO trained on coarse (64×64) simulations generalize to finer grids (128×128, 256×256) without retraining?"

## Key Features

- **Multi-resolution training and evaluation**: Train on 64×64, evaluate on 64×64, 128×128, and 256×256
- **Zero-shot cross-resolution generalization**: Leverage FFT-based architecture for resolution-aware inference
- **Optimized training pipeline**:
  - Mixed precision training (AMP) following FourCastNet
  - Multiple loss functions (Relative L2, H1, Combined)
  - Adaptive learning rate scheduling (OneCycle, Cosine Annealing)
  - Spectral dropout for regularization
  - Data augmentation for periodic boundary conditions
- **Comprehensive evaluation**:
  - Accuracy metrics (Relative L2, MSE, MAE)
  - Speed benchmarks (FNO vs. spectral solvers)
  - Error heatmaps and Pareto analysis

## Project Structure

```
fno_project/
├── Model/                          # Neural network architectures
│   ├── fno2d.py                   # Main FNO2d model
│   └── spectral_conv.py           # Spectral convolution layer
├── data/                           # Data loading and generation
│   ├── loader.py                  # Data loading utilities
│   ├── generate_ns.py             # Navier-Stokes data generation
│   └── NavierStokes_*_*.h5        # Pre-generated datasets
├── train/                          # Training pipeline
│   └── trainer.py                 # Training loop and utilities
├── utils/                          # Utility functions
│   └── loss.py                    # Loss functions
├── main.py                         # Main training script
├── run_experiment.py              # Multi-seed experiment runner
├── run_improvements.py            # Training improvements comparison
├── generate_prediction_animation.py# Visualization utilities
└── quick_animation.py             # Quick animation generation
```

## Installation

### Prerequisites
- Python 3.8+
- CUDA 11.0+ (recommended for GPU acceleration)

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/fno-navier-stokes.git
cd fno-navier-stokes

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### 1. Prepare Data

Pre-generated datasets are included. To generate custom Navier-Stokes data:

```bash
python data/generate_ns.py --resolution 64 --num_samples 4096 --seed 42
python data/generate_ns.py --resolution 128 --num_samples 200 --seed 42
python data/generate_ns.py --resolution 256 --num_samples 200 --seed 42
```

### 2. Train FNO Model

Train on 64×64 data:

```bash
python main.py --resolution 64 --modes 20 --width 128 --epochs 300 --batch_size 32
```

### 3. Evaluate Cross-Resolution Generalization

```bash
# Evaluate on 128×128 and 256×256 without retraining
python main.py --resolution 128 --checkpoint checkpoints/best_model_64.pt --eval_only
python main.py --resolution 256 --checkpoint checkpoints/best_model_64.pt --eval_only
```

### 4. Run Multi-Seed Experiments

```bash
python run_experiment.py --seeds 42 256 137 --resolution 64
```

### 5. Visualize Results

```bash
python generate_prediction_animation.py --checkpoint checkpoints/best_model_64.pt --resolution 128
```

## Key Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `modes` | 20 | Number of Fourier modes in each direction |
| `width` | 128 | Hidden dimension width |
| `n_layers` | 4 | Number of spectral convolution layers |
| `batch_size` | 32 | Training batch size |
| `epochs` | 300 | Maximum training epochs |
| `lr` | 1e-3 | Initial learning rate |
| `weight_decay` | 1e-4 | L2 regularization |
| `spectral_dropout` | 0.1 | Dropout on Fourier coefficients |
| `scheduler` | onecycle | Learning rate scheduler type |

## Results

### Accuracy vs. Resolution (64×64 model, zero-shot evaluation)

| Training Resolution | Test Resolution | Relative L2 | MSE | MAE |
|-------------------|-----------------|-------------|-----|-----|
| 64×64 | 64×64 | ~0.025 | - | - |
| 64×64 | 128×128 | ~0.060 | - | - |
| 64×64 | 256×256 | ~0.120 | - | - |

*Note: Higher resolution increases error as the model encounters finer turbulent structures unseen during training.*

### Computational Speedup

- **FNO inference**: ~5-10ms per 64×64 sample (GPU)
- **Spectral solver**: ~100-500ms per sample (CPU)
- **Speedup**: 10-100× faster than classical methods

## Model Architecture

The FNO2d architecture consists of:

1. **Input lifting**: Linear layer mapping concatenated input and grid coordinates to hidden dimension
2. **Spectral blocks** (×4): 
   - Spectral convolution in Fourier space
   - Skip connection + 1×1 convolution
   - GELU activation
3. **Output decoder**: 2-layer MLP mapping hidden to scalar output

Key innovation: Operates directly on Fourier coefficients, enabling resolution-agnostic inference.

## Loss Functions

- **Relative L2**: $\frac{\|y - \hat{y}\|_2}{\|y\|_2}$
- **H1**: Combines L2 and gradient L2 losses
- **Combined**: Weighted sum of Relative L2 and H1

## References

- Li, Z., Kovachki, N., Azizzadenesheli, K., Liu, B., Bhattacharya, K., Stuart, A., & Anandkumar, A. (2020). "Fourier Neural Operator for Parametric Partial Differential Equations". arXiv:2010.08895
- Pathak, J., Subramanian, S., Harrington, P., Stone, S., & Zhong, M. (2022). "FourCastNet: Probabilistic Controllable Forecasting". arXiv:2202.11575

## License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Contact

For questions or collaboration opportunities, please reach out to the research team.

---

**Status**: Active Development (EELISA Programme)
