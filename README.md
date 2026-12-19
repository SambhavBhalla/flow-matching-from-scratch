# Flow Matching from Scratch

A small, CPU-friendly PyTorch project for studying how generative models represent
multiple plausible outcomes. The implementation is being built in stages; this
first milestone contains the synthetic dataset and its tests.

## Project layout

```text
flow_matching/
  datasets.py       # Implemented: samples from a 2D Gaussian mixture
  models.py         # Next: regression and velocity-field networks
  training.py       # Next: regression and flow-matching objectives
  sampling.py       # Next: numerical integration of the learned ODE
  evaluation.py     # Next: mode coverage and nearest-mode metrics
tests/
  test_datasets.py
```

## Current dataset

`RingGaussianDataset` samples a mode uniformly from a ring of `K` equally spaced
centres, then adds isotropic Gaussian noise:

```text
theta_k = 2 pi k / K
mu_k    = radius * (cos(theta_k), sin(theta_k))
x       = mu_k + std * epsilon,   epsilon ~ Normal(0, I)
```

Each item is `(point, mode_index)`. The label is useful for evaluation; a
generative model should train on the points, not use the labels as input.

## Planned experiment and mathematics

The experiment will compare an unconditional MSE regression baseline with a
flow-matching model on the same multimodal target distribution. For regression,
independent noise inputs are paired with data targets. Since the input contains
no information about which mode was selected, MSE encourages the predictor to
output the conditional mean, which lies near the centre of the ring and is not
a representative sample from any mode.

For flow matching, draw noise `x_0 ~ Normal(0, I)`, data `x_1` from the dataset,
and `t ~ Uniform(0, 1)`. Use the straight noise-to-data path and its known
velocity:

```text
x_t       = (1 - t) x_0 + t x_1
u_t       = d x_t / d t = x_1 - x_0
L(theta)  = E[ || v_theta(x_t, t) - u_t ||^2 ]
```

The network learns a time-dependent vector field `v_theta(x, t)`. At generation
time, start from Gaussian noise and numerically solve `dx/dt = v_theta(x, t)`
from `t=0` to `t=1`. This project will implement that objective and sampler
directly, without pretrained models.

The planned comparison will report training loss, mode coverage (the fraction
of target modes represented among generated samples), and mean nearest-mode
distance. Plots will show the target data, generated samples, and learned vector
field. The dataset implementation in this first milestone makes no model
quality claims.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
```

The eventual experiments are designed for small fully connected networks and
small 2D datasets, so they can be run on CPU. Training and visualization entry
points will be added in later milestones.
