import pytest
import torch

from flow_matching.datasets import RingGaussianDataset


def test_dataset_has_expected_shapes_and_mode_labels() -> None:
    dataset = RingGaussianDataset(num_samples=32, num_modes=4, seed=7)

    assert len(dataset) == 32
    point, mode = dataset[0]
    assert point.shape == (2,)
    assert mode.ndim == 0
    assert dataset.mode_indices.min() >= 0
    assert dataset.mode_indices.max() < 4


def test_seed_reproduces_samples_and_labels() -> None:
    first = RingGaussianDataset(num_samples=32, seed=11)
    second = RingGaussianDataset(num_samples=32, seed=11)

    assert torch.equal(first.points, second.points)
    assert torch.equal(first.mode_indices, second.mode_indices)


def test_zero_noise_places_points_at_their_mode_centres() -> None:
    dataset = RingGaussianDataset(
        num_samples=32, num_modes=4, radius=2.0, std=0.0, seed=3
    )
    expected_centres = torch.tensor(
        [[2.0, 0.0], [0.0, 2.0], [-2.0, 0.0], [0.0, -2.0]]
    )

    assert torch.allclose(
        dataset.points, expected_centres[dataset.mode_indices], atol=1e-6
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_samples": 0},
        {"num_samples": 1, "num_modes": 0},
        {"num_samples": 1, "radius": 0.0},
        {"num_samples": 1, "std": -0.1},
    ],
)
def test_invalid_dataset_parameters_raise(kwargs: dict[str, int | float]) -> None:
    with pytest.raises(ValueError):
        RingGaussianDataset(**kwargs)
