"""Tests for bounding-volume checks in object placement samplers."""

import numpy as np
import pytest

from robosuite.models.objects import BoxObject
from robosuite.utils import RandomizationError
from robosuite.utils.placement_samplers import UniformRandomSampler


@pytest.mark.parametrize(
    ("position", "valid"),
    [
        ((0, 0, -0.75), True),  # separated below
        ((0, 0, -0.5), False),  # touching below
        ((0, 0, -0.25), False),  # overlapping below
        ((0, 0, 0.25), False),  # overlapping above
        ((0, 0, 0.5), False),  # touching above
        ((0, 0, 0.75), True),  # separated above
        ((1, 0, 0), True),  # horizontally separated
    ],
)
def test_uniform_sampler_rejects_only_overlapping_bounds(position, valid):
    existing = BoxObject(name="fixture", size=(0.25, 0.25, 0.25))
    candidate = BoxObject(name="candidate", size=(0.25, 0.25, 0.25))
    fixtures = {existing.name: ((0, 0, 0), np.array([1, 0, 0, 0]), existing)}
    sampler = UniformRandomSampler(
        name="fixed_placement",
        mujoco_objects=candidate,
        rotation=0,
        ensure_object_boundary_in_range=False,
        reference_pos=position,
        rng=np.random.default_rng(0),
    )

    if valid:
        placements = sampler.sample(fixtures=fixtures, on_top=False)
        assert placements[candidate.name][0] == position
    else:
        with pytest.raises(RandomizationError):
            sampler.sample(fixtures=fixtures, on_top=False)
