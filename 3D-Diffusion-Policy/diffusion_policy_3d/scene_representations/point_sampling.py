"""
Point sampling of the point-cloud scene representations: farthest point sampling of a cloud
(farthest_point_downsample) or of every region of a cloud on its own
(regional_farthest_point_downsample), the per-frame pools the converters store
(farthest_point_pool, farthest_point_pools), and the training-time samplers that reduce a batch
of stored pools to num_points on the GPU (PointCloudFPS, RegionalFPS; the scene representation's
train_point_sampling / val_point_sampling). The observation wrappers sample the same way at
rollout.
"""

from typing import List

import torch
from pytorch3d.ops import sample_farthest_points
from pytorch3d.ops.utils import masked_gather
from torch.nn.utils.rnn import pad_sequence

from diffusion_policy_3d.scene_representations.roi_selection import ROI_SELECTIONS
from diffusion_policy_3d.scene_representations.roi_selection.base import split_points


def farthest_point_downsample(points, num_points, lengths=None, random_start_point=True):
    """Reduce every cloud of ``points`` (B, N, C) to exactly (B, num_points, C) by
    farthest-point sampling on the first three channels, the positions; further channels
    (e.g. surface normals) come along with their points.

    Every point-based representation needs this reduction: the spatial-memory baseline
    reduces its accumulated memory, the single-step baseline the points of the current frame,
    and the PointCloudFPS point sampling a whole training batch at once.

    The signature is batched because sampling a whole batch in one call is two orders of
    magnitude cheaper than one call per cloud. ``lengths`` (B,) gives the number of real rows
    per cloud, which padded clouds need so that their padding rows never become candidates;
    a caller holding one exactly-sized cloud passes None.

    With ``random_start_point`` the greedy selection begins at a random point, so repeated
    calls on the same cloud return different subsets. Training relies on that for
    epoch-to-epoch variation, whereas validation and rollout pass False. The former to keep
    its loss comparable across epochs and the latter so that repeated evaluations of one
    checkpoint see identical observations.
    """
    smallest_cloud = points.shape[1] if lengths is None else int(lengths.min())
    assert smallest_cloud >= num_points, (
        f"cannot sample {num_points} points from a cloud of {smallest_cloud} -- pytorch3d "
        "would zero-pad silently instead of failing")
    _, indices = sample_farthest_points(points[..., :3], lengths=lengths, K=num_points,
                                        random_start_point=random_start_point)
    return masked_gather(points, indices)


def regional_farthest_point_downsample(pools, num_region_points, points_per_region, random_start_point=True):
    """farthest_point_downsample of every region of a cloud on its own, the regions concatenated.
    pools (B, R, P, C) holds per cloud the stored pool of each of R regions, padded to P rows,
    num_region_points (B, R) their real rows, points_per_region (B, R) the points each region
    contributes (0 for a region left out), summing to the same total for every cloud. A region
    with fewer points than its budget repeats them: DP3's encoder takes the max over the points,
    so a repeated point changes nothing. Returns (B, total, C)."""
    B, R, P, C = pools.shape
    totals = points_per_region.sum(dim=1)
    assert (totals == totals[0]).all(), f"the region budgets sum to different totals {totals.unique().tolist()}"
    assert ((num_region_points > 0) | (points_per_region == 0)).all(), "a region with a budget has no points"
    samples, in_budget = [], []
    for region in range(R):
        budgets = points_per_region[:, region]
        if budgets.max() == 0:
            continue
        # a region left out may be empty, where a random start point is undefined
        lengths = num_region_points[:, region].clamp(min=1)
        _, indices = sample_farthest_points(pools[:, region, :, :3], lengths=lengths, K=budgets,
                                            random_start_point=random_start_point)
        slots = torch.arange(indices.shape[1], device=indices.device).expand_as(indices)
        num_sampled = torch.minimum(budgets, lengths).clamp(min=1).unsqueeze(1)
        indices = torch.where(slots < num_sampled, indices, indices.gather(1, slots % num_sampled))
        samples.append(masked_gather(pools[:, region], indices))
        in_budget.append(slots < budgets.unsqueeze(1))
    return torch.cat(samples, dim=1)[torch.cat(in_budget, dim=1)].view(B, int(totals[0]), C)


def farthest_point_pool(points, num_pool_points):
    """The stored superset of one frame's cloud: (N, C) -> (min(N, num_pool_points), C) by
    deterministic farthest-point sampling on the positions, or the cloud itself while it is smaller.

    A frame's cloud can hold 100k points and farthest-point sampling costs time proportional
    to that count, so the converter stores this pool per frame instead of the full cloud, and
    the second stage samples num_points out of it: PointCloudFPS / RegionalFPS in training, the
    observation wrapper at rollout. Both stages start at the cloud's first point, so sampling the
    pool without a random start returns the pool's first picks, the same points as sampling the
    whole cloud: a wrapper may skip the pool."""
    if points.shape[0] <= num_pool_points:
        return points
    return farthest_point_downsample(points.unsqueeze(0), num_pool_points, random_start_point=False).squeeze(0)


def farthest_point_pools(clouds: List[torch.Tensor], num_pool_points) -> List[torch.Tensor]:
    """farthest_point_pool of many clouds in one call, for the converters: pytorch3d runs one CUDA
    block per cloud, so a batch of clouds costs little more wall time than a single one, whereas
    one call per cloud runs single blocks in sequence. Clouds larger than the pool are zero-padded
    to a common length and sampled together, with ``lengths`` keeping the padding out; smaller
    ones are returned unchanged. The result equals the per-cloud farthest_point_pool, since both
    start the greedy selection at the first point."""
    large = [index for index, cloud in enumerate(clouds) if cloud.shape[0] > num_pool_points]
    pools = list(clouds)
    if large:
        padded = pad_sequence([clouds[index] for index in large], batch_first=True)
        lengths = torch.tensor([clouds[index].shape[0] for index in large], device=padded.device)
        sampled = farthest_point_downsample(padded, num_pool_points, lengths=lengths, random_start_point=False)
        for row, index in enumerate(large):
            pools[index] = sampled[row]
    return pools


class PointCloudFPS:
    """
    Farthest Point Sampling of the stored pool of every observation step on the GPU, for the
    single-pool point-cloud representations (single_step_pcd, spatial_memory_pcd, fused_pcd_dense,
    fused_pcd_sparse). The dataset hands over each pool padded to a fixed row count, together
    with num_valid_points.

    The sampling itself is farthest_point_downsample, which the observation wrappers use as well.
    This class contributes only what is specific to training: unpacking the observation dict,
    batching the call, and the random_start_point that lets training see a different subset of
    the same pool in every epoch while validation keeps one fixed subset. Every (batch, time)
    cloud is sampled independently, which comes for free by flattening both dimensions into the
    batch dimension of a single pytorch3d call.
    """
    def __init__(self, num_points=1024, random_start_point=True):
        self.num_points = num_points
        self.random_start_point = random_start_point

    def __call__(self, batch):
        obs = batch['obs']
        point_cloud = obs['point_cloud']                                # (B, T, num_pool_points, channels)
        num_valid_points = obs.pop('num_valid_points')                  # (B, T), not needed afterwards
        B, T, num_pool_points, channels = point_cloud.shape

        sampled = farthest_point_downsample(
            point_cloud.reshape(B * T, num_pool_points, channels),
            self.num_points,
            lengths=num_valid_points.reshape(B * T),                    # excludes the padding rows
            random_start_point=self.random_start_point,
        )
        obs['point_cloud'] = sampled.view(B, T, self.num_points, channels)
        return batch


class RegionalFPS:
    """
    Farthest Point Sampling of every region's pool on its own, for fused_pcd_roi
    (scene_representations/roi_selection/): num_points split equally (split_points) over the
    active regions of the env's RoiSelection in each observation's phase, or over
    obs['active_regions'] where a training augmentation (FlippedRegions) set them; a short region
    repeats its points. Batching and random_start_point as in PointCloudFPS.
    """
    def __init__(self, env_id, roi_selection_mode, num_points=1024, random_start_point=True):
        self.active_regions_per_phase = ROI_SELECTIONS[env_id].active_regions_per_phase(roi_selection_mode)
        self.num_points = num_points
        self.random_start_point = random_start_point

    def __call__(self, batch):
        obs = batch['obs']
        pools = obs['point_cloud']                                      # (B, T, R, P, channels)
        num_region_points = obs.pop('num_region_points')                # (B, T, R)
        # the number of the episode's phase switches at or before the observation
        phase = (obs.pop('switch_offsets') <= 0).sum(-1)                # (B, T)
        active_regions = obs.pop('active_regions', None)                # (B, T, R)
        if active_regions is None:
            active_regions = self.active_regions_per_phase.to(pools.device)[phase]
        B, T, R, P, channels = pools.shape
        sampled = regional_farthest_point_downsample(
            pools.reshape(B * T, R, P, channels),
            num_region_points.reshape(B * T, R),
            split_points(active_regions.reshape(B * T, R), self.num_points),
            random_start_point=self.random_start_point,
        )
        obs['point_cloud'] = sampled.view(B, T, -1, channels)
        return batch
