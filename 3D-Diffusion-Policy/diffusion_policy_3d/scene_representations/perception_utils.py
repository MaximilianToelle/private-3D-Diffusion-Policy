"""
Perception utils shared by every baseline

Every stage of every baseline reaches for these: the offline dataset converters, the online
observation wrappers, the concrete scene mappers, and the GPU data augmentations.
"""

from typing import List, Tuple

import torch
from pytorch3d.ops import sample_farthest_points
from pytorch3d.ops.utils import masked_gather
from torch.nn.utils.rnn import pad_sequence


MAX_VALID_DEPTH_METERS = 5.0   # farther pixels are invalid, like the FFS backend's beyond its 1.2 m


def depth_to_meters(depth: torch.Tensor) -> torch.Tensor:
    """int16 millimeters, as ManiSkill, the FFS backend and the recordings all deliver, -> float32
    meters. 0 marks an invalid pixel; negative depth and anything beyond MAX_VALID_DEPTH_METERS
    (ManiSkill saturates int16 at 32767 for pixels without geometry) become invalid too."""
    depth_m = depth.to(torch.float32) / 1000.0
    depth_m[(depth_m < 0) | (depth_m > MAX_VALID_DEPTH_METERS)] = 0.0
    return depth_m


def cam2world_cv_from_extrinsic_cv(extrinsic_cv: torch.Tensor) -> torch.Tensor:
    """SE3-invert a world->cam [3,4] OpenCV extrinsic into a [4,4]
    CV-convention cam2world (what depth-camera mappers expect)."""
    R = extrinsic_cv[:3, :3]
    t = extrinsic_cv[:3, 3]
    T = torch.eye(4, dtype=extrinsic_cv.dtype, device=extrinsic_cv.device)
    T[:3, :3] = R.T
    T[:3, 3] = -R.T @ t
    return T


def center_crop_square(
    images: List[torch.Tensor], intrinsics: torch.Tensor
) -> Tuple[List[torch.Tensor], torch.Tensor]:
    """Center-crop HxW images (H<W) to HxH along width, shifting the principal
    point cx by the crop offset so backprojection stays correct."""
    h, w = images[0].shape[0], images[0].shape[1]
    if h == w:
        return images, intrinsics
    assert w > h, f"expected landscape images, got {h}x{w}"
    x0 = (w - h) // 2
    cropped = [img[:, x0 : x0 + h] for img in images]
    intr = intrinsics.clone()
    intr[0, 2] -= x0
    return cropped, intr


def backproject_to_world(
    depth_m: torch.Tensor,
    intrinsics: torch.Tensor,
    cam2world_cv: torch.Tensor,
    per_pixel_labels: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Backproject a depth image to a world-frame point cloud (CV pinhole),
    dropping invalid depth==0 pixels. per_pixel_labels [H,W] (e.g. segmentation
    ids) rides along, so the caller can tell which object each surviving point
    came from. Returns (points [P,3], labels [P]).

    Intrinsics are OpenCV, where an integer pixel index already IS the sample position, so
    the grid below uses it directly. A rendered image agrees: a rasterizer samples fragment i
    at window coordinate i+0.5, and a symmetric frustum absorbs that half pixel into a
    principal point of (W-1)/2. Adding a further 0.5 would count it twice and bias every
    point by half a pixel, which is 0.4 mm at 0.5 m for this wrist camera.
    """
    h, w = depth_m.shape
    vs, us = torch.meshgrid(
        torch.arange(h, dtype=torch.float32, device=depth_m.device),
        torch.arange(w, dtype=torch.float32, device=depth_m.device),
        indexing="ij",
    )
    valid = depth_m > 0
    us, vs, z = us[valid], vs[valid], depth_m[valid]
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    pts_cam = torch.stack([(us - cx) * z / fx, (vs - cy) * z / fy, z], dim=-1)
    pts_h = torch.cat([pts_cam, torch.ones_like(z).unsqueeze(-1)], dim=-1)
    pts_world = (cam2world_cv.to(pts_h.dtype) @ pts_h.T).T[:, :3]
    return pts_world, per_pixel_labels[valid]


GL_TO_CV_AXES = (1.0, -1.0, -1.0)  # OpenGL camera axes (x right, y up, z back) -> OpenCV (x right, y down, z forward)


def fuse_cameras(depths_m, segmentations, intrinsics, cam2worlds_cv, pixel_masks=None, normals_gl=None, rgbs=None):
    """Backproject several cameras into one world-frame cloud. Per camera: depth (H, W) in meters,
    0 invalid; segmentation (H, W); intrinsic (3, 3); cam2world_cv (4, 4); optionally pixel_mask
    (H, W), the pixels to backproject, the renderer's unit surface normal (H, W, 3) in the OpenGL
    camera frame, as ManiSkill's normal texture delivers it, and rgb (H, W, 3) in [0, 1]. Returns
    the cloud (P, 3 + channels) of all valid (and masked) pixels, the position followed by the
    unit normal in the world frame (with normals_gl) and the color (with rgbs), and labels (P,)."""
    if pixel_masks is not None:
        depths_m = [torch.where(pixel_mask, depth_m, 0.0) for depth_m, pixel_mask in zip(depths_m, pixel_masks)]
    clouds, labels = [], []
    for camera, (depth_m, segmentation, intrinsic, cam2world_cv) in enumerate(zip(depths_m, segmentations, intrinsics, cam2worlds_cv)):
        camera_points, camera_labels = backproject_to_world(depth_m, intrinsic, cam2world_cv, segmentation)
        channels = [camera_points]
        if normals_gl is not None:
            normal_cv = normals_gl[camera][depth_m > 0] * normals_gl[camera].new_tensor(GL_TO_CV_AXES)
            channels.append(torch.nn.functional.normalize(normal_cv @ cam2world_cv[:3, :3].T.to(normal_cv.dtype), dim=-1))
        if rgbs is not None:
            channels.append(rgbs[camera][depth_m > 0])
        clouds.append(torch.cat(channels, dim=-1))
        labels.append(camera_labels)
    return torch.cat(clouds), torch.cat(labels)


def voxel_downsample_nearest_to_center(points, voxel_size, labels=None):
    """Indices of one point per occupied voxel: the one nearest to the voxel center. The kept
    points are measured ones, not averages, so whatever is indexed with them (normals, labels)
    stays exact. With labels (P,), the segmentation ids, one point per voxel and segmented body:
    two bodies whose surfaces share a voxel (a piece in its hole, a finger pad on the piece) keep
    a point each."""
    voxel_coordinates = points / voxel_size
    voxel_corners = torch.floor(voxel_coordinates)
    distance_to_center = ((voxel_coordinates - voxel_corners - 0.5) ** 2).sum(dim=-1)
    voxel_keys = voxel_corners.long()
    if labels is not None:
        voxel_keys = torch.cat([voxel_keys, labels.long().unsqueeze(-1)], dim=-1)
    _, voxel_index = torch.unique(voxel_keys, dim=0, return_inverse=True)
    nearest_first = torch.argsort(distance_to_center)
    grouped = nearest_first[torch.argsort(voxel_index[nearest_first], stable=True)]
    first_of_voxel = torch.ones_like(grouped, dtype=torch.bool)
    first_of_voxel[1:] = voxel_index[grouped[1:]] != voxel_index[grouped[:-1]]
    return grouped[first_of_voxel]


def fused_pcd(depths_m, normals_gl, segmentations, intrinsics, cam2worlds_cv, is_body, scene_representation):
    """One frame of the fused_pcd_dense / fused_pcd_sparse representation
    (config/scene_representation/fused_pcd.yaml), for the converter and the observation wrapper:
    the cameras fused (fuse_cameras), the points selected and one point kept per voxel. Without a
    crop_box the selected points are those whose segmentation label is_body (bool lookup by
    label) marks, one per voxel and segmented body. The converter stores a farthest_point_pool of
    the result, the wrapper samples it directly. Returns points (N, 3) and unit normals (N, 3)."""
    cloud, labels = fuse_cameras(depths_m, segmentations, intrinsics, cam2worlds_cv, normals_gl=normals_gl)
    points, normals = cloud[:, :3], cloud[:, 3:]
    crop_box = scene_representation["crop_box"]
    if crop_box is None:
        selected = is_body[labels]
        voxel_labels = labels[selected]
    else:
        box = points.new_tensor(crop_box)
        selected = ((points >= box[0]) & (points <= box[1])).all(dim=-1)
        voxel_labels = None  # no segmentation in the crop-box variant
    points, normals = points[selected], normals[selected]
    kept = voxel_downsample_nearest_to_center(points, scene_representation["voxel_size"], voxel_labels)
    return points[kept], normals[kept]


def farthest_point_downsample(points, num_points, lengths=None, random_start_point=True):
    """Reduce every cloud of ``points`` (B, N, C) to exactly (B, num_points, C) by
    farthest-point sampling on the first three channels, the positions; further channels
    (e.g. surface normals) come along with their points.

    Every point-based representation needs this reduction: the spatial-memory baseline
    reduces its accumulated memory, the single-step baseline the points of the current frame,
    and the PointCloudFPS augmentation a whole training batch at once.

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
