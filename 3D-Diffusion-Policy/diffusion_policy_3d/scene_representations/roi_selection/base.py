"""
Region-of-interest (ROI) selection: which points of the fused cameras the policy sees

A task's subclass names its regions and its phases:

    SEGMENTED_REGIONS         region name -> the segmented bodies whose pixels belong to it. The
                              active regions share num_points equally, so the bodies of one
                              region (the two fingers) share one region's points.
    ACTIVE_REGIONS_PER_PHASE  phase name -> the regions that get points in that phase.
    FIXED_POINTS              region name -> its number of points, for a region that does not share
                              num_points equally.

Two modes: phased_roi_selection gives points to the active regions of the current phase,
static_roi_selection to every region in every phase. The phase follows the gripper command
(next_phase).

Conversion, training and evaluation use this one class. The converter
(convert_to_fused_pcd_memmap.py --variant roi) stores a farthest-point pool per region and the
phase of every observation; the RegionalFPS point sampling (point_sampling.py) samples the
pools with points_per_region; the evaluation wrapper (ROIManiSkillDP3Wrapper) builds the region clouds
from the rendered cameras and advances the phase with every executed action.

The regions come from the ground-truth segmentation (and a crop from ground-truth actor poses),
so the selection is privileged.
"""
import json

import numpy as np
import torch

from diffusion_policy_3d.scene_representations.perception_utils import fuse_cameras, voxel_downsample_nearest_to_center

ROI_SELECTION_MODES = ("static_roi_selection", "phased_roi_selection")


def flip_regions(active_regions, flips, available_regions):
    """active_regions (..., R) with the regions of flips switched in or out: an ROI selection that
    misjudges regions. Only available regions (with stored points) can be switched in; a
    selection left empty keeps the original."""
    flipped = (active_regions ^ flips) & available_regions
    return torch.where(flipped.any(-1, keepdim=True), flipped, active_regions)


class RoiSelection:
    SEGMENTED_REGIONS: dict
    ACTIVE_REGIONS_PER_PHASE: dict
    FIXED_POINTS: dict = {}

    def __init__(self, env_kwargs: dict, segmentation_id_to_name: dict, device):
        """env_kwargs: the env's gymnasium.make arguments, for a task whose regions depend on them
        (the insertion's piece). segmentation_id_to_name: the scene's segmentation id -> body name."""
        region_of_body = {body: region for region, bodies in enumerate(self.SEGMENTED_REGIONS.values()) for body in bodies}
        missing = set(region_of_body) - set(segmentation_id_to_name.values())
        assert not missing, f"the scene has no segmented bodies {missing}"
        # segmentation id -> index into SEGMENTED_REGIONS, -1 for a body of no region
        self.region_of_segmentation_id = torch.full((max(segmentation_id_to_name) + 1,), -1, dtype=torch.long, device=device)
        for segmentation_id, name in segmentation_id_to_name.items():
            self.region_of_segmentation_id[segmentation_id] = region_of_body.get(name, -1)

    @classmethod
    def next_phase(cls, phase: int, gripper_command: float) -> int:
        """Phase after one executed action. Every task starts with the gripper open, so phases
        alternate between gripper open (0, 2, 4) and gripper closed (1, 3): an open phase ends at
        the first closing command (< 0), a closed phase at the first opening command (> 0). The
        last phase never ends."""
        if phase == len(cls.ACTIVE_REGIONS_PER_PHASE) - 1:
            return phase
        gripper_open = phase % 2 == 0
        if (gripper_open and gripper_command < 0) or (not gripper_open and gripper_command > 0):
            return phase + 1
        return phase

    @classmethod
    def episode_phases(cls, gripper_commands) -> np.ndarray:
        """Phase of every observation of a recorded episode: observation t follows the commands 0..t-1."""
        phase, phases = 0, []
        for gripper_command in gripper_commands:
            phases.append(phase)
            phase = cls.next_phase(phase, gripper_command)
        return np.array(phases)

    @classmethod
    def split_points(cls, active_regions: torch.Tensor, num_points: int) -> torch.Tensor:
        """(..., R) points per region of each selection active_regions (..., R): the active regions
        of FIXED_POINTS get theirs, the other active ones share the rest of num_points equally,
        the remainder to the first ones, 0 for the others."""
        fixed_points = torch.tensor([cls.FIXED_POINTS.get(region, 0) for region in cls.SEGMENTED_REGIONS], device=active_regions.device)
        fixed = active_regions * fixed_points
        sharing = active_regions & (fixed_points == 0)
        num_shared = num_points - fixed.sum(-1, keepdim=True)
        num_sharing = sharing.sum(-1, keepdim=True)
        rank = sharing.cumsum(-1) - 1
        return fixed + sharing * (num_shared // num_sharing + (rank < num_shared % num_sharing))

    @classmethod
    def points_per_region(cls, roi_selection_mode: str, num_points: int) -> torch.Tensor:
        """(phases, regions): num_points split (split_points) over the regions active in
        each phase (phased_roi_selection) or over all regions in every phase
        (static_roi_selection)."""
        return cls.split_points(cls.active_regions_per_phase(roi_selection_mode), num_points)

    @classmethod
    def active_regions_per_phase(cls, roi_selection_mode: str) -> torch.Tensor:
        """(phases, regions) bool: the regions active in each phase (phased_roi_selection) or all
        regions in every phase (static_roi_selection)."""
        assert roi_selection_mode in ROI_SELECTION_MODES, roi_selection_mode
        active_regions = torch.tensor([[region in active for region in cls.SEGMENTED_REGIONS]
                                       for active in cls.ACTIVE_REGIONS_PER_PHASE.values()])
        if roi_selection_mode == "static_roi_selection":
            active_regions = torch.ones_like(active_regions)
        return active_regions

    def region_point_clouds(self, depths_m, segmentations, intrinsics, cam2worlds_cv, actor_poses, voxel_size,
                            normals_gl=None, rgbs=None):
        """The clouds of one observation, one per region in SEGMENTED_REGIONS order, each
        (N, 3 + channels): the position in the robot base frame, followed by the unit surface
        normal (with normals_gl) and the color (with rgbs). Per camera: depth (H, W) in meters, 0
        invalid; segmentation (H, W); intrinsic (3, 3); cam2world_cv (4, 4); normal (H, W, 3) in
        the OpenGL camera frame; rgb (H, W, 3) in [0, 1]. actor_poses: actor name -> [x, y, z, qw,
        qx, qy, qz], for assign_regions. Only the pixels of the regions' bodies are backprojected,
        assign_regions drops or moves points, and one point is kept per voxel and segmented body."""
        pixel_masks = [self.region_of_segmentation_id[segmentation] >= 0 for segmentation in segmentations]
        cloud, segmentation_ids = fuse_cameras(depths_m, segmentations, intrinsics, cam2worlds_cv, pixel_masks, normals_gl, rgbs)
        regions = self.assign_regions(cloud[:, :3], self.region_of_segmentation_id[segmentation_ids], actor_poses)
        kept = regions >= 0
        cloud, segmentation_ids, regions = cloud[kept], segmentation_ids[kept], regions[kept]
        kept = voxel_downsample_nearest_to_center(cloud[:, :3], voxel_size, segmentation_ids)
        cloud, regions = cloud[kept], regions[kept]
        return [cloud[regions == region] for region in range(len(self.SEGMENTED_REGIONS))]

    def assign_regions(self, points, regions, actor_poses) -> torch.Tensor:
        """The region (P,) of each point, -1 to drop it, given the region (P,) of its body: the same,
        unless a task crops a region or splits a body over two."""
        return regions

    @classmethod
    def dataset_stamp(cls) -> dict:
        """What the stored pools and phases depend on: the converter stamps it into the dataset and
        evaluation asserts it unchanged. JSON-normalized (tuples as lists), as the dataset stores it."""
        return json.loads(json.dumps(dict(segmented_regions=cls.SEGMENTED_REGIONS, phases=list(cls.ACTIVE_REGIONS_PER_PHASE))))
