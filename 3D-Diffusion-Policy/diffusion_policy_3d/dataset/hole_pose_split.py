"""Training and validation episodes of the FMB insertion by the hole pose they start with
(InsertHeldFixedStartFmbObjectFr3Env-v1: only the hole's yaw and x and the piece's shift along the
pads vary). Two training bands per axis divide its range into five parts:

    outside | training | gap | training | outside

The category of a hole pose says what it asks of a policy trained inside the training bands only.
"""
from collections import defaultdict

import numpy as np
import sapien

from gsplat_envs.mani_skill.tasks.spatial_resolution.insert_fmb_object import InsertFmbObjectFr3Env
from gsplat_envs.mani_skill.utils.building.actors.fmb_object import FmbBoard, FmbObject

PARTS = ("outside", "training", "gap", "training", "outside")
# (part of the yaw range, part of the x range) -> category; the other combinations have none
CATEGORIES = {
    ("training", "training"): "in_distribution",
    ("gap", "training"): "yaw_interpolation",
    ("outside", "training"): "yaw_extrapolation",
    ("training", "gap"): "x_interpolation",
    ("training", "outside"): "x_extrapolation",
    ("gap", "gap"): "both_gaps",
}


def hole_yaw_and_x(hole_pose, piece_shape):
    """Yaw [deg], modulo the piece's symmetry period, and world x [m] of a (4, 4) hole pose."""
    yaw = np.degrees(np.arctan2(hole_pose[1, 0], hole_pose[0, 0]))
    return yaw % InsertFmbObjectFr3Env.SYMMETRY_PERIOD_DEG[piece_shape], hole_pose[0, 3]


def hole_pose_region(hole_yaw_deg, hole_x, yaw_bands_deg, x_bands):
    """(index of the yaw part, index of the x part), both into PARTS."""
    return int(np.searchsorted(np.ravel(yaw_bands_deg), hole_yaw_deg)), int(np.searchsorted(np.ravel(x_bands), hole_x))


def region_category(region):
    yaw_part, x_part = region
    return CATEGORIES.get((PARTS[yaw_part], PARTS[x_part]))


def split_by_hole_pose(board_poses, piece_name, seed, yaw_bands_deg, x_bands, validation_per_category, train_inside_bands):
    """Training and validation mask over the episodes with these board poses (episodes, 7) at their
    start. Every region of a category gives equally many validation episodes, drawn at random with the
    seed; train_inside_bands does not change them. All other episodes are training episodes or, with
    train_inside_bands, those of them inside both axes' training bands."""
    piece = FmbObject.from_name(piece_name)
    hole_in_board = FmbBoard(piece.size).hole_pose(piece)
    episodes_of_region = defaultdict(list)
    for episode, board in enumerate(board_poses):
        hole_pose = (sapien.Pose(p=board[:3], q=board[3:]) * hole_in_board).to_transformation_matrix()
        region = hole_pose_region(*hole_yaw_and_x(hole_pose, piece.shape), yaw_bands_deg, x_bands)
        episodes_of_region[region].append(episode)

    rng = np.random.default_rng(seed)
    validation_mask = np.zeros(len(board_poses), dtype=bool)
    inside_bands = np.zeros(len(board_poses), dtype=bool)
    for category in CATEGORIES.values():
        regions = [region for region in sorted(episodes_of_region) if region_category(region) == category]
        for region in regions:
            validation_mask[rng.choice(episodes_of_region[region], validation_per_category // len(regions), replace=False)] = True
            inside_bands[episodes_of_region[region]] = category == "in_distribution"
    assert validation_mask.sum() == validation_per_category * len(CATEGORIES), \
        f"{validation_mask.sum()} validation episodes, not {validation_per_category} in each of {list(CATEGORIES.values())}"
    training_mask = ~validation_mask & inside_bands if train_inside_bands else ~validation_mask
    return training_mask, validation_mask
