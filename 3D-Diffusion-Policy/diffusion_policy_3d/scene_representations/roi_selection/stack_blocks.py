"""ROI selection of the block stacking (StackBlocksFr3Env-v1)."""
from diffusion_policy_3d.scene_representations.roi_selection.base import RoiSelection


class StackBlocksRoiSelection(RoiSelection):
    """While a cube is carried, the cube it is placed on is active too. After the last release all
    cubes are, as the height reference of the return."""
    SEGMENTED_REGIONS = {
        "fingers": ("fr3_leftfinger", "fr3_rightfinger"),
        "base_block": ("base_block",),
        "middle_block": ("middle_block",),
        "top_block": ("top_block",),
    }
    ACTIVE_REGIONS_PER_PHASE = {
        "grasp_middle": ("fingers", "middle_block"),
        "place_middle": ("fingers", "middle_block", "base_block"),
        "grasp_top": ("fingers", "top_block"),
        "place_top": ("fingers", "top_block", "middle_block"),
        "return_home": ("fingers", "base_block", "middle_block", "top_block"),
    }
