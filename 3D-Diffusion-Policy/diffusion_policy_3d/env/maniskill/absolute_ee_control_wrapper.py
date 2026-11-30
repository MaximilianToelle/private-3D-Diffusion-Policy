import copy

import gym
import torch

from diffusion_policy_3d.common.transform_utils import (mat_to_pose7d_quaternion_torch, mat_to_pose9d_torch,
                                                        pose7_to_mat_torch, pose9d_to_mat_torch)


class AbsoluteEEControlWrapper(gym.Wrapper):
    """abs_ee_pose: the policy's proprio and actions are absolute tcp poses in the robot base frame
    with the rotation as rot6d (the first two columns of the rotation matrix, Zhou et al. 2019).
    Turns the proprio's quaternion into rot6d and the action's rot6d into the quaternion that
    pd_ee_pos_quat takes. Sits on MultiStepWrapper, which records the proprio before the turn.
    """

    def __init__(self, env):
        super().__init__(env)
        self.last_env_actions = None    # [x, y, z, qw, qx, qy, qz, gripper] per step, for the plots

    def step(self, action):
        env_action = self.to_env_action(action)
        self.last_env_actions = env_action.detach().clone()
        obs, reward, done, info = self.env.step(env_action)
        return self._transform_obs(obs), reward, done, info

    def reset(self, **kwargs):
        return self._transform_obs(self.env.reset(**kwargs))

    @staticmethod
    def to_env_action(action):
        """(..., 10) [x, y, z, rot6d, gripper] -> (..., 8) [x, y, z, qw, qx, qy, qz, gripper]"""
        return torch.cat([mat_to_pose7d_quaternion_torch(pose9d_to_mat_torch(action[..., :9])), action[..., 9:]], dim=-1)

    @staticmethod
    def _transform_obs(obs):
        """agent_proprio (n_obs_steps, 9) [x, y, z, qw, qx, qy, qz, finger 1, finger 2] -> (n_obs_steps, 11)"""
        obs = copy.copy(obs)
        tcp_pose = mat_to_pose9d_torch(pose7_to_mat_torch(obs['agent_proprio'][..., :7]))
        obs['agent_proprio'] = torch.cat([tcp_pose, obs['agent_proprio'][..., 7:]], dim=-1)
        return obs
