from __future__ import annotations

import numpy as np
import torch


class Codec:
    def __init__(self, processor, gripper: bool = True):
        self.action_norm = processor.normalizer.normalizers["action"]["default"]
        self.state_norm = processor.normalizer.normalizers["state"]["default"]
        self.gripper = gripper

    def normalize_proprio(self, proprio: np.ndarray) -> np.ndarray:
        return self.state_norm.forward(torch.as_tensor(proprio, dtype=torch.float32)).numpy()

    def model_to_env(self, action: np.ndarray) -> np.ndarray:

        env = self.action_norm.backward(torch.as_tensor(action, dtype=torch.float32)).numpy().copy()
        if self.gripper:
            env[:, -1] = np.sign(1.0 - 2.0 * env[:, -1])
        return env

    def env_to_model(self, env_action: np.ndarray) -> np.ndarray:

        action = np.asarray(env_action, dtype=np.float32).copy()
        if self.gripper:
            action[:, -1] = (1.0 - action[:, -1]) / 2.0
        return self.action_norm.forward(torch.as_tensor(action)).numpy()
