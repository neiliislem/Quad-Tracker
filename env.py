import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces


class QuadEnv(gym.Env):

    def __init__(
        self,
        xml_path: str,
        motor_max: float = 13.0,
        sim_dt: float = 0.01,          # control timestep (physics may substep faster)
        max_episode_steps: int = 1000,
        target_sampling_range: float = 3.0,   # meters, cube half-extent for random targets
        pos_error_termination: float = 9.0,   # meters, episode ends if error exceeds this
        tilt_termination_deg: float = 75.0,   # episode ends if drone tips past this
        render_mode: str | None = None,
    ):
        super().__init__()
 
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
 
        self.motor_max = motor_max
        self.sim_dt = sim_dt
        self.max_episode_steps = max_episode_steps
        self.target_sampling_range = target_sampling_range
        self.pos_error_termination = pos_error_termination
        self.tilt_termination_rad = np.deg2rad(tilt_termination_deg)
        self.render_mode = render_mode
 
        # number of physics substeps per control step
        self.n_substeps = max(1, int(round(self.sim_dt / self.model.opt.timestep)))
 
        self.n_motors = self.model.nu  # assumes all actuators are motors
        assert self.n_motors == 4, f"Expected 4 motor actuators, found {self.n_motors}"
 
        obs_dim = 3 + 9 + 3 + 3 + 4 # +3 for target_vel if tracking target not static
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.n_motors,), dtype=np.float32
        )
 
        self.target_pos = np.zeros(3, dtype=np.float64)
        self.target_vel = np.zeros(3, dtype=np.float64)  # static targets by default
        self.prev_action = np.zeros(self.n_motors, dtype=np.float32)
        self._step_count = 0
 
        self._viewer = None

    def reset(self,seed=None,options =None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model,self.data)
        start_pos = self.np_random.uniform(-0.2,0.2,size = 3)
        start_pos[2]= abs(start_pos[2])+0.5

        self.data.qpos[:3]= start_pos   # start x,y,z
        self.data.qpos[3:7] = [1,0,0,0] #quat identitiy 
        self.data.qvel[:] = 0.0   # initial linear and angular velocity

        mujoco.mj_forward(self.model,self.data)

        # sample a new target position
        self.target_pos = self.np_random.uniform(
            -self.target_sampling_range, self.target_sampling_range, size=3
        )
        self.target_pos[2] = abs(self.target_pos[2]) + 0.5  # keep target above ground
        self.target_vel[:] = 0.0 
 
        self.prev_action[:] = 0.0
        self._step_count= 0
        obs = self._get_obs()
        info = {"target_pos":self.target_pos.copy()}
        return obs,info

    def step(self, action):
        action = np.clip(action, -1.0, 1.0).astype(np.float32)
 
        ctrl = self._scale_action(action)
        self.data.ctrl[:] = ctrl
 
        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)
 
        obs = self._get_obs()
        reward, reward_info = self._compute_reward(action)
 
        terminated = self._check_termination()
        truncated = self._step_count >= self.max_episode_steps
 
        self.prev_action = action.copy()
        self._step_count += 1
 
        info = {
            "target_pos": self.target_pos.copy(),
            "pos_error_norm": float(np.linalg.norm(self.target_pos - self.data.qpos[0:3])),
            **reward_info,
        }
        return obs, reward, terminated, truncated, info
   
    def _scale_action(self, action_normalized: np.ndarray) -> np.ndarray:
        """[-1, 1] -> [0, motor_max]"""
        return (action_normalized + 1.0) * 0.5 * self.motor_max
    
    def _get_rotation_matrix(self) -> np.ndarray:
        quat = self.data.qpos[3:7]
        R = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(R, quat)
        return R.reshape(3, 3)
    
    def _get_obs(self) -> np.ndarray:
        pos = self.data.qpos[0:3]
        lin_vel_world = self.data.qvel[0:3]
        ang_vel_body = self.data.qvel[3:6]  # already body-frame for a free joint
 
        R = self._get_rotation_matrix()  # body -> world
 
        pos_error_body = R.T @ (self.target_pos - pos)
        lin_vel_body = R.T @ lin_vel_world
        target_vel_body = R.T @ self.target_vel
 
        obs = np.concatenate([
            pos_error_body,
            R.flatten(),
            lin_vel_body,
            ang_vel_body,
            self.prev_action,
            #target_vel_body,
        ]).astype(np.float32)
        return obs
    
    def _compute_reward(self, action: np.ndarray):
        pos = self.data.qpos[0:3]
        ang_vel = self.data.qvel[3:6]
        R = self._get_rotation_matrix()
        up_z = R[2, 2]  # z-component of body's up vector in world frame; 1.0 = level
 
        pos_error_norm = np.linalg.norm(self.target_pos - pos)
 
        # --- reward terms ---
        pos_reward = -pos_error_norm
        upright_reward = up_z  # in [-1, 1], 1 = perfectly level
        ang_vel_penalty = -0.1 * np.dot(ang_vel, ang_vel)
        action_penalty = -0.01 * np.dot(action, action)
        action_rate_penalty = -0.05 * np.sum((action - self.prev_action) ** 2)
 
        # small bonus for being very close to target, encourages fine convergence
        close_bonus = 1.0 if pos_error_norm < 0.15 else 0.0
 
        # survival bonus keeps the policy from ending episodes early to avoid penalties
        alive_bonus = 0.5
 
        reward = (
            pos_reward
            + upright_reward
            + ang_vel_penalty
            + action_penalty
            + action_rate_penalty
            + close_bonus
            + alive_bonus
        )
 
        info = {
            "pos_reward": pos_reward,
            "upright_reward": upright_reward,
            "ang_vel_penalty": ang_vel_penalty,
            "action_penalty": action_penalty,
            "action_rate_penalty": action_rate_penalty,
            "close_bonus": close_bonus,
        }
        return reward, info   
    
    def _check_termination(self) -> bool:
        pos = self.data.qpos[0:3]
        R = self._get_rotation_matrix()
        up_z = np.clip(R[2, 2], -1.0, 1.0)
        tilt_angle = np.arccos(up_z)
 
        pos_error_norm = np.linalg.norm(self.target_pos - pos)
 
        crashed = pos[2] < 0.05  # hit the ground
        flew_away = pos_error_norm > self.pos_error_termination
        flipped = tilt_angle > self.tilt_termination_rad
 
        return bool(crashed or flew_away or flipped)
    
    def render(self):
        if self.render_mode == "human":
            if self._viewer is None:
                import mujoco.viewer
                self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self._viewer.sync()
 
    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
 

if __name__ == "__main__":
    # quick smoke test with random actions
    env = QuadEnv(xml_path="skydio_x2/scene.xml", render_mode=None)
    obs, info = env.reset(seed=0)
    print("obs shape:", obs.shape, "target:", info["target_pos"])
 
    total_reward = 0.0
    for i in range(200):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if terminated or truncated:
            print(f"episode ended at step {i}, reason: term={terminated} trunc={truncated}")
            obs, info = env.reset()
    print("total reward over random rollout:", total_reward)