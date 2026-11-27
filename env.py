import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces


class QuadEnv(gym.Env):

    def __init__(
        self,
        xml_path: str,
        motor_max: float = 13.0,
        sim_dt: float = 0.02,          # 50 Hz control timestep (20 physics substeps)
        max_episode_steps: int = 500,  # 10 seconds at 50 Hz
        target_sampling_range: float = 3.0,   # meters, cube half-extent for random targets
        pos_error_termination: float = 9.0,   # meters, episode ends if error exceeds this
        tilt_termination_deg: float = 75.0,   # episode ends if drone tips past this
        motor_tau: float = 0.02,              # first-order motor lag time constant (s)
        init_perturb: bool = False,           # randomize initial altitude, attitude & velocity
        target_velocity: tuple[float, float, float] | None = None,  # m/s constant target velocity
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
        self.motor_tau = motor_tau
        self.init_perturb = init_perturb
        self._default_target_vel = (
            np.zeros(3, dtype=np.float64)
            if target_velocity is None
            else np.asarray(target_velocity, dtype=np.float64)
        )
        assert self._default_target_vel.shape == (3,), "target_velocity must have 3 elements (vx, vy, vz)"
        self.render_mode = render_mode
 
        # number of physics substeps per control step
        self.n_substeps = max(1, int(round(self.sim_dt / self.model.opt.timestep)))
 
        self.n_motors = self.model.nu  # assumes all actuators are motors
        assert self.n_motors == 4, f"Expected 4 motor actuators, found {self.n_motors}"

        # Per-motor thrust required for static hover (action = 0.0 maps here)
        total_mass = float(np.sum(self.model.body_mass))
        gravity = float(abs(self.model.opt.gravity[2]))
        self.hover_thrust = (total_mass * gravity) / self.n_motors
 
        obs_dim = 3 + 9 + 3 + 3 + 4 + 1  # +1 for altitude pos[2] (+3 for target_vel if moving)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.n_motors,), dtype=np.float32
        )

        self.target_pos = np.zeros(3, dtype=np.float64)
        self.target_vel = np.zeros(3, dtype=np.float64)  # static targets by default
        self.prev_action = np.zeros(self.n_motors, dtype=np.float32)
        self.motor_state = np.full(self.n_motors, self.hover_thrust, dtype=np.float64)
        self.prev_pos_error = 0.0
        self._step_count = 0

        self._viewer = None

    def set_target_sampling_range(self, new_range: float):
        self.target_sampling_range = float(new_range)

    @staticmethod
    def _euler_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
        cr, sr = np.cos(roll * 0.5), np.sin(roll * 0.5)
        cp, sp = np.cos(pitch * 0.5), np.sin(pitch * 0.5)
        cy, sy = np.cos(yaw * 0.5), np.sin(yaw * 0.5)
        return np.array([
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ], dtype=np.float64)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        if self.init_perturb:
            start_pos = np.array([
                self.np_random.uniform(-0.3, 0.3),
                self.np_random.uniform(-0.3, 0.3),
                self.np_random.uniform(1.0, 2.0),
            ], dtype=np.float64)
            roll = float(self.np_random.uniform(-np.deg2rad(10.0), np.deg2rad(10.0)))
            pitch = float(self.np_random.uniform(-np.deg2rad(10.0), np.deg2rad(10.0)))
            yaw = float(self.np_random.uniform(-np.pi, np.pi))
            self.data.qpos[:3] = start_pos
            self.data.qpos[3:7] = self._euler_to_quat(roll, pitch, yaw)
            self.data.qvel[:3] = self.np_random.uniform(-0.3, 0.3, size=3)
            self.data.qvel[3:6] = self.np_random.uniform(-0.3, 0.3, size=3)
        else:
            start_pos = self.np_random.uniform(-0.2, 0.2, size=3)
            start_pos[2] = abs(start_pos[2]) + 0.5
            self.data.qpos[:3] = start_pos
            self.data.qpos[3:7] = [1, 0, 0, 0]
            self.data.qvel[:] = 0.0

        mujoco.mj_forward(self.model, self.data)

        # sample a new target position
        self.target_pos = self.np_random.uniform(
            -self.target_sampling_range, self.target_sampling_range, size=3
        )
        self.target_pos[2] = abs(self.target_pos[2]) + 0.5  # keep target above ground
        self.target_vel = self._default_target_vel.copy()

        self.prev_action[:] = 0.0
        self.motor_state[:] = self.hover_thrust
        self.prev_pos_error = float(np.linalg.norm(self.target_pos - self.data.qpos[0:3]))
        self._step_count = 0
        obs = self._get_obs()
        info = {"target_pos": self.target_pos.copy()}
        return obs, info

    def step(self, action):
        action = np.clip(action, -1.0, 1.0).astype(np.float32)

        ctrl_cmd = self._scale_action(action)
        dt = float(self.model.opt.timestep)
        alpha = dt / (self.motor_tau + dt) if self.motor_tau > 0.0 else 1.0

        for _ in range(self.n_substeps):
            self.motor_state += alpha * (ctrl_cmd - self.motor_state)
            self.data.ctrl[:] = self.motor_state
            mujoco.mj_step(self.model, self.data)

        # Advance target continuously when target_vel is non-zero
        if np.any(self.target_vel != 0.0):
            self.target_pos += self.target_vel * self.sim_dt
            self.target_pos[2] = max(self.target_pos[2], 0.5)

        terminated = self._check_termination()
        reward, reward_info = self._compute_reward(action, terminated)

        # Update prev_action, prev_pos_error, and step counter before building next obs
        self.prev_action = action.copy()
        self.prev_pos_error = float(np.linalg.norm(self.target_pos - self.data.qpos[0:3]))
        self._step_count += 1

        obs = self._get_obs()
        truncated = self._step_count >= self.max_episode_steps

        info = {
            "target_pos": self.target_pos.copy(),
            "pos_error_norm": self.prev_pos_error,
            **reward_info,
        }
        return obs, reward, terminated, truncated, info
   
    def _scale_action(self, action_normalized: np.ndarray) -> np.ndarray:
        """[-1, 1] -> hover-centered thrust [0, 2 * hover_thrust] clipped to [0, motor_max]."""
        ctrl = self.hover_thrust + action_normalized * self.hover_thrust
        return np.clip(ctrl, 0.0, self.motor_max)
    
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
            np.array([pos[2]], dtype=np.float64),
            #target_vel_body,
        ]).astype(np.float32)
        return obs

    def _compute_reward(self, action: np.ndarray, terminated: bool = False):
        pos = self.data.qpos[0:3]
        lin_vel_world = self.data.qvel[0:3]
        ang_vel = self.data.qvel[3:6]
        R = self._get_rotation_matrix()
        up_z = float(R[2, 2])  # z-component of body's up vector in world frame; 1.0 = level

        pos_error_norm = float(np.linalg.norm(self.target_pos - pos))

        # --- smooth bounded multi-scale distance shaping (coarse + mid + fine) ---
        pos_coarse = float(np.exp(-0.5 * pos_error_norm))
        pos_mid = float(np.exp(-2.5 * pos_error_norm))
        pos_fine = float(np.exp(-6.0 * pos_error_norm))
        pos_reward = pos_coarse + pos_mid + pos_fine

        # --- dense progress reward for approaching targets ---
        progress_reward = float(np.clip(3.0 * (self.prev_pos_error - pos_error_norm), -1.5, 1.5))

        # --- attitude, yaw, and velocity damping only very close to target ---
        upright_reward = 0.1 * max(0.0, up_z)
        ang_vel_penalty = -0.015 * float(np.dot(ang_vel, ang_vel)) - 0.04 * float(ang_vel[2] ** 2)
        near_factor = float(np.exp(-5.0 * pos_error_norm))
        vel_penalty = -0.15 * near_factor * float(np.linalg.norm(lin_vel_world))

        # --- hover-centered effort & smoothness penalties ---
        action_penalty = -0.005 * float(np.dot(action, action))
        action_rate_penalty = -0.015 * float(np.sum((action - self.prev_action) ** 2))

        alive_bonus = 0.2
        term_penalty = -20.0 if terminated else 0.0

        reward = (
            pos_reward
            + progress_reward
            + upright_reward
            + ang_vel_penalty
            + vel_penalty
            + action_penalty
            + action_rate_penalty
            + alive_bonus
            + term_penalty
        )

        info = {
            "pos_reward": pos_reward,
            "progress_reward": progress_reward,
            "upright_reward": upright_reward,
            "ang_vel_penalty": ang_vel_penalty,
            "vel_penalty": vel_penalty,
            "action_penalty": action_penalty,
            "action_rate_penalty": action_rate_penalty,
            "term_penalty": term_penalty,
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