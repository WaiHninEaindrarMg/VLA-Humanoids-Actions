"""Python wrapper around our 3-humanoid MuJoCo scene.

Features:
- Blue humanoid (14 position-controlled joints) is the VLA agent.
- Red humanoid (6 upper-body joints) actively fights back with BOTH hands when
  Blue fights, and turns to receive the smartphone from Green!
- Green humanoid (12 joints: crouch + legs + torso + arms) sees the smartphone
  on the ground, crouches down to pick it up, stands back up, and hands it to Red!
"""

from pathlib import Path
import mujoco
import numpy as np


XML_PATH = Path(__file__).parent / "humanoid_actions.xml"

JOINT_NAMES = [
    "torso_pitch",
    "torso_yaw",
    "r_shoulder_pitch",
    "r_shoulder_roll",
    "r_elbow",
    "l_shoulder_pitch",
    "l_shoulder_roll",
    "l_elbow",
    "r_hip_pitch",
    "r_knee",
    "r_ankle",
    "l_hip_pitch",
    "l_knee",
    "l_ankle",
]

PHONE_GROUND_POS = np.array([0.45, 0.42, 0.016], dtype=np.float64)


class HumanoidActionEnv:
    """Clean 50 Hz MuJoCo environment for language-conditioned humanoid actions."""

    def __init__(self, image_size: int = 128, frame_skip: int = 4):
        self.model = mujoco.MjModel.from_xml_path(str(XML_PATH))
        self.data = mujoco.MjData(self.model)
        self.image_size = image_size
        self.frame_skip = frame_skip  # 0.005s * 4 = 0.02s -> 50 Hz control

        # Actuators: 0..13 = Blue (VLA), 14..19 = Red (6), 20..31 = Green (12)
        self.nu = len(JOINT_NAMES)
        self._red_slice = slice(14, 20)
        self._green_slice = slice(20, 32)
        self.ctrl_low = self.model.actuator_ctrlrange[: self.nu, 0].copy()
        self.ctrl_high = self.model.actuator_ctrlrange[: self.nu, 1].copy()

        # Look up exact qpos / qvel addresses for Blue's root and 14 joints
        root_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "root")
        self._root_qpos_adr = int(self.model.jnt_qposadr[root_jnt_id])
        self._joint_qpos_adrs = np.array(
            [self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JOINT_NAMES],
            dtype=np.int32,
        )
        self._joint_qvel_adrs = np.array(
            [self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JOINT_NAMES],
            dtype=np.int32,
        )

        # Look up body / site / mocap IDs
        self._mouth_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "mouth_site")
        self._r_hand_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "r_hand_site")
        self._l_hand_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "l_hand_site")
        self._red_r_hand_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "red_r_hand_site")
        self._green_r_hand_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "green_r_hand_site")
        self._pelvis_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self._chair_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "chair")
        self._red_pelvis_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "red_pelvis")

        # Save nominal body positions so each reset randomizes cleanly around them
        self._chair_base_pos = self.model.body_pos[self._chair_body_id].copy()
        self._red_base_pos = self.model.body_pos[self._red_pelvis_body_id].copy()
        self._phone_ground_pos = PHONE_GROUND_POS.copy()

        phone_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "phone")
        self._phone_mocap_id = int(self.model.body_mocapid[phone_body_id])

        self._renderer = None
        self._fight_active = False
        self._phone_active = False
        self._still_steps = 0
        self._phone_step = 0
        self._phone_holder = "ground"  # "ground" -> "green" -> "red"
        self._step_count = 0

    def _get_renderer(self) -> mujoco.Renderer:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=self.image_size, width=self.image_size)
        return self._renderer

    def reset(self, seed: int | None = None, noise_scale: float = 0.0) -> dict:
        """Reset scene: Blue standing, Red & Green relaxed, smartphone on the ground."""
        rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)

        self._fight_active = False
        self._phone_active = False
        self._still_steps = 0
        self._phone_step = 0
        self._phone_holder = "ground"
        self._step_count = 0

        # Restore nominal scene positions before applying per-episode randomization
        self.model.body_pos[self._chair_body_id] = self._chair_base_pos.copy()
        self.model.body_pos[self._red_pelvis_body_id] = self._red_base_pos.copy()
        self._phone_ground_pos = PHONE_GROUND_POS.copy()

        if noise_scale > 0.0:
            # Randomize Blue's start (x, y) & initial joint angles
            self.data.qpos[self._root_qpos_adr + 0] += rng.uniform(-0.05, 0.05) * noise_scale
            self.data.qpos[self._root_qpos_adr + 1] += rng.uniform(-0.06, 0.06) * noise_scale
            self.data.qpos[self._joint_qpos_adrs] += rng.uniform(-0.05, 0.05, size=self.nu) * noise_scale

            # Randomize Chair, Red fighter, and Phone-on-Ground positions (no fixed layout!)
            self.model.body_pos[self._chair_body_id, 0] += rng.uniform(-0.04, 0.04) * noise_scale
            self.model.body_pos[self._chair_body_id, 1] += rng.uniform(-0.05, 0.05) * noise_scale
            self.model.body_pos[self._red_pelvis_body_id, 0] += rng.uniform(-0.05, 0.05) * noise_scale
            self.model.body_pos[self._red_pelvis_body_id, 1] += rng.uniform(-0.05, 0.05) * noise_scale
            self._phone_ground_pos[0] += rng.uniform(-0.07, 0.07) * noise_scale
            self._phone_ground_pos[1] += rng.uniform(-0.07, 0.07) * noise_scale

        # Smartphone starts clearly visible ON THE GROUND at its randomized spot
        self.data.mocap_pos[self._phone_mocap_id] = self._phone_ground_pos

        # Relaxed initial poses
        self.data.ctrl[: self.nu] = 0.0
        self.data.ctrl[self._red_slice] = np.array([0.0, 0.0, -0.12, -0.25, -0.12, -0.25])
        self.data.ctrl[self._green_slice] = np.array(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.12, 0.0, -0.25, -0.12, -0.25]
        )
        mujoco.mj_forward(self.model, self.data)
        return self.get_obs(render=False)

    def _sync_phone_pose(self):
        if self._phone_holder == "green":
            self.data.mocap_pos[self._phone_mocap_id] = self.data.site_xpos[self._green_r_hand_site_id]
        elif self._phone_holder == "red":
            self.data.mocap_pos[self._phone_mocap_id] = self.data.site_xpos[self._red_r_hand_site_id]
        else:
            self.data.mocap_pos[self._phone_mocap_id] = self._phone_ground_pos

    def _update_partners(self):
        """Update Red (2-hand fighting / phone receiver) & Green (crouch pickup & handover)."""
        pelvis_z = float(self.data.xpos[self._pelvis_body_id, 2])
        r_hand_pos = self.data.site_xpos[self._r_hand_site_id]
        l_hand_pos = self.data.site_xpos[self._l_hand_site_id]

        # 1. Trigger Green's ground phone pickup ONLY when Blue stands completely still for 0.5s (25 steps)
        is_standing_still = pelvis_z > 0.80 and float(np.max(np.abs(self.data.ctrl[: self.nu]))) < 0.08
        if (not self._fight_active) and is_standing_still:
            self._still_steps += 1
            if self._still_steps >= 25:
                self._phone_active = True
        else:
            self._still_steps = 0

        # 2. Trigger Red's two-handed fighting when Blue punches straight toward Red near y=0
        punching_toward_red = (
            (r_hand_pos[0] > 0.36 and abs(r_hand_pos[1]) < 0.28 and r_hand_pos[2] > 1.05)
            or (l_hand_pos[0] > 0.36 and abs(l_hand_pos[1]) < 0.28 and l_hand_pos[2] > 1.05)
        )
        if (not self._phone_active) and pelvis_z > 0.70 and punching_toward_red:
            self._fight_active = True

        # Default relaxed poses
        red_ctrl = np.array([0.0, 0.0, -0.12, -0.25, -0.12, -0.25])
        green_ctrl = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.12, 0.0, -0.25, -0.12, -0.25])

        if self._fight_active:
            # TWO-HANDED boxing exchange! Both red gloves stay raised and throw combos
            phase = (self._step_count % 36) / 36.0
            if phase < 0.25:
                red_ctrl = np.array([0.14, -0.38, -1.25, -1.65, -1.68, -0.08])
            elif phase < 0.50:
                red_ctrl = np.array([0.14, 0.38, -1.68, -0.08, -1.25, -1.65])
            elif phase < 0.75:
                red_ctrl = np.array([0.16, 0.0, -1.55, -0.25, -1.55, -0.25])
            else:
                red_ctrl = np.array([0.12, -0.30, -1.30, -1.55, -1.62, -0.22])

        elif self._phone_active:
            # 4-STAGE GROUND PICKUP & HANDOVER:
            # Stage 1 (0..24): Green SEES the phone on the ground & looks down at it
            # Stage 2 (24..64): Green CROUCHES down to the floor & PICKS UP the phone
            # Stage 3 (64..92): Green STANDS BACK UP holding the glowing smartphone
            # Stage 4 (92..160): Green HANDS the phone mid-air to RED, who receives & holds it!
            t = self._phone_step
            if t < 20:
                # Look down at the phone on the ground
                green_ctrl = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.45, -0.35, -0.40, 0.0, -0.30, -0.15, -0.25])
                red_ctrl = np.array([0.0, -0.45, -0.15, -0.25, -0.12, -0.25])
            elif t < 56:
                # Crouch low & reach right hand all the way down to the ground!
                green_ctrl = np.array([-0.40, -1.10, 1.75, -1.10, 1.75, 1.05, -0.35, -0.48, 0.0, -0.05, -0.20, -0.40])
                red_ctrl = np.array([0.05, -0.80, -0.25, -0.40, -0.12, -0.25])
                if t >= 46:
                    self._phone_holder = "green"
            elif t < 82:
                # Stand back up holding the smartphone clearly in front
                green_ctrl = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.08, 0.0, -1.05, 0.15, -0.85, -0.15, -0.30])
                red_ctrl = np.array([0.05, -1.10, -0.85, -0.80, -0.15, -0.30])
            elif t < 112:
                # Green extends phone out to Red; Red reaches out to receive it!
                green_ctrl = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.12, 0.25, -1.48, 0.18, -0.15, -0.15, -0.30])
                red_ctrl = np.array([0.10, -1.25, -1.45, -0.20, -0.20, -0.35])
                if t >= 104:
                    self._phone_holder = "red"
            else:
                # Green relaxes; Red holds the smartphone up in front of its visor!
                green_ctrl = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.10, -0.20, 0.0, -0.35, -0.12, -0.25])
                red_ctrl = np.array([0.05, -0.35, -1.05, -1.55, -0.15, -0.30])
            self._phone_step += 1

        self.data.ctrl[self._red_slice] = red_ctrl
        self.data.ctrl[self._green_slice] = green_ctrl

    def step(self, action: np.ndarray, render: bool = False) -> dict:
        """Apply Blue's 14 target joint angles and step simulation by 0.02 seconds."""
        action = np.asarray(action, dtype=np.float64)
        self.data.ctrl[: self.nu] = np.clip(action, self.ctrl_low, self.ctrl_high)

        self._update_partners()
        self._sync_phone_pose()

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
            self._sync_phone_pose()

        self._step_count += 1
        return self.get_obs(render=render)

    def get_state(self) -> np.ndarray:
        """Return 30D Blue robot proprioception: 14 joint pos + 14 joint vel + pelvis z + tilt."""
        qpos_joints = self.data.qpos[self._joint_qpos_adrs]
        qvel_joints = self.data.qvel[self._joint_qvel_adrs]
        pelvis_z = np.array([self.data.xpos[self._pelvis_body_id, 2]])
        qw, qx, qy, qz = self.data.qpos[self._root_qpos_adr + 3 : self._root_qpos_adr + 7]
        pelvis_pitch = np.array([np.arcsin(np.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0))])
        return np.concatenate([qpos_joints, qvel_joints, pelvis_z, pelvis_pitch]).astype(np.float32)

    def render_camera(self, camera_name: str = "front_cam") -> np.ndarray:
        renderer = self._get_renderer()
        renderer.update_scene(self.data, camera=camera_name)
        return renderer.render().copy()

    def render_all(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Render Front, Side, and Top RGB camera views."""
        return (
            self.render_camera("front_cam"),
            self.render_camera("side_cam"),
            self.render_camera("top_cam"),
        )

    def get_metrics(self) -> dict:
        pelvis_pos = self.data.xpos[self._pelvis_body_id].copy()
        mouth_pos = self.data.site_xpos[self._mouth_site_id].copy()
        r_hand_pos = self.data.site_xpos[self._r_hand_site_id].copy()
        l_hand_pos = self.data.site_xpos[self._l_hand_site_id].copy()
        return {
            "pelvis_x": float(pelvis_pos[0]),
            "pelvis_y": float(pelvis_pos[1]),
            "pelvis_z": float(pelvis_pos[2]),
            "mouth_z": float(mouth_pos[2]),
            "fight_active": bool(self._fight_active),
            "phone_active": bool(self._phone_active),
            "phone_holder": self._phone_holder,
            "r_hand_x": float(r_hand_pos[0]),
            "l_hand_x": float(l_hand_pos[0]),
            "l_hand_y": float(l_hand_pos[1]),
        }

    def get_obs(self, render: bool = False) -> dict:
        obs = {
            "state": self.get_state(),
            "metrics": self.get_metrics(),
        }
        if render:
            front, side, top = self.render_all()
            obs["image_front"] = front
            obs["image_side"] = side
            obs["image_top"] = top
        return obs

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
