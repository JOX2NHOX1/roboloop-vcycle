"""Thin single-environment harness around the pinned TRI / robomimic / robosuite code.

It does not train and does not change the policy. It adds four things only: scenario setting
through the native placement sampler, one digital gain on the actor's camera images, a per-step
trace, and the native success check used as an oracle. The actor never sees simulator state.
"""
import collections
import gc
import hashlib
import inspect
import json
import math
import random
import time
from copy import deepcopy
from pathlib import Path

import cv2
import dill
import gym
import hydra
import imageio
import numpy as np
import torch
from omegaconf import OmegaConf

import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.obs_utils as ObsUtils
from diffusion_policy.env.robomimic.robomimic_image_wrapper import RobomimicImageWrapper
from diffusion_policy.gym_util.multistep_wrapper import MultiStepWrapper
from diffusion_policy.model.common.rotation_transformer import RotationTransformer

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "config/campaign.json").read_text())
WRIST, EXTERNAL = "robot0_eye_in_hand_image", "agentview_image"
ACTOR_KEYS = {EXTERNAL: (3, 84, 84), WRIST: (3, 84, 84), "robot0_eef_pos": (3,), "robot0_eef_quat": (4,), "robot0_gripper_qpos": (2,)}
NATIVE_X, NATIVE_Y, NATIVE_Z = [-0.115, -0.11], [0.11, 0.225], 0.02
TOL = 0.001


class TechInvalid(RuntimeError):
    """The slot did not test the policy as planned. Never counted as a policy failure."""


class Terminate:
    """SIGTERM never interrupts a slot in the middle. Inside a slot it only sets a flag that guard() reads; outside it exits."""
    in_slot = pending = False

    @classmethod
    def handler(cls, *_):
        cls.pending = True
        if not cls.in_slot:
            raise SystemExit("terminated")

    @classmethod
    def leave_slot(cls):
        cls.in_slot = False
        if cls.pending:
            raise SystemExit("terminated after the slot was recorded")


class Fatal(TechInvalid):
    """NaN, out of memory, lost monitoring or an exhausted cap: the slot is invalid and the campaign stops."""


def sha(data):
    return hashlib.sha256(data).hexdigest()


def array_sha(x):
    return sha(np.ascontiguousarray(x).tobytes())


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def cell_factors(cell, fallback=False):
    x, c = int(cell[1]), int(cell[-1])
    p, v = CFG["primary_factors"], CFG["visual_only_fallback"]
    if fallback:
        return dict(x_range=v["x_sampler_range_m"], wrist_gain=v["wrist_gain"][c], external_gain=v["external_gain"][x])
    return dict(x_range=p["x_sampler_ranges_m"][x], wrist_gain=p["wrist_gain"][c], external_gain=p["external_gain"])


# ---------------------------------------------------------------- policy
def load_policy(path, device="cuda"):
    """Same variant as TRI eval.py (workspace.model). Optimizer and EMA weights are dropped on the CPU."""
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    kw = {"weights_only": False} if "weights_only" in inspect.signature(torch.load).parameters else {}
    with open(path, "rb") as f:
        payload = torch.load(f, map_location="cpu", pickle_module=dill, **kw)
    cfg, state, variants = payload["cfg"], payload["state_dicts"]["model"], sorted(payload["state_dicts"])
    del payload
    gc.collect()
    policy = hydra.utils.instantiate(cfg.policy)
    result = policy.load_state_dict(state, strict=True)
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode())
        h.update(state[k].numpy().tobytes())
    info = dict(state_dicts_in_file=variants, selected="model", tensors=len(state), missing=list(result.missing_keys),
                unexpected=list(result.unexpected_keys), model_state_sha256=h.hexdigest(),
                parameters=int(sum(p.numel() for p in policy.parameters())), policy_class=type(policy).__name__,
                config_sha256=sha(json.dumps(OmegaConf.to_container(cfg, resolve=True), sort_keys=True, default=str).encode()),
                horizon=policy.horizon, n_obs_steps=policy.n_obs_steps, n_action_steps=policy.n_action_steps,
                num_inference_steps=policy.num_inference_steps, abs_action=bool(cfg.task.abs_action),
                shape_meta=OmegaConf.to_container(cfg.policy.shape_meta, resolve=True),
                task_shape_meta_identical=OmegaConf.to_container(cfg.policy.shape_meta, resolve=True) == OmegaConf.to_container(cfg.task.shape_meta, resolve=True))
    del state
    gc.collect()
    policy.to(device).eval()
    for p in policy.parameters():
        p.requires_grad_(False)
    want = (CFG["model_horizon"], CFG["n_obs_steps"], CFG["n_action_steps"], CFG["num_inference_steps"], True, set(ACTOR_KEYS))
    got = (info["horizon"], info["n_obs_steps"], info["n_action_steps"], info["num_inference_steps"], info["abs_action"], set(info["shape_meta"]["obs"]))
    if want != got or not info["task_shape_meta_identical"]:
        raise RuntimeError(f"checkpoint config does not match the locked design: {got}")
    return policy, info


# ---------------------------------------------------------------- environment
def resolved_env_meta():
    m = json.loads((ROOT / "config/env_args_square_ph_abs_source.json").read_text())
    k = m["env_kwargs"]
    k.update(camera_names=["agentview", "robot0_eye_in_hand"], camera_heights=84, camera_widths=84, camera_depths=False,
             reward_shaping=True, use_object_obs=False, use_camera_obs=True, ignore_done=True)
    k["controller_configs"]["control_delta"] = False
    return m


def create_env(shape_meta):
    """Same calls as TRI robomimic_image_runner.create_env (MIT), without its dataset and multiprocessing parts."""
    modality = collections.defaultdict(list)
    for key, attr in shape_meta["obs"].items():
        modality[attr.get("type", "low_dim")].append(key)
    ObsUtils.initialize_obs_modality_mapping_from_dict(modality)
    env = EnvUtils.create_env_from_metadata(env_meta=deepcopy(resolved_env_meta()), render=False, render_offscreen=True, use_image_obs=True)
    env.env.hard_reset = False
    native, c = env.env, env.env.robots[0].controller
    s = native.placement_initializer.samplers["SquareNutSampler"]
    found = dict(env=type(native).__name__, robot=native.robots[0].name, controller=c.name, use_delta=bool(c.use_delta), action_dim=int(native.action_dim),
                 control_hz=native.control_freq, x_range=list(s.x_range), y_range=list(s.y_range), rotation=s.rotation, z_offset=s.z_offset,
                 reference_pos=np.asarray(s.reference_pos).tolist(), cameras=list(native.camera_names), hard_reset=native.hard_reset)
    want = dict(env="NutAssemblySquare", robot="Panda", controller="OSC_POSE", use_delta=False, action_dim=7, control_hz=20, x_range=NATIVE_X,
                y_range=NATIVE_Y, rotation=None, z_offset=NATIVE_Z, reference_pos=np.asarray(native.table_offset).tolist(),
                cameras=["agentview", "robot0_eye_in_hand"], hard_reset=False)
    if found != want:
        raise RuntimeError(f"native environment differs from the locked design: {found}")
    return env, found


def model_digest(native):
    """Fixed layers L1, L2 and L5: the compiled model must stay the same in every slot."""
    m = native.sim.model
    groups = dict(geometry=("geom_pos", "geom_quat", "geom_size", "geom_type", "body_pos", "body_quat"), cameras=("cam_pos", "cam_quat", "cam_fovy"),
                  physics=("geom_friction", "geom_solref", "geom_solimp", "body_mass", "body_inertia", "dof_damping"),
                  appearance=("geom_rgba", "mat_rgba", "tex_rgb", "light_pos", "light_dir", "light_diffuse", "light_ambient"))
    out = {g: sha(b"".join(np.ascontiguousarray(getattr(m, f)).tobytes() for f in fields)) for g, fields in groups.items()}
    c = native.robots[0].controller
    out["controller"] = sha(json.dumps(dict(kp=np.asarray(c.kp).tolist(), kd=np.asarray(c.kd).tolist(), hi=np.asarray(c.output_max).tolist(),
                                            lo=np.asarray(c.output_min).tolist(), delta=bool(c.use_delta), hz=native.control_freq)).encode())
    out["xml"] = sha(m.get_xml().encode())
    return out


def truth(native):
    """Simulator state for the evaluator only. It is written to the trace and never returned to the actor."""
    d = native.sim.data
    nut, peg = native.obj_body_id["SquareNut"], native.peg1_body_id
    grip = d.site_xpos[native.robots[0].eef_site_id]
    p, q = np.array(d.body_xpos[nut]), np.array(d.body_xpos[peg])
    return dict(table_offset=np.asarray(native.table_offset).tolist(), nut_pos=(p - native.table_offset).tolist(), nut_quat_wxyz=np.array(d.body_xquat[nut]).tolist(), peg_pos=(q - native.table_offset).tolist(),
                peg_dx=float(abs(p[0] - q[0])), peg_dy=float(abs(p[1] - q[1])), reach=float(1 - np.tanh(10 * np.linalg.norm(grip - p))))


class ScenarioEnv(gym.Env):
    """Scenario, single gain, oracle and trace between RobomimicImageWrapper and MultiStepWrapper."""

    def __init__(self, robomimic_env, shape_meta, external_video=480, reference=None):
        self.rm, self.native = robomimic_env, robomimic_env.env
        self.inner = RobomimicImageWrapper(env=robomimic_env, shape_meta=shape_meta, init_state=None, render_obs_key=EXTERNAL)
        self.observation_space, self.action_space = self.inner.observation_space, self.inner.action_space
        self.sampler = self.native.placement_initializer.samplers["SquareNutSampler"]
        self.size, self.sink, self.factors, self.reference = external_video, None, None, reference

    def configure(self, factors, env_seed, sink=None):
        self.factors, self.env_seed, self.sink = factors, env_seed, sink

    def _actor(self, raw):
        if set(raw) != set(ACTOR_KEYS):
            raise TechInvalid(f"actor keys {sorted(raw)}")
        obs, check = {}, {}
        for k, shape in ACTOR_KEYS.items():
            x = np.asarray(raw[k], dtype=np.float32)
            if x.shape != shape or not np.isfinite(x).all():
                raise Fatal(f"bad observation {k} {x.shape}, finite={np.isfinite(x).all()}")
            if k in (WRIST, EXTERNAL):
                if x.min() < 0 or x.max() > 1:
                    raise TechInvalid(f"{k} outside [0,1]")
                gain = self.factors["wrist_gain" if k == WRIST else "external_gain"]
                y = (x * np.float32(gain)).copy()
                residual = float(np.abs(y.astype(np.float64) - x.astype(np.float64) * gain).max())
                power = float((x.astype(np.float64) ** 2).sum())
                measured = float((x.astype(np.float64) * y).sum() / power) if power > 0 else float("nan")
                if not (residual <= 1e-6 and abs(measured - gain) <= 1e-6):
                    raise TechInvalid(f"{k} gain readback {measured} residual {residual}")
                check[k] = dict(gain=measured, residual=residual, raw_mean=float(x.mean()), actor_mean=float(y.mean()), raw_sha=array_sha(x)[:16], actor_sha=array_sha(y)[:16])
                obs[k] = y
            else:
                obs[k] = x.copy()
        return obs, check

    def _external_frame(self):
        # 480 px fits the native 640x480 offscreen buffer; a larger render would resize it and change the model XML.
        return self.native.sim.render(camera_name="agentview", width=self.size, height=self.size)[::-1]

    def reset(self):
        self.readback, self.initial = {}, None
        self.sampler.x_range = list(self.factors["x_range"])
        self.inner.seed_state_map.clear()
        self.inner.init_state = None
        # The pinned gripper integrates its command and a soft reset does not clear it: restore the constructor value.
        gripper = self.native.robots[0].gripper
        gripper.current_action = np.zeros(gripper.dof)
        random.seed(self.env_seed)
        np.random.seed(self.env_seed)
        self.inner.seed(self.env_seed)
        t = time.perf_counter()
        raw = self.inner.reset()
        self.inner.seed_state_map.clear()
        self.control, self.step_times = 0, []
        state = truth(self.native)
        lo, hi = self.factors["x_range"]
        x, y = state["nut_pos"][:2]
        digest = model_digest(self.native)
        obs, check = self._actor(raw)
        self.readback = dict(state, x_range=[lo, hi], digest=digest, native_state_sha=array_sha(self.native.sim.get_state().flatten()),
                             wrist_gain=check[WRIST]["gain"], external_gain=check[EXTERNAL]["gain"], images=check, actor_keys=sorted(obs),
                             gripper_command=np.asarray(gripper.current_action).tolist(), use_delta=bool(self.native.robots[0].controller.use_delta), success_at_reset=bool(self.rm.is_success()["task"]))
        problems = []
        if not lo - TOL <= x <= hi + TOL:
            problems.append(f"nut x {x}")
        if not NATIVE_Y[0] - TOL <= y <= NATIVE_Y[1] + TOL:
            problems.append(f"nut y {y}")
        if self.reference is None:
            self.reference = dict(peg=state["peg_pos"], table_offset=state["table_offset"], digest=digest)
        if np.abs(np.subtract(state["peg_pos"], self.reference["peg"])).max() > TOL:
            problems.append("peg moved")
        if state["table_offset"] != self.reference["table_offset"]:
            problems.append("table moved")
        if digest != self.reference["digest"]:
            problems.append("fixed layers changed: " + ",".join(k for k in digest if digest[k] != self.reference["digest"][k]))
        if self.readback["success_at_reset"]:
            problems.append("already successful at reset")
        self.readback["problems"] = problems
        if problems:
            raise TechInvalid("; ".join(problems))
        self.initial = {f"raw_{k}": np.asarray(v, dtype=np.float32) for k, v in raw.items()}
        self.initial.update({f"actor_{k}": v.copy() for k, v in obs.items()})
        if self.sink:
            self.sink.frame(self._external_frame(), raw, obs)
        return obs

    def step(self, action):
        t = time.perf_counter()
        if not np.isfinite(action).all():
            raise Fatal("non-finite action")
        self.control += 1
        row = dict(control=self.control, action=np.asarray(action).tolist())
        try:
            try:
                raw, reward, _, _ = self.inner.step(action)
            finally:  # physics may have advanced even if the observation failed: keep the native verdict
                success, native_done = bool(self.rm.is_success()["task"]), bool(self.native.done)
                row.update(oracle_success=success, native_done=native_done, truth=truth(self.native))
            row["reward"] = float(reward)
            obs, check = self._actor(raw)
            row.update(images=check, proprio={k: obs[k].tolist() for k in ACTOR_KEYS if k not in (WRIST, EXTERNAL)})
            if self.sink:
                self.sink.frame(self._external_frame(), raw, obs)
        except Exception as e:
            row["error"] = f"{type(e).__name__}: {e}"
            raise
        finally:  # a control that was started always leaves a trace row
            if self.sink:
                self.sink.trace(dict(row, step_s=time.perf_counter() - t))
            self.step_times.append(time.perf_counter() - t)
        if native_done and not success:
            raise TechInvalid("unexpected native done")
        return obs, float(reward), success, {"success": success}


# ---------------------------------------------------------------- evidence
class Sink:
    """Raw evidence of one slot: trace JSONL, every 84x84 camera frame, and a labelled three-panel video."""

    def __init__(self, run_dir, run_id, wrist_gain):
        self.dir, self.id, self.count = Path(run_dir), run_id, 0
        for d in ("trace", "frames", "videos", "readbacks", "timing"):
            (self.dir / d).mkdir(parents=True, exist_ok=True)
        self.trace_path, self.video_path = self.dir / "trace" / f"{run_id}.jsonl", self.dir / "videos" / f"{run_id}.mp4"
        self.f = self.trace_path.open("x")
        self.video = imageio.get_writer(str(self.video_path), fps=20, codec="libx264", quality=8, macro_block_size=16, format="FFMPEG")
        self.wrist, self.external = [], []
        self.blank = np.asarray(self._labels(wrist_gain))

    @staticmethod
    def _labels(gain):
        from PIL import Image, ImageDraw, ImageFont
        import matplotlib
        font = ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"), 15)
        im = Image.new("RGB", (784, 560), (24, 24, 24))
        d = ImageDraw.Draw(im)
        for xy, text in (((8, 5), "external camera (evidence render)"), ((540, 5), "wrist camera, raw 84x84"), ((540, 285), f"wrist, policy input x{gain:.2f}")):
            d.text(xy, text, fill=(255, 255, 255), font=font)
        return im

    def trace(self, row):
        self.f.write(json.dumps(row) + "\n")

    def frame(self, external, raw, actor):
        """Left: external camera, 480 px evidence render. Right: raw wrist image, then the wrist image the policy got."""
        small = [np.clip(np.moveaxis(x[WRIST], 0, -1) * 255 + 0.5, 0, 255).astype(np.uint8) for x in (raw, actor)]
        canvas = self.blank.copy()
        canvas[28:560, 0:532] = cv2.resize(external, (532, 532), interpolation=cv2.INTER_LINEAR)
        for i, x in enumerate(small):
            canvas[28 + 280 * i:280 + 280 * i, 532:784] = x.repeat(3, 0).repeat(3, 1)
        self.video.append_data(canvas)
        self.count += 1
        self.wrist.append(small[0])
        self.external.append(np.clip(np.moveaxis(raw[EXTERNAL], 0, -1) * 255 + 0.5, 0, 255).astype(np.uint8))

    def close(self, initial, readback, calls):
        """Returns the number of frames that decode from the finished video."""
        self.video.close()
        np.savez_compressed(self.dir / "frames" / f"{self.id}.npz", wrist_raw_u8=np.array(self.wrist), external_raw_u8=np.array(self.external),
                            **calls, **{f"initial_{k}": v for k, v in (initial or {}).items()})
        (self.dir / "readbacks" / f"{self.id}.json").write_text(json.dumps(readback, indent=1))
        return sum(1 for _ in imageio.v2.get_reader(str(self.video_path)).iter_data()) if self.count else 0


# ---------------------------------------------------------------- one episode
class Runner:
    def __init__(self, checkpoint, device="cuda", reference=None):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        self.device = torch.device(device)
        self.policy, self.policy_info = load_policy(checkpoint, self.device) if checkpoint else (None, None)
        shape_meta = self.policy_info["shape_meta"] if checkpoint else OmegaConf.to_container(OmegaConf.load(
            Path(inspect.getfile(RobomimicImageWrapper)).parents[2] / "config/task/square_image_abs.yaml").shape_meta)
        self.rm, self.env_info = create_env(shape_meta)
        self.env = ScenarioEnv(self.rm, shape_meta, reference=reference)
        self.multi = MultiStepWrapper(self.env, n_obs_steps=CFG["n_obs_steps"], n_action_steps=CFG["n_action_steps"],
                                      max_episode_steps=CFG["horizon_control_steps"], reward_agg_method="max")
        self.rot = RotationTransformer("axis_angle", "rotation_6d")

    def infer(self, obs):
        tensors = {k: torch.from_numpy(np.asarray(v)).unsqueeze(0).to(self.device, dtype=torch.float32) for k, v in obs.items()}
        shapes = {k: tuple(v.shape) for k, v in tensors.items()}
        if shapes != {k: (1, 2) + s for k, s in ACTOR_KEYS.items()}:
            raise TechInvalid(f"actor input {shapes}")
        with torch.no_grad():
            out = self.policy.predict_action(tensors)["action"]
        out = out.detach().cpu().numpy()
        if out.shape != (1, 8, 10) or not np.isfinite(out).all():
            raise Fatal(f"policy action {out.shape}, finite={np.isfinite(out).all()}")
        a = out[0]
        env_action = np.concatenate([a[:, :3], self.rot.inverse(a[:, 3:9]), a[:, -1:]], axis=-1)
        if env_action.shape != (8, 7) or not np.isfinite(env_action).all():
            raise Fatal("non-finite action after the rotation transform")
        return a, env_action

    def episode(self, run_dir, run_id, cell, env_seed, policy_seed, memory, fallback=False, wall_limit_s=900.0):
        """Runs one slot to its first success, to 500 controls, or to a technical stop. No retry.

        Returns (row, timing, fatal). fatal means: record this slot and stop the campaign.

        Decision point: caps, the slot limit and SIGTERM are read by guard() before the reset, after every inference, after every
        action chunk, and one last time when video, frames, readback and timing are on disk. That last call fixes the verdict. The
        terminal trace line (with decided_at) and the CSV row follow at once; anything later only stops the next slot.
        """
        factors, start, env = cell_factors(cell, fallback), time.perf_counter(), self.env
        sink, infer_s, chunks, raw_actions, first_input = None, [], [], [], None
        reset_s, torch_peak, reason, success, fatal = None, 0.0, "", False, False
        env.initial, env.readback, env.control, env.step_times = None, {}, 0, []
        torch.cuda.reset_peak_memory_stats()

        def guard():
            if Terminate.pending:
                raise Fatal("terminated by signal")
            memory.check(torch_peak)
            if time.perf_counter() - start > wall_limit_s:
                raise TechInvalid("wall-clock limit of the slot")

        try:
            sink = Sink(run_dir, run_id, factors["wrist_gain"])
            guard()
            env.configure(factors, env_seed, sink)
            t = time.perf_counter()
            obs = self.multi.reset()
            reset_s = time.perf_counter() - t
            random.seed(policy_seed)
            np.random.seed(policy_seed)
            torch.manual_seed(policy_seed)
            torch.cuda.manual_seed_all(policy_seed)
            self.policy.reset()
            done = False
            while not done:
                if first_input is None:
                    first_input = {f"policy_input_{k}": np.asarray(v, dtype=np.float32) for k, v in obs.items()}
                torch.cuda.synchronize()
                t = time.perf_counter()
                raw10, act7 = self.infer(obs)
                torch.cuda.synchronize()
                infer_s.append(time.perf_counter() - t)
                torch_peak = torch.cuda.max_memory_reserved() / 2**20
                guard()
                raw_actions.append(raw10)
                chunks.append(act7)
                obs, _, done, _ = self.multi.step(act7)
                done = bool(done)
                guard()
            success = bool(self.rm.is_success()["task"])
            if not success and env.control != CFG["horizon_control_steps"]:
                raise TechInvalid("stopped early without success")
            status = "SUCCESS" if success else "TASK_FAIL"
        except BaseException as e:  # recorded as invalid, never retried
            fatal = isinstance(e, Fatal) or not isinstance(e, Exception) or "out of memory" in str(e)
            status, reason, success = "TECH_INVALID", f"{type(e).__name__}: {e}"[:300], False
        t = time.perf_counter()
        frames = None
        if sink:
            calls = dict(policy_actions10=np.array(raw_actions, np.float32), env_actions7=np.array(chunks, np.float64), **(first_input or {}))
            try:
                frames = sink.close(env.initial, dict(env.readback, configured=factors, cell=cell, env_seed=env_seed), calls)
                if status != "TECH_INVALID" and not frames == sink.count == len(sink.wrist) == env.control + 1:
                    raise RuntimeError(f"video frames {frames}, expected {env.control + 1}")
            except Exception as e:
                status, reason, success, fatal = "TECH_INVALID", f"evidence not saved: {type(e).__name__}: {e}"[:300], False, True
        timing = dict(reset_s=reset_s, inference_s=infer_s, step_max_s=max(env.step_times, default=None), step_mean_s=float(np.mean(env.step_times)) if env.step_times else None,
                      save_s=time.perf_counter() - t, elapsed_s=time.perf_counter() - start, torch_peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                      torch_peak_reserved_mib=torch_peak, device_peak_mib=memory.peak_mib)
        try:
            if sink:
                (Path(run_dir) / "timing" / f"{run_id}.json").write_text(json.dumps(timing, indent=1))
            if status != "TECH_INVALID":
                guard()
        except Exception as e:
            status, reason, success, fatal = "TECH_INVALID", f"at the decision point: {type(e).__name__}: {e}"[:300], False, True
        if sink:
            try:
                sink.trace(dict(terminal=status, reason=reason, controls=env.control, chunks=len(chunks), frames=frames, cell=cell, env_seed=env_seed, policy_seed=policy_seed, factors=factors, decided_at=time.time()))
                sink.f.close()
            except Exception as e:
                status, reason, success, fatal = "TECH_INVALID", f"trace not saved: {e}"[:300], False, True
        rb = env.readback
        return dict(cell=cell, env_seed=env_seed, policy_seed=policy_seed, status=status, run_id=run_id, actual_controls=env.control,
                    elapsed_s=round(timing["elapsed_s"], 3), invalid_reason=reason, first_success_step=env.control if success else "",
                    actual_x_m=rb["nut_pos"][0] if rb else "", actual_wrist_gain=rb.get("wrist_gain", ""), actual_external_gain=rb.get("external_gain", ""),
                    trace_path=f"trace/{run_id}.jsonl", video_path=f"videos/{run_id}.mp4", readback_path=f"readbacks/{run_id}.json",
                    peak_vram_mib=round(memory.peak_mib)), timing, fatal


def quat_angle(a, b):
    return 2 * math.acos(min(1.0, abs(float(np.dot(a, b)))))
