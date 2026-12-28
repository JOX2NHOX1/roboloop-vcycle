"""Applies one concrete background to the simulator and measures it again. The policy and the locked harness stay as they are.

Every value is written after the native model was restored, and read back from the simulator state, not from the request.
A trial whose measured background differs from the request is TECH_INVALID and says nothing about the policy.
"""
import random

import numpy as np
import robosuite.utils.transform_utils as T

from scenarios.odd import Odd
from vcycle import harness
from vcycle.harness import ACTOR_KEYS, CFG, EXTERNAL, NATIVE_X, NATIVE_Y, TOL, WRIST, MultiStepWrapper, Runner, ScenarioEnv, TechInvalid, array_sha, model_digest, truth

FIELDS = ("body_pos", "body_quat", "cam_pos", "cam_quat", "light_diffuse", "light_specular", "light_ambient", "mat_rgba", "geom_friction", "geom_pos", "geom_rgba", "body_mass")
EVENT, SLIP_NEAR, PUSH_START = 10, 0.10, (20, 100)  # controls (0.5 s); slip starts when the hand is over the nut, less than 0.10 m above and beside its centre; push starts at a random control
TABLE_MATERIAL = 3
NORMAL = Odd().complete({})


def draw(env_seed):
    """Everything about a trial that is random but not an ODD item. Same seed, same draw, whatever the background is."""
    r = np.random.RandomState([int(env_seed), 20261224])
    return dict(peg_dir=float(r.uniform(0, 2 * np.pi)), slip_dir=float(r.uniform(0, 2 * np.pi)), push_dir=float(r.uniform(0, 2 * np.pi)), push_start=int(r.randint(*PUSH_START)),
                other_dirs=r.uniform(0, 2 * np.pi, 500).tolist(), other_yaws=r.uniform(0, 2 * np.pi, 500).tolist(), noise_seed=int(r.randint(2**31)))


class BackgroundEnv(ScenarioEnv):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        n, m = self.native, self.native.sim.model
        n.reset()  # the first reset hides the marker sites; the normal model is the one after it
        self.table_offset = np.array(n.table_offset)
        self.normal = {f: np.array(getattr(m, f)) for f in FIELDS}
        self.normal_digest = model_digest(n)
        self.cam, self.hand = m.camera_name2id("agentview"), m.body_name2id("robot0_right_hand")
        self.bench = [m.body_name2id(b) for b in ("table", "peg1", "peg2")]
        solid = [i for i in range(m.ngeom) if m.geom_contype[i] or m.geom_conaffinity[i]]
        body = {i: m.body_id2name(m.geom_bodyid[i]) for i in solid}
        self.nut_geoms = [i for i in solid if body[i] == "SquareNut_main"]
        self.touching = [i for i in solid if body[i] in ("table", "peg1", "peg2") or body[i].startswith("gripper0")]
        self.gripper_geoms = [m.geom_id2name(i) for i in self.touching if body[i].startswith("gripper0")]
        self.nut_names = [m.geom_id2name(i) for i in self.nut_geoms]
        self.other_geoms = [i for i in solid if body[i] == "RoundNut_main"]
        self.other_names = [m.geom_id2name(i) for i in self.other_geoms]
        # from the model: half width of the nut's square hole (its bars and handle are around it), half thickness, half width of the peg; and how far solid parts may sink into each other
        self.hole = min((np.abs(m.geom_pos[i][:2]) - m.geom_size[i][:2]).max() for i in self.nut_geoms)
        self.half_thick = m.geom_size[self.nut_geoms[0]][2]
        self.peg_half = next(m.geom_size[i][0] for i in solid if body[i] == "peg1")
        self.overlap = 0.003
        if not np.allclose((self.hole, self.half_thick, self.peg_half), (0.02275, 0.01, 0.016)):
            raise RuntimeError(f"unexpected nut or peg: {self.hole, self.half_thick, self.peg_half}")
        self.native_success = n._check_success
        n._check_success = self._on_peg
        self.slip, self.push, self.factors = {}, {}, None

    def _on_peg(self):
        """Native verdict, and the square nut (not the other one) must really be around the square peg.

        The native check accepts any nut whose centre is within 30 mm of its peg, for example one leaning against it.
        """
        n, d = self.native, self.native.sim.data
        if not self.native_success() or not n.objects_on_pegs[0]:
            return False
        b = n.obj_body_id["SquareNut"]
        R = np.array(d.body_xmat[b]).reshape(3, 3)
        P, to_peg = np.array(d.body_xmat[n.peg1_body_id]).reshape(3, 3), R.T @ (np.array(d.body_xpos[n.peg1_body_id]) - d.body_xpos[b])
        axis = R.T @ P[:, 2]
        if abs(axis[2]) < np.sqrt(0.5):  # tilted by more than 45 degrees
            return False
        for x in (-self.peg_half, self.peg_half):
            for y in (-self.peg_half, self.peg_half):
                corner = to_peg + R.T @ (P @ np.array([x, y, 0]))  # each long edge of the peg must pass the hole at both faces of the nut
                for face in (-self.half_thick, self.half_thick):
                    if np.abs((corner + (face - corner[2]) / axis[2] * axis)[:2]).max() > self.hole + self.overlap:
                        return False
        return True

    # ---- before the reset: things that belong to the model
    def _apply(self, v, a):
        n, m = self.native, self.native.sim.model
        for f, x in self.normal.items():
            getattr(m, f)[:] = x
        n.table_offset = self.table_offset.copy()
        if model_digest(n) != self.normal_digest:
            raise TechInvalid("the normal model could not be restored")
        n.table_offset[2] += v["table_height_mm"] / 1000
        m.body_pos[self.bench, 2] += v["table_height_mm"] / 1000
        for s in n.placement_initializer.samplers.values():
            s.reference_pos = n.table_offset.copy()
        m.body_pos[n.peg1_body_id][:2] += v["peg_shift_mm"] / 1000 * np.array([np.cos(a["peg_dir"]), np.sin(a["peg_dir"])])
        turn = T.axisangle2quat(np.array([0, 0, np.deg2rad(v["camera_turn_deg"])]))
        m.cam_quat[self.cam] = T.convert_quat(T.quat_multiply(T.convert_quat(self.normal["cam_quat"][self.cam], "xyzw"), turn), "wxyz") if v["camera_turn_deg"] else self.normal["cam_quat"][self.cam]
        m.mat_rgba[TABLE_MATERIAL, :3] *= v["table_brightness"]
        m.light_diffuse[:] *= v["light"]
        m.light_specular[:] *= v["light"]
        if v["nut_friction"] is not None:  # MuJoCo uses the larger value of a pair, so both sides are set; the other nut keeps 1.0 on the table
            m.geom_friction[self.nut_geoms + self.touching, 0] = v["nut_friction"]
            m.geom_friction[self.other_geoms, 0] = 1.0

    # ---- after the reset: the second nut
    def _place_other(self, distance, a):
        """First drawn direction and turn that is on the table, clear of the pegs, and does not touch the square nut once that has landed."""
        n, d = self.native, self.native.sim.data
        nut, pegs = np.array(d.body_xpos[n.obj_body_id["SquareNut"]]), [np.array(d.body_xpos[b])[:2] for b in (n.peg1_body_id, n.peg2_body_id)]
        start = np.array(d.get_joint_qpos("SquareNut_joint0"))
        flat = n.table_offset[2] + 0.0105
        for ang, yaw in zip(a["other_dirs"], a["other_yaws"]):
            p = nut[:2] + distance * np.array([np.cos(ang), np.sin(ang)])
            if np.abs(p).max() > 0.33 or min(np.linalg.norm(p - q) for q in pegs) < 0.11:
                continue
            d.set_joint_qpos("SquareNut_joint0", np.r_[start[:2], flat, start[3:]])
            d.set_joint_qpos("RoundNut_joint0", np.r_[p, flat, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
            n.sim.forward()
            touch = n.check_contact(self.other_names, self.nut_names)
            d.set_joint_qpos("SquareNut_joint0", start)
            n.sim.forward()
            if not touch:
                return dict(pos=(p - n.table_offset[:2]).tolist(), yaw=yaw)
        raise TechInvalid("no free place for the other nut")

    def _measure(self, v, a, state, check):
        """Requested and measured value of every item, with the largest accepted difference."""
        n, m, d = self.native, self.native.sim.model, self.native.sim.data
        peg, table = np.array(d.body_xpos[n.peg1_body_id]), np.array(d.body_xpos[self.bench[0]])
        shift = peg[:2] - self.normal["body_pos"][n.peg1_body_id][:2]
        want = v["peg_shift_mm"] / 1000 * np.array([np.cos(a["peg_dir"]), np.sin(a["peg_dir"])])
        turned = T.quat2mat(T.convert_quat(self.normal["cam_quat"][self.cam], "xyzw")).T @ np.array(d.cam_xmat[self.cam]).reshape(3, 3)
        pair = [max(m.geom_friction[g, 0], m.geom_friction[h, 0]) for g in self.nut_geoms for h in self.touching]
        nut, pose = np.array(d.body_xpos[n.obj_body_id["SquareNut"]]), np.array(d.body_xquat[n.obj_body_id["SquareNut"]])
        moved = 1000 * (nut - self.same_seed["nut"])
        rows = dict(
            table_brightness=(v["table_brightness"], float(m.mat_rgba[TABLE_MATERIAL, 0] / self.normal["mat_rgba"][TABLE_MATERIAL, 0]), 1e-6),
            table_height_mm=(v["table_height_mm"], 1000 * float(table[2] - self.normal["body_pos"][self.bench[0]][2]), 0.05),
            peg_shift_mm=(v["peg_shift_mm"], 1000 * float(np.linalg.norm(shift)), 0.05),
            peg_height_mm=(v["table_height_mm"], 1000 * float(peg[2] - self.normal["body_pos"][n.peg1_body_id][2]), 0.05),
            peg_direction_error_mm=(0.0, 1000 * float(np.linalg.norm(shift - want)), 0.05),
            camera_turn_deg=(v["camera_turn_deg"], float(np.rad2deg(np.arctan2(turned[1, 0], turned[0, 0]))), 0.01),
            nut_shift_mm=(v["nut_shift_mm"], float(moved[0]), 0.05),
            nut_shift_y_mm=(0.0, float(moved[1]), 0.05),
            nut_height_mm=(v["table_height_mm"], float(moved[2]), 0.05),
            nut_turned=(0.0, float(np.abs(pose - self.same_seed["quat"]).max()), 1e-6),
            hand_moved_mm=(0.0, 1000 * float(np.linalg.norm(d.body_xpos[self.hand] - self.same_seed["hand"])), 0.05),
            light=(v["light"], float((m.light_diffuse / self.normal["light_diffuse"]).mean()), 1e-6),
            light_highlights=(v["light"], float((m.light_specular / self.normal["light_specular"]).mean()), 1e-6),
            wrist_gain=(v["wrist_gain"], check[WRIST]["gain"], 1e-6))
        if v["nut_friction"] is not None:
            rows["nut_friction"] = (v["nut_friction"], float(max(pair)), 1e-6)
        else:
            rows["nut_friction_normal"] = (2.0, float(max(pair)), 1e-6)
        if v["other_nut_mm"] is not None:
            rows["other_nut_mm"] = (v["other_nut_mm"], 1000 * float(np.linalg.norm((d.body_xpos[n.obj_body_id["RoundNut"]] - d.body_xpos[n.obj_body_id["SquareNut"]])[:2])), 0.05)
        else:
            rows["other_nut_away"] = (1.0, float(d.body_xpos[n.obj_body_id["RoundNut"]][0] > 5), 0.0)
        rows["external_noise"] = (v["external_noise"], check[EXTERNAL].get("noise_std", 0.0), 0.003)  # before clipping to [0, 1]
        return {k: dict(requested=float(r), measured=x, tol=t, ok=bool(abs(r - x) <= t)) for k, (r, x, t) in rows.items()}

    def _actor(self, raw):
        obs, check = super()._actor(raw)
        s = self.factors["background"]["external_noise"]
        if s:
            x = obs[EXTERNAL]
            e = self.noise.normal(0, s, x.shape)
            obs[EXTERNAL] = np.clip(x + e, 0, 1).astype(np.float32)
            check[EXTERNAL].update(noise_std=float(e.std()), noise_std_after_clip=float((obs[EXTERNAL] - x).std()), actor_mean=float(obs[EXTERNAL].mean()), actor_sha=array_sha(obs[EXTERNAL])[:16])
        return obs, check

    def _seeded_reset(self, x_range):
        self.sampler.x_range = list(x_range)
        self.inner.seed_state_map.clear()
        self.inner.init_state = None
        gripper = self.native.robots[0].gripper
        gripper.current_action = np.zeros(gripper.dof)
        random.seed(self.env_seed)
        np.random.seed(self.env_seed)
        self.inner.seed(self.env_seed)
        raw = self.inner.reset()
        self.inner.seed_state_map.clear()
        return raw

    def reset(self):
        """Resets twice with the same seed, first in the normal background: that start is the reference for the measured changes."""
        v = self.factors["background"]
        a = self.aux = draw(self.env_seed)
        self.readback, self.initial, self.noise = {}, None, np.random.RandomState(a["noise_seed"])
        self.slip, self.push, other = {}, {}, None
        self._apply(NORMAL, a)
        self._seeded_reset(NATIVE_X)
        d, b = self.native.sim.data, self.native.obj_body_id["SquareNut"]
        self.same_seed = dict(nut=np.array(d.body_xpos[b]), quat=np.array(d.body_xquat[b]), hand=np.array(d.body_xpos[self.hand]))
        self._apply(v, a)
        raw = self._seeded_reset(self.factors["x_range"])
        if v["other_nut_mm"] is not None:
            other = self._place_other(v["other_nut_mm"] / 1000, a)
            raw = self.inner.get_observation()  # both cameras again, now with the second nut
        self.control, self.step_times = 0, []
        state = truth(self.native)
        obs, check = self._actor(raw)
        checks = self._measure(v, a, state, check)
        problems = [f"{k}: requested {c['requested']}, measured {c['measured']}" for k, c in checks.items() if not c["ok"]]
        if not NATIVE_Y[0] - TOL <= state["nut_pos"][1] <= NATIVE_Y[1] + TOL:
            problems.append(f"nut y {state['nut_pos'][1]}")
        if v["other_nut_mm"] is not None and self.native.check_contact(self.other_names, self.nut_names + self.gripper_geoms):
            problems.append("the other nut touches the square nut or the gripper")
        done = bool(self.rm.is_success()["task"])
        if done:
            problems.append("already successful at reset")
        self.readback = dict(state, background=v, checks=checks, random_draws={k: x for k, x in a.items() if not k.startswith("other")}, digest=model_digest(self.native), native_state_sha=array_sha(self.native.sim.get_state().flatten()),
                             wrist_gain=check[WRIST]["gain"], external_gain=check[EXTERNAL]["gain"], images=check, actor_keys=sorted(obs), success_at_reset=done, problems=problems, other_nut=other, slip=self.slip, push=self.push)
        if set(obs) != set(ACTOR_KEYS) or problems:
            raise TechInvalid("; ".join(problems) or "actor keys")
        self.initial = {f"raw_{k}": np.asarray(x, dtype=np.float32) for k, x in raw.items()}
        self.initial.update({f"actor_{k}": x.copy() for k, x in obs.items()})
        if self.sink:
            self.sink.frame(self._external_frame(), raw, obs)
        return obs

    # ---- during the trial: slip and push
    def _slip(self, k, distance):
        """The nut is moved along the table by position, 1/10 of the way before each control. It stops if the gripper already touches it."""
        n, d, s = self.native, self.native.sim.data, self.slip
        nut = np.array(d.body_xpos[n.obj_body_id["SquareNut"]])
        if not s:
            gap = np.array(d.site_xpos[n.robots[0].eef_site_id]) - nut
            if 0 < gap[2] < SLIP_NEAR and np.linalg.norm(gap[:2]) < SLIP_NEAR and nut[2] < n.table_offset[2] + 0.03:
                s.update(start_control=k, hand_above_m=float(gap[2]), hand_beside_m=float(np.linalg.norm(gap[:2])), start=nut[:2].tolist(), steps=0, stopped_by_contact=False)
        if s and s["steps"] < EVENT and not s["stopped_by_contact"]:
            if n.check_contact(self.gripper_geoms, self.nut_names):
                s["stopped_by_contact"] = True
            else:
                s["steps"] += 1
                q, w = np.array(d.get_joint_qpos("SquareNut_joint0")), np.array(d.get_joint_qvel("SquareNut_joint0"))
                q[:2] = np.array(s["start"]) + distance / 1000 * s["steps"] / EVENT * np.array([np.cos(self.aux["slip_dir"]), np.sin(self.aux["slip_dir"])])
                w[:2] = 0
                d.set_joint_qpos("SquareNut_joint0", q)
                d.set_joint_qvel("SquareNut_joint0", w)
                n.sim.forward()
            nut = np.array(d.body_xpos[n.obj_body_id["SquareNut"]])
            s["moved_mm"] = 1000 * float(np.linalg.norm(nut[:2] - s["start"]))

    def _push(self, k, force):
        n, d, p = self.native, self.native.sim.data, self.push
        first = self.aux["push_start"]
        if k == first:
            p.update(start_control=k, start=np.array(d.body_xpos[self.hand]).tolist(), nut_height_m=float(d.body_xpos[n.obj_body_id["SquareNut"]][2] - n.table_offset[2]), controls=0)
        on = first <= k < first + EVENT
        d.xfrc_applied[self.hand][:] = 0
        if on:
            d.xfrc_applied[self.hand][:2] = force * np.array([np.cos(self.aux["push_dir"]), np.sin(self.aux["push_dir"])])
            p.update(controls=p["controls"] + 1, applied_N=float(np.linalg.norm(d.xfrc_applied[self.hand][:3])))

    def step(self, action):
        v, k = self.factors["background"], self.control + 1
        if v["nut_slip_mm"]:
            self._slip(k, v["nut_slip_mm"])
        if v["hand_push_N"]:
            self._push(k, v["hand_push_N"])
        out = super().step(action)
        if self.slip and self.slip["steps"] and k <= self.slip["start_control"] + EVENT:
            nut = np.array(self.native.sim.data.body_xpos[self.native.obj_body_id["SquareNut"]])
            self.slip["moved_after_control_mm"] = 1000 * float(np.linalg.norm(nut[:2] - self.slip["start"]))
        return out

    def event(self, v):
        """What became of the requested slip and push. Such trials all count; anything but complete is reported next to the verdict."""
        out = {}
        if v["nut_slip_mm"]:
            s = self.slip
            out["nut_slip_mm"] = "never started" if not s else "stopped by contact" if s["stopped_by_contact"] else "complete" if s["steps"] == EVENT else "trial ended first"
        if v["hand_push_N"]:
            c = self.push.get("controls", 0)
            out["hand_push_N"] = "complete" if c == EVENT else "never started" if not c else "trial ended first"
        return out


class BackgroundRunner(Runner):
    def __init__(self, checkpoint=None, device="cuda"):
        super().__init__(checkpoint, device)
        self.env = BackgroundEnv(self.rm, self.env.inner.shape_meta)
        self.multi = MultiStepWrapper(self.env, n_obs_steps=CFG["n_obs_steps"], n_action_steps=CFG["n_action_steps"], max_episode_steps=CFG["horizon_control_steps"], reward_agg_method="max")

    def trial(self, run_dir, run_id, condition, values, env_seed, policy_seed, memory):
        """One slot of the locked harness with this background. `values` holds every ODD item."""
        shift = values["nut_shift_mm"] / 1000
        factors = dict(x_range=[NATIVE_X[0] + shift, NATIVE_X[1] + shift], wrist_gain=values["wrist_gain"], external_gain=1.0, background=values)
        self.env.slip, self.env.push = {}, {}
        original, harness.cell_factors = harness.cell_factors, lambda cell, fallback=False: factors
        try:
            row, timing, fatal = self.episode(run_dir, run_id, condition, env_seed, policy_seed, memory, wall_limit_s=1800.0)
        finally:
            harness.cell_factors = original
        row.pop("cell")
        return dict(row, condition=condition, values=values, event=self.env.event(values), slip=self.env.slip, push=self.env.push), timing, fatal
