import importlib.util
import sys
import unittest
from math import cos, sin

import numpy as np

from amp import benchmarks
from amp.benchmarks import capgym
from amp.benchmarks import usb_insert as U
from amp.robots.capgym import usb_layout as L


class UsbLayoutTest(unittest.TestCase):
    def test_reference_and_random_layouts(self):
        l = L.layout_for()
        self.assertEqual((l.face, l.heading, len(l.ports)), ("left", 180, 1))
        np.testing.assert_allclose(l.laptop_xy, (.3, .55))
        layouts = [L.layout_for("peg", i) for i in range(25)]
        self.assertEqual({l.face for l in layouts}, set(L.FACES))
        self.assertTrue(any(len(l.ports) == 2 for l in layouts))
        self.assertEqual(layouts[17], L.layout_for("peg", 17))
        l = L.layout_for("peg", 17, face="right", heading=45, offset=0, distractor="")
        self.assertEqual((l.face, l.heading, l.ports[0].offset, len(l.ports)), ("right", 45, 0, 1))

    def test_grading_uses_connector_depth_and_target_lateral_tolerance(self):
        for connector, spec in L.CONNECTORS.items():
            with self.subTest(connector=connector):
                l = L.layout_for(connector, 17)
                target = np.array((*l.target_xy, l.ports[0].z))
                axis = -np.array((*l.outward, 0))
                base = target - spec.tip_end * axis
                self.assertFalse(L.seated(l, 0, base + (spec.seat - .0001) * axis, axis))
                self.assertTrue(L.seated(l, 0, base + (spec.seat + .0001) * axis, axis))
                self.assertFalse(L.seated(l, 0, base + (spec.seat + .0001) * axis
                                          + (0, 0, .0021), axis))

    def test_catalog_is_opt_in(self):
        self.assertEqual(benchmarks.get("capgym").default_corpus, "libero-pro")
        self.assertNotIn("usb_insert", benchmarks.corpus_tasks("robosuite"))
        self.assertEqual(set(benchmarks.corpus_tasks(U.CORPUS)), U.TASKS.keys())
        units = benchmarks.expand(U.CORPUS, tasks=("usb_insert",), layouts=(0, 17))
        self.assertEqual([(u.task_set, u.episode) for u in units], [(U.TASK_SET, 0), (U.TASK_SET, 17)])
        self.assertIsNone(capgym.unit_spec("usb_insert", 0)["seed"])
        self.assertEqual(capgym.unit_spec("usb_insert", 17)["seed"], 17)

    def test_adapter_keeps_official_task_sets_separate(self):
        from amp.robots.capgym.client import AdapterUnavailable, make_adapter
        from amp.robots.capgym.families import family

        self.assertEqual(family(capgym.task_set_of("nut_assembly")).adapter, "official")
        with self.assertRaisesRegex(AdapterUnavailable, "requires --adapter robosuite-usb"):
            make_adapter("official", task_set=U.TASK_SET, cameras="droid", seed=0)

    @unittest.skipIf(sys.version_info < (3, 11), "eval launcher runs in the AMP host interpreter")
    def test_eval_keeps_official_protocol_separate(self):
        from unittest.mock import patch

        from amp.contracts.model import AgentProfile, ModelSpec
        from amp.eval.capgym_official import build_study, parser

        a = parser()
        common = ("--harness", "amp1_basic", "--model", "test", "--output", "unused")
        agent = AgentProfile(ModelSpec("test", "openai-chat", "test"))
        with patch("amp.eval.capgym_official.make_profile", return_value=agent):
            usb = build_study(a.parse_args([*common, "--corpus", U.CORPUS, "--layouts", "17"]),
                              ["usb_insert"])
            official = build_study(a.parse_args([*common, "--corpus", "robosuite"]), ["nut_assembly"])
        self.assertFalse(usb.protocol.official)
        self.assertEqual(usb.units[0].episode, 17)
        self.assertTrue(official.protocol.official)


def scripted_insert(adapter):
    """Test policy: use simulator truth only to build a repeatable joint-command fixture."""
    import mujoco as mj
    from scipy.spatial.transform import Rotation

    from amp.robots.capgym import embodiment_robosuite as ER
    from amp.robots.capgym.usb_scene import TABLE_Z

    env = adapter.robosuite_env
    model, data = env.sim.model._model, env.sim.data._data
    indices = env.robots[0]._ref_joint_pos_indexes
    dofs = env.robots[0]._ref_joint_vel_indexes
    eef = model.body(ER.EE_LINK).id
    plug = model.body("usb_plug").id
    scratch = mj.MjData(model)
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))

    def joints(position, orientation):
        starts = (data.qpos[indices], (0, 0, 0, -1.7, 0, 1.7, .785), ER.Q_HOME_CUBE)
        for start in starts:
            scratch.qpos[:] = data.qpos
            scratch.qpos[indices] = start
            for _ in range(140):
                mj.mj_kinematics(model, scratch)
                mj.mj_comPos(model, scratch)
                r = scratch.xmat[eef].reshape(3, 3)
                error = np.r_[position - scratch.xpos[eef],
                              Rotation.from_matrix(orientation @ r.T).as_rotvec()]
                if np.linalg.norm(error) < 1e-6:
                    return scratch.qpos[indices].copy()
                mj.mj_jacBody(model, scratch, jacp, jacr, eef)
                jac = np.vstack((jacp[:, dofs], jacr[:, dofs]))
                dq = jac.T @ np.linalg.solve(jac @ jac.T + np.eye(6) * .0001, error)
                dq *= min(1., .14 / max(.14, np.max(np.abs(dq))))
                scratch.qpos[indices] = np.clip(scratch.qpos[indices] + dq, ER.Q_MIN, ER.Q_MAX)
        raise AssertionError(f"IK did not converge for {position}: {error}")

    def move(position, orientation, grip, ticks):
        q = joints(np.asarray(position), orientation)
        for _ in range(ticks):
            adapter.apply([*q, grip])

    def orient(yaw):
        return np.array([[-sin(yaw), cos(yaw), 0], [cos(yaw), sin(yaw), 0], [0, 0, -1]])

    layout = env.layout
    spec = L.CONNECTORS[layout.ports[0].connector]
    r = orient(layout.plug_yaw)
    grasp = data.xpos[plug].copy() - r[:, 1] * .003 - (0, 0, .0036)
    if r[:, 0] @ data.xmat[eef].reshape(3, 3)[:, 0] < 0:
        r[:, :2] *= -1
    move(grasp + (0, 0, .15), r, 0, 75)
    move(grasp + (0, 0, .03), r, 0, 30)
    move(grasp, r, 0, 45)
    move(grasp, r, 1, 25)
    move(grasp + (0, 0, .11), r, 1, 50)
    if data.xpos[plug, 2] < TABLE_Z + .1:
        raise AssertionError(f"plug not held after lift: {data.xpos[plug]}")

    axis = -np.array((*layout.outward, 0))
    port = np.array((*layout.target_xy, TABLE_Z + layout.ports[0].z))
    ee_r = data.xmat[eef].reshape(3, 3)
    hand_to_plug = ee_r.T @ (data.xpos[plug] - data.xpos[eef])
    plug_rot = ee_r.T @ data.xmat[plug].reshape(3, 3)
    goal = np.column_stack((axis, np.cross((0, 0, 1), axis), (0, 0, 1)))
    carry = goal @ plug_rot.T

    def tip_at(depth, z=0.):
        return port + axis * (depth - spec.tip_end) - carry @ hand_to_plug + (0, 0, z)

    move(tip_at(-.065, .10), carry, 1, 55)
    move(tip_at(-.065), carry, 1, 55)
    move(tip_at(-.008), carry, 1, 55)
    final_depth = min(spec.seat + .004, spec.tip[0] - .0005)
    for depth in np.linspace(-.007, final_depth, 22):
        move(tip_at(depth), carry, 1, 12)
    move(tip_at(depth), carry, 0, 22)
    move(tip_at(-.065), carry, 0, 50)


@unittest.skipUnless(importlib.util.find_spec("robosuite"), "requires the Robosuite interpreter")
class UsbPhysicsTest(unittest.TestCase):
    def test_four_connectors_are_pickable_and_seatable(self):
        from amp.robots.capgym.robosuite_usb import UsbAdapter

        a = UsbAdapter(render=False)
        self.addCleanup(a.close)
        for task, episode in [*((name, 0) for name in U.TASKS), ("usb_insert", 4)]:
            with self.subTest(task=task, episode=episode):
                a.load(task)
                a.reset(episode)
                self.assertEqual(a.success(), (False, 0.))
                scripted_insert(a)
                env = a.robosuite_env
                self.assertEqual(a.success(), (True, 1.), str(env.sim.data.get_body_xpos("usb_plug")))

    def test_seeded_ports_have_distinct_collidable_depths_and_restart(self):
        import mujoco as mj

        from amp.robots.capgym.robosuite_usb import UsbAdapter
        from amp.robots.capgym.usb_scene import TABLE_Z

        def reset():
            a = UsbAdapter(render=False)
            self.addCleanup(a.close)
            a.load("usb_insert")
            a.reset(17)
            return a

        a = reset()
        env = a.robosuite_env
        layout = env.layout
        model, data = env.sim.model._model, env.sim.data._data
        axis = np.array((*layout.outward, 0))
        _, _, j, _ = L.FACES[layout.face]
        tangent = np.array((cos(layout.laptop_yaw), sin(layout.laptop_yaw), 0)) if j == 0 \
            else np.array((-sin(layout.laptop_yaw), cos(layout.laptop_yaw), 0))
        target, decoy = layout.ports

        def obstacle(offset, z):
            point = np.array((*layout.target_xy, TABLE_Z + z)) + offset * tangent + .01 * axis
            geom = np.array([-1], dtype=np.int32)
            distance = mj.mj_ray(model, data, point, -axis, None, True,
                                 model.body("usb_plug").id, geom)
            self.assertGreaterEqual(geom[0], 0)
            self.assertNotEqual(model.geom_contype[geom[0]], 0)
            return distance - .01

        self.assertGreater(obstacle(0., target.z), L.CONNECTORS[target.connector].seat)
        self.assertAlmostEqual(obstacle(decoy.offset - target.offset, decoy.z), .003, places=6)
        self.assertAlmostEqual(obstacle(-.02, target.z), 0., places=6)
        a.apply([*a.embodiment().arms[0].q_home, 0.])
        self.assertEqual(a.sim_steps(), 1)
        b = reset()
        self.assertEqual(a.fingerprint(), b.fingerprint())
        self.assertEqual(b.success(), (False, 0.))
        scripted_insert(b)
        self.assertEqual(b.success(), (True, 1.))

    def test_compatible_tip_cannot_seat_in_distractor(self):
        import mujoco as mj

        from amp.robots.capgym.robosuite_usb import UsbAdapter
        from amp.robots.capgym.usb_scene import TABLE_Z

        a = UsbAdapter(render=False)
        self.addCleanup(a.close)
        a.load("usb_c_insert")
        a.reset(22)
        env = a.robosuite_env
        layout = env.layout
        target, decoy = layout.ports
        self.assertEqual(decoy.connector, "hdmi")
        self.assertEqual(layout.face, "back")
        model, data = env.sim.model._model, env.sim.data._data
        body = model.body("usb_plug").id
        q = int(model.joint("usb_free").qposadr[0])
        axis = -np.array((*layout.outward, 0.))
        tangent = np.array((cos(layout.laptop_yaw), sin(layout.laptop_yaw), 0.))
        mouth = np.array((*layout.target_xy, TABLE_Z + decoy.z))
        mouth += (decoy.offset - target.offset) * tangent
        tip_end = L.CONNECTORS[target.connector].tip_end
        yaw = np.arctan2(axis[1], axis[0])
        data.qpos[q:q + 7] = [*(mouth - (tip_end + .002) * axis), cos(yaw / 2), 0, 0, sin(yaw / 2)]
        mj.mj_forward(model, data)
        data.xfrc_applied[body, :3] = .12 * axis - model.body_mass[body] * model.opt.gravity
        for _ in range(120):
            mj.mj_step(model, data)
        tip = data.xpos[body] + tip_end * data.xmat[body].reshape(3, 3)[:, 0]
        self.assertAlmostEqual(float((tip - mouth) @ axis), L.DISTRACTOR_DEPTH, delta=.0005)
        self.assertEqual(a.success(), (False, 0.))
