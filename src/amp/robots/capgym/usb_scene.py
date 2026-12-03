"""MuJoCo implementation of the loose-plug, fixed-port insertion scene."""

from __future__ import annotations

from math import cos, sin
from xml.etree.ElementTree import SubElement

import numpy as np
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import TableArena
from robosuite.models.tasks import ManipulationTask

from amp.benchmarks.usb_insert import CONTROL_FREQ, MAX_STEPS

from . import usb_layout as L
from .embodiment_robosuite import CAMERA_HEIGHT, CAMERA_WIDTH

TABLE_Z = .8
TABLE_SIZE = (.9, .92, .05)
TARGET_XY = (-.11, 0.)


def _vec(values):
    return " ".join(str(float(v)) for v in values)


def _body(parent, name, xy, z, yaw):
    return SubElement(parent, "body", name=name, pos=_vec((*xy, z)),
                      quat=_vec((cos(yaw / 2), 0, 0, sin(yaw / 2))))


def _box(parent, name, spans, color, **attrs):
    bounds = np.asarray(spans)
    if np.any(bounds[:, 1] <= bounds[:, 0]):
        return
    SubElement(parent, "geom", name=name, type="box", pos=_vec(bounds.mean(axis=1)),
               size=_vec(np.diff(bounds, axis=1).ravel() / 2), rgba=_vec(color), **attrs)


def _laptop(world, layout):
    laptop = _body(world, "usb_laptop", layout.laptop_xy, TABLE_Z, layout.laptop_yaw)
    k, sign, j, _ = L.FACES[layout.face]
    h = np.asarray(L.LAPTOP[:2]) / 2
    bottom, top = L.RISER, L.RISER + L.LAPTOP[2]
    pocket = max(.014, *(L.CONNECTORS[p.connector].tip[0] + .002 for p in layout.ports))
    shell, dark = (.48, .50, .54, 1), (.05, .06, .08, 1)

    def slab(name, depths, lateral, heights, color=shell, **attrs):
        axes = [None, None, heights]
        axes[k] = sorted(sign * (h[k] - depth) for depth in depths)
        axes[j] = lateral
        _box(laptop, name, axes, color, **attrs)

    _box(laptop, "usb_riser", ((-h[0], h[0]), (-h[1], h[1]), (0, bottom)), dark)
    slab("usb_chassis", (pocket, 2 * h[k]), (-h[j], h[j]), (bottom, top))
    edge = -h[j]
    for i, port in enumerate(sorted(layout.ports, key=lambda p: p.offset)):
        spec = L.CONNECTORS[port.connector]
        width, height = np.asarray(spec.tip[1:]) / 2 + spec.clearance
        span = port.offset - width, port.offset + width
        lo, hi = port.z - height, port.z + height
        slab(f"usb_face_{i}", (0, pocket), (edge, span[0]), (bottom, top))
        slab(f"usb_sill_{i}", (0, pocket), span, (bottom, lo))
        slab(f"usb_lintel_{i}", (0, pocket), span, (hi, top))
        back = pocket if port.target else L.DISTRACTOR_DEPTH
        slab(f"usb_socket_back_{i}", (back, back + .001), span, (lo, hi), dark)
        for side, lateral, heights in (
            ("left", (span[0] - .001, span[0]), (lo - .001, hi + .001)),
            ("right", (span[1], span[1] + .001), (lo - .001, hi + .001)),
            ("bottom", span, (lo - .001, lo)), ("top", span, (hi, hi + .001)),
        ):
            slab(f"usb_trim_{i}_{side}", (-.0002, 0), lateral, heights, dark,
                 contype="0", conaffinity="0")
        edge = span[1]
    slab("usb_face_end", (0, pocket), (edge, h[j]), (bottom, top))
    _box(laptop, "usb_keyboard", ((-.135, .135), (-.055, .09), (top, top + .0015)),
         dark, contype="0", conaffinity="0")


def _plug(world, layout):
    spec = L.CONNECTORS[layout.ports[0].connector]
    hx, hy, hz = np.asarray(spec.housing) / 2
    tx, ty, tz = spec.tip
    stand = _body(world, "usb_stand", layout.plug_xy, TABLE_Z, layout.plug_yaw)
    sx, sy = min(.010, hx - .002), max(.002, hy - .003)
    _box(stand, "usb_stand_geom", ((-sx, sx), (-sy, sy), (0, L.STAND_HEIGHT)),
         (.30, .34, .40, 1))
    plug = _body(world, "usb_plug", layout.plug_xy, TABLE_Z + L.STAND_HEIGHT + hz,
                 layout.plug_yaw)
    SubElement(plug, "joint", name="usb_free", type="free", damping=".001")
    SubElement(plug, "inertial", pos="0 0 0", mass=str(spec.mass), diaginertia="0.0000004 0.0000008 0.0000008")
    contact = dict(friction="1.1 .006 .0002", condim="4", solref=".004 1",
                   solimp=".99 .999 .0001", margin="0")
    _box(plug, "usb_housing", ((-hx, hx), (-hy, hy), (-hz, hz)), (.12, .13, .15, 1), **contact)
    _box(plug, "usb_tip", ((hx, hx + tx), (-ty / 2, ty / 2), (-tz / 2, tz / 2)),
         (.78, .81, .84, 1), **{**contact, "friction": ".35 .002 .0001"})


class UsbInsertion(ManipulationEnv):
    def __init__(self, *, layout, controller_configs, render=True):
        self.layout = layout
        super().__init__(robots="Panda", controller_configs=controller_configs,
                         initialization_noise=None,
                         has_renderer=False, has_offscreen_renderer=render, use_camera_obs=render,
                         camera_names=L.CAMERA if render else [], camera_depths=True,
                         camera_heights=CAMERA_HEIGHT, camera_widths=CAMERA_WIDTH, renderer="mujoco",
                         horizon=MAX_STEPS, control_freq=CONTROL_FREQ, hard_reset=False)

    def _load_model(self):
        super()._load_model()
        self.robots[0].init_qpos = np.array(L.Q_HOME)
        robot = self.robots[0].robot_model
        robot.set_base_xpos(robot.base_xpos_offset["table"](TABLE_SIZE[0]))
        arena = TableArena(table_full_size=TABLE_SIZE, table_offset=(0, 0, TABLE_Z))
        _laptop(arena.worldbody, self.layout)
        _plug(arena.worldbody, self.layout)
        pos = np.array((-.22, .56, 1.34))
        back = pos - (-.08, .02, TABLE_Z)
        back /= np.linalg.norm(back)
        right = np.cross((0, 0, 1), back)
        right /= np.linalg.norm(right)
        SubElement(arena.worldbody, "camera", name=L.CAMERA, pos=_vec(pos),
                   xyaxes=_vec((*right, *np.cross(back, right))), fovy="38")
        self.model = ManipulationTask(mujoco_arena=arena, mujoco_robots=[robot])

    def _check_success(self):
        data = self.sim.data
        return L.seated(self.layout, TABLE_Z, data.get_body_xpos("usb_plug"),
                        data.get_body_xmat("usb_plug")[:, 0])

    def reward(self, action=None):
        return float(self._check_success())
