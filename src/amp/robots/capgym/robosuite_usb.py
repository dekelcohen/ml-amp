"""AMP's standard simulator adapter for the Robosuite USB insertion task set."""

from __future__ import annotations

import os

import numpy as np

from amp.benchmarks import usb_insert as U
from amp.link.robot import description_sha256

from . import embodiment_robosuite as ER
from . import usb_layout
from .adapter import env_call
from .official_robosuite import capx_root, describe_env, ee_in_root, fingerprint_of, frame_of

CONTROLLER = "capx/integrations/robosuite/controllers/config/robots/panda_joint_ctrl.json"


def _embodiment():
    return ER._spec(U.EMBODIMENT, usb_layout.Q_HOME, usb_layout.CAMERA,
                    (.16, 1.06, .46, -.15, -.08, -.12, -.10))


EMBODIMENTS = {U.TASK_SET: _embodiment}


class UsbAdapter:
    features = ("grade",)
    gripper_metric_length = .04
    _render_width, _render_height = ER.CAMERA_WIDTH, ER.CAMERA_HEIGHT

    def __init__(self, *, render=True):
        self.render = render
        self.task = None
        self.robosuite_env = None
        self.unit = None
        self._robot = None
        self._scratch = {}
        self._fingerprint = None
        self.controller_cfg = capx_root() / CONTROLLER

    def embodiment(self):
        return EMBODIMENTS[U.TASK_SET]()

    def robot_description(self):
        if self._robot is None:
            if self.robosuite_env is None:
                self.load(next(iter(U.TASKS)))
                self.reset(0)
            self._robot = describe_env(self)
            if description_sha256(*self._robot) != ER.DESCRIPTION_SHA256:
                self._robot = None
                raise ValueError("USB insertion Panda does not match the declared robot description")
        return self._robot

    def tasks(self):
        return [{"name": t, "instruction": U.spec(t, 0)["instruction"],
                 "attributes": [U.TASK_SET], "episode_length_s": U.LENGTH_S} for t in U.TASKS]

    def load(self, task):
        U.spec(task, 0)
        if task != self.task:
            self.close()
            self.task = task

    def reset(self, episode):
        from .usb_scene import TARGET_XY, UsbInsertion
        from robosuite.controllers.composite.composite_controller_factory import (
            load_composite_controller_config,
        )

        unit = U.spec(self.task, episode)
        layout = usb_layout.layout_for(unit["connector"], unit["seed"], target_xy=TARGET_XY)
        self._close_env()
        env = UsbInsertion(layout=layout, render=self.render,
                           controller_configs=load_composite_controller_config(
                               controller=str(self.controller_cfg)))
        self.robosuite_env = env
        try:
            env.reset()
            self._fingerprint = fingerprint_of(self)
        except BaseException:
            self._close_env()
            raise
        self.unit = unit

    def control_dt(self):
        return 1.0 / U.CONTROL_FREQ

    def horizon(self):
        return max(0, U.MAX_STEPS - self.sim_steps())

    def sim_steps(self):
        return int(self.robosuite_env.timestep)

    def observe(self):
        return frame_of(self, usb_layout.CAMERA, lambda env: ee_in_root(env, self._scratch))

    def apply(self, action):
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if a.shape != (8,) or not np.isfinite(a).all():
            raise ValueError("USB insertion requires seven finite joint targets and one gripper target")
        u = a.copy()
        u[-1] = 2 * np.clip(u[-1], 0, 1) - 1
        env_call(self.robosuite_env.step, u, skip_render_images=True)

    def success_checks(self):
        return "end"

    def success(self):
        ok = bool(self.robosuite_env._check_success())
        return ok, float(ok)

    def fingerprint(self):
        return self._fingerprint

    def provenance(self):
        import mujoco
        import robosuite

        return {"source": U.SOURCE, "connector": U.TASKS[self.task][0] if self.task else None,
                "official": False, "controller_cfg": str(self.controller_cfg),
                "mujoco_version": mujoco.__version__, "robosuite_version": robosuite.__version__,
                "description_sha256": ER.DESCRIPTION_SHA256, "embodiment": U.EMBODIMENT}

    def _close_env(self):
        env, self.robosuite_env = self.robosuite_env, None
        self.unit = self._fingerprint = None
        self._scratch.clear()
        if env is not None:
            env.close()

    def close(self):
        self.task = None
        self._close_env()


def make_adapter(*, task_set: str, cameras: str, seed: int | None):
    if task_set != U.TASK_SET:
        raise ValueError(f"{task_set!r} is not the USB insertion task set")
    os.environ.setdefault("MUJOCO_GL", "egl")
    return UsbAdapter()
