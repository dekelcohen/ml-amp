# Scene dimensions and randomization adapted from language-models-trajectory-generators
# sim_envs/genesis/usb.py (8c51d55, MIT); see usb_source_license.txt.
"""Simulator-independent USB insertion scene and evaluator."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, radians, sin

import numpy as np

LAPTOP = (0.416, 0.2824, 0.0244)
RISER = STAND_HEIGHT = 0.05
DISTRACTOR_DEPTH = 0.003
CAMERA = "usbview"
Q_HOME = (0., -.8, 0., -2.5, 0., 1.7, np.pi / 4)
FACES = {"left": (0, -1, 1, -0.0541), "right": (0, 1, 1, -0.0541),
         "back": (1, 1, 0, 0.10)}


@dataclass(frozen=True)
class Connector:
    label: str
    tip: tuple[float, float, float]
    housing: tuple[float, float, float]
    clearance: tuple[float, float]
    port_z: float
    seat: float
    mass: float

    @property
    def tip_end(self) -> float:
        return self.housing[0] / 2 + self.tip[0]


CONNECTORS = {
    "usb_a": Connector("USB-A", (.012, .012, .0045), (.025, .016, .008),
                       (.00025, .0003), .019, .010, .012),
    "usb_c": Connector("USB-C", (.0065, .0084, .0026), (.022, .012, .0065),
                       (.0002, .0002), .0125, .005, .008),
    "hdmi": Connector("HDMI", (.009, .014, .0045), (.030, .020, .010),
                      (.0003, .0003), .0125, .007, .020),
    "peg": Connector("square peg", (.020, .010, .010), (.030, .016, .016),
                     (.0004, .0004), .0122, .015, .020),
}


@dataclass(frozen=True)
class Port:
    connector: str
    offset: float
    target: bool

    @property
    def z(self) -> float:
        return RISER + CONNECTORS[self.connector].port_z


@dataclass(frozen=True)
class Layout:
    face: str
    heading: float
    laptop_xy: tuple[float, float]
    laptop_yaw: float
    plug_xy: tuple[float, float]
    plug_yaw: float
    target_xy: tuple[float, float]
    ports: tuple[Port, ...]

    @property
    def outward(self) -> tuple[float, float]:
        h = radians(self.heading)
        return cos(h), sin(h)


def layout_for(connector: str = "usb_a", seed: int | None = None, *,
               target_xy: tuple[float, float] = (0.092, 0.4959),
               face: str | None = None, heading: float | None = None,
               offset: float | None = None, distractor: str | None = None,
               plug_yaw: float | None = None) -> Layout:
    """Source layout in table coordinates; None seed selects the reference layout."""
    spec = CONNECTORS[connector]
    rng = None if seed is None else np.random.default_rng(seed)
    if face is None:
        face = "left" if rng is None else str(rng.choice(tuple(FACES)))
    k, sign, j, default_offset = FACES[face]
    half = LAPTOP[j] / 2
    if rng is None:
        sampled = (180.0, default_offset, "", 0.0)
    else:
        interval = (130., 172.) if rng.random() < .5 else (22., 60.)
        others = [name for name in CONNECTORS if name != connector]
        sampled = (float(rng.uniform(*interval)), float(rng.uniform(-half + .05, half - .05)),
                   str(rng.choice(others)) if rng.random() < .5 else "", float(rng.uniform(-60, 60)))
    heading, offset, distractor, plug_yaw = (
        default if value is None else value
        for value, default in zip((heading, offset, distractor, plug_yaw), sampled)
    )
    if distractor and (distractor not in CONNECTORS or distractor == connector):
        raise ValueError(f"invalid distractor {distractor!r} for {connector}")
    ports = [Port(connector, offset, True)]
    if distractor:
        gap = (spec.tip[1] + CONNECTORS[distractor].tip[1]) / 2 + .012
        ports.append(Port(distractor, offset + (gap if offset + gap + .02 < half else -gap), False))
    for port in ports:
        part = CONNECTORS[port.connector]
        if not abs(port.offset) + part.tip[1] / 2 + part.clearance[0] < half:
            raise ValueError(f"port {port.connector} at {port.offset} is outside the laptop face")
    normal = np.zeros(2)
    normal[k] = sign
    centre = normal * LAPTOP[k] / 2
    centre[j] = offset
    h = radians(heading)
    yaw = h - atan2(normal[1], normal[0])
    c, s = cos(yaw), sin(yaw)
    laptop_xy = np.asarray(target_xy) - np.array(((c, -s), (s, c))) @ centre
    stand_xy = np.asarray(target_xy) + .212 * np.array((cos(h), sin(h))) - (0., .0459)
    return Layout(face, heading, tuple(laptop_xy), yaw, tuple(stand_xy),
                  h - np.pi + radians(plug_yaw), target_xy, tuple(ports))


def seated(layout: Layout, table_z: float, plug_pos: np.ndarray, plug_axis: np.ndarray) -> bool:
    target = layout.ports[0]
    spec = CONNECTORS[target.connector]
    tip = np.asarray(plug_pos) + spec.tip_end * np.asarray(plug_axis)
    delta = tip - (*layout.target_xy, table_z + target.z)
    axis = np.array((*layout.outward, 0.)) * -1
    depth = float(delta @ axis)
    return depth > spec.seat and np.linalg.norm(delta - depth * axis) < .002
