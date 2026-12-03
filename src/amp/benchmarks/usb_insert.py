"""AMP-owned Robosuite insertion corpus; not part of the CaP-X manifest."""

from .base import CorpusError, Unit

CORPUS = "usb-insert"
TASK_SET = "capgym_robosuite_usb"
EMBODIMENT = "amp_robosuite_panda_usb"
CONTROL_FREQ = 20
MAX_STEPS = 1200
TASKS = {
    "usb_insert": ("usb_a", "USB-A plug", "USB-A port"),
    "usb_c_insert": ("usb_c", "USB-C plug", "USB-C port"),
    "hdmi_insert": ("hdmi", "HDMI plug", "HDMI port"),
    "peg_insert": ("peg", "square peg", "square port"),
}
SOURCE = "language-models-trajectory-generators@8c51d55:sim_envs/genesis/usb.py"
LENGTH_S = MAX_STEPS / CONTROL_FREQ


def spec(task: str, episode: int) -> dict:
    if task not in TASKS or type(episode) is not int or episode < 0:
        raise CorpusError(f"invalid USB insertion task/episode: {task!r}/{episode!r}")
    connector, part, port = TASKS[task]
    return {"task": task, "task_set": TASK_SET, "episode": episode,
            "seed": episode if episode else None, "connector": connector,
            "source": SOURCE, "max_steps": MAX_STEPS, "episode_length_s": LENGTH_S,
            "instruction": f"Pick up the {part} from its stand and insert it into the "
                           f"laptop's {port}. Release it and retreat."}


def expand(episodes: int | None, tasks: tuple[str, ...] | None,
           layouts: tuple[int, ...] | None) -> list[Unit]:
    if tasks is not None and (not tasks or set(tasks) - TASKS.keys()):
        raise CorpusError(f"tasks for {CORPUS} must be selected from {', '.join(TASKS)}")
    if layouts is None:
        n = 1 if episodes is None else episodes
        if type(n) is not int or n < 1:
            raise CorpusError("--episodes must be >= 1")
        layouts = range(n)
    elif episodes is not None or not layouts or any(type(i) is not int or i < 0 for i in layouts):
        raise CorpusError("--layouts needs nonnegative episode ids and excludes --episodes")
    names = sorted(TASKS if tasks is None else set(tasks))
    return [Unit(task, i, TASK_SET, LENGTH_S) for task in names for i in sorted(set(layouts))]


def metadata(episodes, tasks, layouts) -> dict:
    units = expand(episodes, tasks, layouts)
    names = {u.task for u in units}
    out = {"name": CORPUS, "task_set": TASK_SET, "source": SOURCE, "official": False,
           "tasks": len(names), "all_tasks": names == TASKS.keys(),
           "episodes_per_task": len(units) // len(names)}
    if layouts is not None:
        out["layouts"] = sorted(set(layouts))
    return out
