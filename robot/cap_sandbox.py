"""Runs short programs written by the agent (code as policy), and keeps the ones that worked.

The language is a small part of Python: numbers, text, lists, if, for, while, and the functions in `commands`. There are
no imports, no attributes, no function definitions and no other names, so a program can do nothing but use the robot.
Limits on robot commands, on steps and on time stop a program that runs wild. Python 3.8.
"""
import ast
import math
import pathlib
import re
import sys
import time

import numpy as np

import cap_programs as cap

SAVED = pathlib.Path(__file__).resolve().parents[1] / "agent" / "programs"
NODES = (
    ast.Module, ast.Expr, ast.Assign, ast.AugAssign, ast.For, ast.While, ast.If, ast.Break, ast.Continue, ast.Pass,
    ast.Compare, ast.BoolOp, ast.BinOp, ast.UnaryOp, ast.IfExp, ast.Call, ast.keyword, ast.Name, ast.Load, ast.Store,
    ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Subscript, ast.Slice, ast.Index, ast.JoinedStr, ast.FormattedValue,
    ast.operator, ast.unaryop, ast.boolop, ast.cmpop,
)
HARMLESS = dict(range=range, len=len, abs=abs, min=min, max=max, round=round, sum=sum, sorted=sorted, enumerate=enumerate,
                zip=zip, float=float, int=int, str=str, sqrt=math.sqrt, sin=math.sin, cos=math.cos, atan2=math.atan2,
                pi=math.pi)


class Stop(Exception):
    pass


def _times(a, b):
    if not all(isinstance(v, (int, float)) and abs(v) < 1e12 for v in (a, b)):
        raise Stop("only moderate numbers can be multiplied")
    return a * b


def _power(a, b):
    if not all(isinstance(v, (int, float)) for v in (a, b)) or abs(a) > 1e6 or abs(b) > 6:
        raise Stop("only small powers of moderate numbers")
    return a ** b


class Careful(ast.NodeTransformer):
    """A single huge product could hang the robot: send products and powers through a check."""

    def visit_BinOp(self, n):
        self.generic_visit(n)
        name = {ast.Mult: "_times", ast.Pow: "_power"}.get(type(n.op))
        if not name:
            return n
        return ast.copy_location(ast.Call(ast.Name(name, ast.Load()), [n.left, n.right], []), n)

    def visit_AugAssign(self, n):
        self.generic_visit(n)
        if isinstance(n.op, (ast.Mult, ast.Pow)):
            raise Stop("line %d: write a = a * b instead" % n.lineno)
        return n


def check(code, names):
    """Refuse everything that is not in the small language, before anything runs."""
    tree = ast.parse(code)
    made = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    for n in ast.walk(tree):
        if not isinstance(n, NODES):
            raise Stop("line %d: %s is not allowed in a program" % (getattr(n, "lineno", 0), type(n).__name__))
        if isinstance(n, ast.Name) and (n.id.startswith("_") or n.id not in names and n.id not in made):
            raise Stop("line %d: unknown name %r; you can use: %s" % (n.lineno, n.id, ", ".join(sorted(names))))
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id in names:
            raise Stop("line %d: %r is a command, choose another name" % (n.lineno, n.id))
        if isinstance(n, ast.Call) and not isinstance(n.func, ast.Name):
            raise Stop("line %d: only commands can be called" % n.lineno)
    tree = ast.fix_missing_locations(Careful().visit(tree))
    return compile(tree, "program", "exec")


def commands(robot, said, budget):
    world = robot.world
    grip = {}

    def use(fn):
        def command(*args, **kwargs):
            budget["commands"] -= 1
            if budget["commands"] < 0:
                raise Stop("too many robot commands")
            return fn(*args, **kwargs)
        return command

    def found(name):
        answer = robot.locate(str(name))
        if "error" in answer:
            raise Stop("%s: %r; known: %s" % (answer["error"], name, ", ".join(answer.get("known_objects", []))))
        return answer

    def position(name):
        return [round(float(v), 3) for v in found(name)["position"]]

    def size(name):
        return [round(float(v), 3) for v in robot._on_sim(lambda: np.ptp(world.points(found(name)["name"]), axis=0))]

    def lean(name):
        return robot.lean_degrees(found(name)["name"])

    def is_on(name, place):
        spots = robot.scene()["objects"][found(name)["name"]]["on_or_in"]
        return any(s.startswith(found(place)["name"]) for s in spots)

    def hand():
        return [round(float(v), 3) for v in robot.status()["eef_position"]]

    def width():
        return robot.status()["gripper_width"]

    def holding():
        return world.empty_width <= width() < 0.07

    def move_to(x, y, z):
        target = np.array([x, y, z], dtype=float)
        if not np.all(np.isfinite(target)) or np.any(target < world.low) or np.any(target > world.high):
            raise Stop("move_to: %s is out of reach" % target.round(3).tolist())
        cap._go(robot, target, None, 0.006)
        return bool(np.linalg.norm(cap._eef(robot) - target) < 0.02)

    def move_by(dx=0.0, dy=0.0, dz=0.0):
        x, y, z = cap._eef(robot)
        return move_to(x + dx, y + dy, z + dz)

    def turn_hand(degrees):
        quat = robot._on_sim(lambda: world.turned(world.hand_quat(), math.radians(float(degrees))))
        cap._go(robot, cap._eef(robot), quat)

    def point_hand(direction):
        """down, or level towards forward, back, left or right"""
        ways = dict(forward=(1, 0, 0), back=(-1, 0, 0), left=(0, 1, 0), right=(0, -1, 0))
        if direction == "down":
            quat = world.start_quat
        elif direction in ways:
            quat = robot._on_sim(lambda: world.facing(np.array(ways[direction], dtype=float), True))[0]
        else:
            raise Stop("point_hand: use down, forward, back, left or right")
        cap._go(robot, cap._eef(robot), quat)

    def grasp(name):
        name = found(name)["name"]
        robot._on_sim(world.look)
        grip[name] = cap._grasp(robot, name)
        return True

    def put(name, x, y, z):
        name = found(name)["name"]
        if name not in grip:
            raise Stop("put: grasp it first")
        cap._put(robot, name, grip.pop(name), float(x), float(y), float(z))
        return True

    def close_gripper():
        return robot.set_gripper(True)["gripper_width"]

    def open_gripper():
        robot.set_gripper(False)

    def look():
        robot._on_sim(world.look)

    def say(*parts):
        said.append(" ".join(str(p) for p in parts)[:300])

    def fail(reason="gave up"):
        raise Stop(str(reason))

    robot_commands = dict(
        position=position, size=size, lean=lean, is_on=is_on, hand=hand, width=width, holding=holding, move_to=move_to,
        move_by=move_by, turn_hand=turn_hand, point_hand=point_hand, grasp=grasp, put=put, close_gripper=close_gripper,
        open_gripper=open_gripper, look=look, home=lambda: robot.home() and None)
    out = {k: use(f) for k, f in robot_commands.items()}
    out.update(say=say, fail=fail, table=float(robot._on_sim(world.table_height)), high=float(world.start_position[2]))
    return out


def run(robot, code, thing="", target="", save_as="", purpose=""):
    if len(code) > 6000:
        return dict(ok=False, result="the program is too long")
    said, budget = [], dict(commands=80, lines=20000)
    robot._on_sim(robot.world.look)
    names = dict(HARMLESS, thing=thing, target=target, **commands(robot, said, budget))
    try:
        program = check(code, set(names))
    except (Stop, SyntaxError) as e:
        return dict(ok=False, result="not run: %s" % e)
    end = time.time() + 120

    def watch(frame, event, arg):
        if frame.f_code.co_filename == "program":
            budget["lines"] -= 1
            if budget["lines"] < 0 or time.time() > end:
                raise Stop("the program ran too long")
        return watch

    ok, result, line = True, "the program finished", None
    sys.settrace(watch)
    try:
        exec(program, {"__builtins__": {}, "_times": _times, "_power": _power, **names})
    except (Stop, cap.Failed) as e:
        ok, result = False, str(e)
    except Exception as e:
        tb = e.__traceback__
        while tb:
            line = tb.tb_lineno if tb.tb_frame.f_code.co_filename == "program" else line
            tb = tb.tb_next
        ok, result = False, "line %s: %s: %s" % (line, type(e).__name__, e)
    finally:
        sys.settrace(None)
    report = robot.status()
    out = dict(ok=ok, result=result, said=said, eef_position=report["eef_position"], gripper_width=report["gripper_width"],
               sim_time=report["sim_time"])
    if save_as and ok:
        name = re.sub(r"[^a-z0-9_]", "_", save_as.lower())[:40]
        SAVED.mkdir(parents=True, exist_ok=True)
        (SAVED / (name + ".py")).write_text("# %s\n%s\n" % (" ".join(purpose.split())[:200] or name, code.strip()))
        out["saved_as"] = name
    return out


def saved():
    return {p.stem: p.read_text().split("\n", 1)[0].lstrip("# ") for p in sorted(SAVED.glob("*.py"))}


def run_saved(robot, name, thing="", target=""):
    path = SAVED / (re.sub(r"[^a-z0-9_]", "_", name.lower()) + ".py")
    if not path.exists():
        return dict(ok=False, result="no such program", programs=saved())
    return run(robot, path.read_text(), thing, target)
