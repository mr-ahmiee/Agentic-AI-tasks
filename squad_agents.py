"""Lab 10 - squad agents.

Every agent sees only obs (its own senses) and inbox (messages that reached it).
It returns {"goto": [x, y], "shoot": enemy_id, "role": name, "send": [...]}.
"""
import math

PATROL = [(300, 300), (480, 300), (640, 150), (640, 450), (480, 300), (120, 300)]
LANE = {"a": 140, "b": 300, "c": 460}
MEMORY = 25          # ticks a sighting stays believable
SILENT = 6           # ticks without a status message before a teammate is presumed dead


def distance(p, q):
    return math.hypot(p[0] - q[0], p[1] - q[1])


def pos(thing):
    return (thing["x"], thing["y"])


def nearest(obs, enemies):
    return min(enemies, key=lambda e: distance(pos(obs), pos(e)), default=None)


# ----------------------------------------------------------------- 0. random
class RandomAgent:
    def __init__(self, me, team, rng):
        self.me, self.team, self.rng = me, team, rng
        self.goal = (400, 300)

    def step(self, tick, obs, inbox):
        if tick % 30 == 0:
            self.goal = (self.rng.uniform(40, 760), self.rng.uniform(40, 560))
        target = nearest(obs, obs["visible"])
        return {"goto": list(self.goal), "shoot": target and target["id"]}


# ----------------------------------------------------------------- 1. independent reactive agents
class SoloAgent:
    def __init__(self, me, team, rng):
        self.me, self.team, self.rng = me, team, rng
        self.waypoint = 0

    def patrol(self, obs, lane=True):
        x, y = PATROL[self.waypoint % len(PATROL)]
        if lane:
            y = LANE[self.me]
        if distance(pos(obs), (x, y)) < 40:
            self.waypoint += 1
        return [x, y]

    def step(self, tick, obs, inbox):
        target = nearest(obs, obs["visible"])
        if target is None:
            return {"goto": self.patrol(obs)}
        goal = pos(target) if distance(pos(obs), pos(target)) > 150 else pos(obs)
        return {"goto": list(goal), "shoot": target["id"]}


# ----------------------------------------------------------------- 2. shared sightings + focus fire
class CommsAgent(SoloAgent):
    def __init__(self, me, team, rng):
        super().__init__(me, team, rng)
        self.known = {}                                  # enemy id -> sighting

    def remember(self, tick, obs, inbox):
        for enemy in obs["visible"]:
            self.known[enemy["id"]] = dict(enemy, tick=tick)
        for msg in inbox:
            if msg["type"] == "sighting":
                for enemy in msg["enemies"]:
                    old = self.known.get(enemy["id"])
                    if old is None or enemy["tick"] > old["tick"]:
                        self.known[enemy["id"]] = enemy
        self.known = {k: v for k, v in self.known.items() if tick - v["tick"] <= MEMORY}

    def report(self, tick, obs):
        if not obs["visible"]:
            return []
        return [{"type": "sighting", "enemies": [dict(e, tick=tick) for e in obs["visible"]]}]

    def focus(self):
        # Same rule on every agent: lowest hp, then id, so the squad picks one enemy.
        if not self.known:
            return None
        return min(self.known.values(), key=lambda e: (e["hp"], e["id"]))

    def shoot_choice(self, obs, target):
        seen = {e["id"] for e in obs["visible"]}
        if target and target["id"] in seen:
            return target["id"]
        other = nearest(obs, obs["visible"])
        return other and other["id"]

    def step(self, tick, obs, inbox):
        self.remember(tick, obs, inbox)
        target = self.focus()
        send = self.report(tick, obs)
        if target is None:
            return {"goto": self.patrol(obs, lane=False), "send": send}
        in_range = target["id"] in {e["id"] for e in obs["visible"]} and distance(pos(obs), pos(target)) < 160
        goal = pos(obs) if in_range else pos(target)
        return {"goto": list(goal), "shoot": self.shoot_choice(obs, target), "send": send}


# ----------------------------------------------------------------- 3. fixed roles
FIXED = {"a": "spotter", "b": "suppressor", "c": "flanker"}


class RoleAgent(CommsAgent):
    spotter_dist = 225
    suppressor_dist = 150
    flank_close = 260
    role_of = FIXED

    def role(self, tick, obs, inbox):
        return self.role_of[self.me]

    def stand_off(self, obs, target, wanted):
        """A point at the wanted distance from the target, on my side of it."""
        dx, dy = obs["x"] - target["x"], obs["y"] - target["y"]
        d = math.hypot(dx, dy) or 1
        return (target["x"] + dx / d * wanted, target["y"] + dy / d * wanted)

    def flank_point(self, obs, target):
        # Two points 140 px off the enemy's facing, about 110 degrees left and right.
        points = []
        for turn in (1.9, -1.9):
            points.append((
                target["x"] + math.cos(target["face"] + turn) * 140,
                target["y"] + math.sin(target["face"] + turn) * 140,
            ))
        return min(points, key=lambda p: distance(pos(obs), p))

    def step(self, tick, obs, inbox):
        self.remember(tick, obs, inbox)
        send = self.report(tick, obs)
        role = self.role(tick, obs, inbox)
        send += getattr(self, "extra_messages", [])
        target = self.focus()
        if target is None:
            return {"goto": self.patrol(obs, lane=False), "role": role, "send": send}
        seen = target["id"] in {e["id"] for e in obs["visible"]}
        if role == "spotter":
            goal = self.stand_off(obs, target, self.spotter_dist)
        elif role == "suppressor":
            goal = self.stand_off(obs, target, self.suppressor_dist)
        elif distance(pos(obs), pos(target)) < self.flank_close:
            goal = self.flank_point(obs, target)
        else:
            goal = self.stand_off(obs, target, self.suppressor_dist)
        if not seen:
            goal = pos(target)
        return {"goto": list(goal), "role": role, "shoot": self.shoot_choice(obs, target), "send": send}


class CloserSpotter(RoleAgent):
    """Task 2 experiment: spotter stands at 180 instead of 225."""
    spotter_dist = 180


class TwoSuppressors(RoleAgent):
    """Task 2 experiment: agent c is a second suppressor, not a flanker."""
    role_of = {"a": "spotter", "b": "suppressor", "c": "suppressor"}


# ----------------------------------------------------------------- 4. roles by auction (contract net)
class AuctionAgent(RoleAgent):
    dead_after = SILENT

    def __init__(self, me, team, rng):
        super().__init__(me, team, rng)
        self.mates = {}                                  # teammate id -> last status heard
        self.current = FIXED[self.me]
        self.roster = {"a", "b", "c"}

    def role(self, tick, obs, inbox):
        for msg in inbox:
            if msg["type"] == "status":
                self.mates[msg["sender"]] = dict(msg, tick=tick)
        mine = {"type": "status", "x": obs["x"], "y": obs["y"], "hp": obs["hp"]}
        self.extra_messages = [mine]
        alive = {self.me: mine}
        alive.update({k: v for k, v in self.mates.items() if tick - v["tick"] <= self.dead_after})
        if tick <= self.dead_after:                      # not everyone has reported yet
            return self.current
        if set(alive) >= self.roster:                    # nobody from the roster is missing
            return self.current
        self.roster = set(alive)
        free = sorted(alive)
        award = {}
        winner = max(free, key=lambda k: (alive[k]["hp"], k))
        award[winner] = "suppressor"
        free.remove(winner)
        if free:
            winner = min(free, key=lambda k: (alive[k]["hp"], k))
            award[winner] = "spotter"
            free.remove(winner)
        for k in free:
            award[k] = "flanker"
        self.current = award[self.me]
        return self.current


class RobustAuction(AuctionAgent):
    """Task 4: wait 12 silent ticks before calling a teammate dead, not 6."""
    dead_after = 12


# ----------------------------------------------------------------- 5. my own squad
class MyAgent(AuctionAgent):
    """Same auction, but a hurt agent backs off and we do not walk onto a stale sighting."""

    def step(self, tick, obs, inbox):
        self.remember(tick, obs, inbox)
        send = self.report(tick, obs)
        role = self.role(tick, obs, inbox)
        send += getattr(self, "extra_messages", [])
        target = self.focus()
        if target is None:
            return {"goto": self.patrol(obs, lane=False), "role": role, "send": send}
        seen = target["id"] in {e["id"] for e in obs["visible"]}
        hurt = obs["hp"] < 40
        if hurt:
            goal = self.stand_off(obs, target, 280)
        elif role == "spotter":
            goal = self.stand_off(obs, target, 240)
        elif role == "suppressor":
            goal = self.stand_off(obs, target, 150)
        elif distance(pos(obs), pos(target)) < 260:
            goal = self.flank_point(obs, target)
        else:
            goal = self.stand_off(obs, target, 150)
        if not seen:
            # Last known spot, but stop short so we do not run into the fog.
            goal = self.stand_off(obs, target, 170)
        return {"goto": list(goal), "role": role, "shoot": self.shoot_choice(obs, target), "send": send}


TEAMS = {
    "random": RandomAgent,
    "solo": SoloAgent,
    "comms": CommsAgent,
    "roles": RoleAgent,
    "auction": AuctionAgent,
    "roles180": CloserSpotter,
    "twosup": TwoSuppressors,
    "robust": RobustAuction,
    "mine": MyAgent,
}
