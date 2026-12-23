"""Lab 10 - your squad agents (squad_agents.py). Fill in the TODOs.

Every agent is a separate object. It sees only obs (its own senses) and inbox (messages
that reached it). It returns {"goto": [x, y], "shoot": enemy_id, "role": name, "send": [...]}.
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
        # TODO Activity 3a: store what I see now in self.known[enemy id], with "tick": tick.
        # TODO Activity 3b: for every message of type "sighting", keep the newer entry per enemy.
        # TODO Activity 3c: forget entries older than MEMORY ticks.
        pass

    def report(self, tick, obs):
        # TODO Activity 3d: return [] if I see nothing, else one "sighting" message:
        #   [{"type": "sighting", "enemies": [dict(e, tick=tick) for e in obs["visible"]]}]
        return []

    def focus(self):
        # TODO Task 1: return ONE enemy from self.known that every agent would also choose
        # (lowest hp, then id). Return None if nothing is known.
        return None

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
    def role(self, tick, obs, inbox):
        return FIXED[self.me]

    def stand_off(self, obs, target, wanted):
        """Given: a point at the wanted distance from the target, on my side of it."""
        dx, dy = obs["x"] - target["x"], obs["y"] - target["y"]
        d = math.hypot(dx, dy) or 1
        return (target["x"] + dx / d * wanted, target["y"] + dy / d * wanted)

    def flank_point(self, obs, target):
        # TODO Task 2a: two points 140 px from the target, at angle target["face"] +1.9 and -1.9
        # radians. Return the one nearer to me.
        return pos(target)

    def step(self, tick, obs, inbox):
        self.remember(tick, obs, inbox)
        send = self.report(tick, obs)
        role = self.role(tick, obs, inbox)
        send += getattr(self, "extra_messages", [])
        target = self.focus()
        if target is None:
            return {"goto": self.patrol(obs, lane=False), "role": role, "send": send}
        seen = target["id"] in {e["id"] for e in obs["visible"]}
        # TODO Task 2b: choose goal by role.
        #   spotter    -> stand_off(..., 225)   (outside enemy sight, marks targets)
        #   suppressor -> stand_off(..., 150)   (front line)
        #   flanker    -> flank_point(...) if closer than 260 px to the target, else stand_off(..., 150)
        goal = pos(target)
        if not seen:
            goal = pos(target)
        return {"goto": list(goal), "role": role, "shoot": self.shoot_choice(obs, target), "send": send}


# ----------------------------------------------------------------- 4. roles by auction (contract net)
class AuctionAgent(RoleAgent):
    def __init__(self, me, team, rng):
        super().__init__(me, team, rng)
        self.mates = {}                                  # teammate id -> last status heard
        self.current = FIXED[me]
        self.roster = {"a", "b", "c"}

    def role(self, tick, obs, inbox):
        for msg in inbox:
            if msg["type"] == "status":
                self.mates[msg["sender"]] = dict(msg, tick=tick)
        mine = {"type": "status", "x": obs["x"], "y": obs["y"], "hp": obs["hp"]}
        self.extra_messages = [mine]
        alive = {self.me: mine}
        alive.update({k: v for k, v in self.mates.items() if tick - v["tick"] <= SILENT})
        if tick <= SILENT:                               # not everyone has reported yet
            return self.current
        # TODO Task 3a: if nobody from self.roster is missing, keep self.current.
        # TODO Task 3b: otherwise set self.roster = set(alive) and hold an auction:
        #   suppressor = healthiest; spotter = least healthy of the rest; others flank.
        #   Break ties by id so that every agent computes the SAME result.
        return self.current


TEAMS = {"random": RandomAgent, "solo": SoloAgent, "comms": CommsAgent,
         "roles": RoleAgent, "auction": AuctionAgent}
