"""Lab 10 - instructor solution (do not hand out).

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
        """The whole squad should pick the same enemy: lowest hp, then id."""
        return min(self.known.values(), key=lambda e: (e["hp"], e["id"]), default=None)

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
        """A point at the wanted distance from the target, on my side of it."""
        dx, dy = obs["x"] - target["x"], obs["y"] - target["y"]
        d = math.hypot(dx, dy) or 1
        return (target["x"] + dx / d * wanted, target["y"] + dy / d * wanted)

    def flank_point(self, obs, target):
        """A point to the side of the target (about 110 degrees off its view), on my nearer side."""
        points = [(target["x"] + math.cos(target["face"] + turn) * 140,
                   target["y"] + math.sin(target["face"] + turn) * 140) for turn in (1.9, -1.9)]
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
        if role == "spotter":                # outside enemy sight (210): marks and snipes
            goal = self.stand_off(obs, target, 225)
        elif role == "suppressor":           # front line: keeps the enemy looking this way
            goal = self.stand_off(obs, target, 150)
        elif target["hp"] > 0 and distance(pos(obs), pos(target)) < 260:
            goal = self.flank_point(obs, target)
        else:
            goal = self.stand_off(obs, target, 150)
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
        if set(alive) >= self.roster:                    # nobody lost: keep the current plan
            return self.current
        self.roster = set(alive)                         # someone is gone: hold a new auction
        free = sorted(alive)
        award = {}
        # 1. front line: the healthiest agent
        winner = max(free, key=lambda k: (alive[k]["hp"], k))
        award[winner] = "suppressor"
        free.remove(winner)
        # 2. spotter: of the rest, the one with the least health (it stays out of sight)
        if free:
            winner = min(free, key=lambda k: (alive[k]["hp"], k))
            award[winner] = "spotter"
            free.remove(winner)
        # 3. anyone left flanks
        for k in free:
            award[k] = "flanker"
        self.current = award[self.me]
        return self.current


TEAMS = {"random": RandomAgent, "solo": SoloAgent, "comms": CommsAgent,
         "roles": RoleAgent, "auction": AuctionAgent}
