# Lab 11: LangGraph – A Branching Quest as a State Machine
# Complete solution for CGD-460L

import operator
import random
import re
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


class Quest(TypedDict):
    choice: str
    offer: int
    haggles: int
    hp: int
    wolf_hp: int
    gold: int
    outcome: str
    seed: int
    turn: int
    log: Annotated[list, operator.add]  # each node ADDS lines, never replaces them


def new_quest(choice="accept", seed=1):
    return {
        "choice": choice,
        "offer": 50,
        "haggles": 0,
        "hp": 42,
        "wolf_hp": 36,
        "gold": 0,
        "outcome": "",
        "seed": seed,
        "turn": 0,
        "log": [],
    }


def intro(state):
    return {"log": [f"Elder: Wolves raid our mill. {state['offer']} gold if you help."]}


def classify(text):
    """Return 'accept', 'haggle', 'refuse' or 'unclear' from the words in text.
    Fixed so that 'I will not help' is correctly classified as refuse.
    """
    t = text.lower().strip()
    # Strong refuse signals first (order matters)
    if any(w in t for w in ["no way", "refuse", "won't", "will not", "not help", "no,", "never"]):
        return "refuse"
    if any(w in t for w in ["more gold", "pay me more", "haggle", "higher", "raise", "give me"]):
        return "haggle"
    if any(w in t for w in ["yes", "accept", "i will help", "i'll help", "ok", "sure", "agreed"]):
        return "accept"
    # Number alone often means a demand for that amount of gold
    if re.search(r"\d+", t) and any(w in t for w in ["gold", "pay", "give"]):
        return "haggle"
    return "unclear"


def wanted_gold(text):
    number = re.search(r"\d+", text)
    return int(number.group()) if number else 80


def route_choice(state):
    """Conditional edge after intro / ask: decide accept / haggle / refuse."""
    decision = classify(state["choice"])
    if decision == "accept":
        return "fight"
    if decision == "haggle":
        return "haggle"
    if decision == "refuse":
        return "refused"
    # unclear falls through to refuse for safety in this quest
    return "refused"


def haggle(state):
    """Raise the offer by 15 each round. Track haggle count."""
    new_offer = state["offer"] + 15
    new_haggles = state["haggles"] + 1
    return {
        "offer": new_offer,
        "haggles": new_haggles,
        "log": [f"Elder: Fine, {new_offer} gold. (haggle #{new_haggles})"],
    }


def route_haggle(state):
    """After a haggle turn: keep haggling if under the wanted amount and < 3 requests,
    otherwise go to fight (accepted) or refused (third request)."""
    if state["haggles"] >= 3:
        return "refused"
    target = wanted_gold(state["choice"])
    if state["offer"] >= target:
        return "fight"
    return "haggle"  # loop


def fight(state):
    """One combat round. Seeded dice as specified."""
    turn = state["turn"] + 1
    rng = random.Random(state["seed"] * 1000 + turn)
    you_hit = rng.randint(3, 10)
    new_wolf = max(0, state["wolf_hp"] - you_hit)
    log_lines = [f"Round {turn}: You strike for {you_hit}. Wolf HP now {new_wolf}."]
    new_hp = state["hp"]
    if new_wolf > 0:
        wolf_hit = rng.randint(4, 12)
        new_hp = max(0, state["hp"] - wolf_hit)
        log_lines.append(f"Wolf bites for {wolf_hit}. Your HP now {new_hp}.")
    else:
        log_lines.append("Wolf falls!")
    return {
        "turn": turn,
        "wolf_hp": new_wolf,
        "hp": new_hp,
        "log": log_lines,
    }


def route_fight(state):
    """Loop on fight until someone has 0 HP."""
    if state["wolf_hp"] <= 0:
        return "reward"
    if state["hp"] <= 0:
        return "defeated"
    return "fight"


def reward(state):
    return {
        "gold": state["offer"],
        "outcome": "won",
        "log": [f"Victory! You receive {state['offer']} gold."],
    }


def defeated(state):
    return {
        "gold": 0,
        "outcome": "lost",
        "log": ["You fall. The wolf escapes. No gold."],
    }


def refused(state):
    return {
        "gold": 0,
        "outcome": "refused",
        "log": ["Elder: Very well. Find another hero."],
    }


def ask(state):
    """Human-in-the-loop node: pause and ask the player."""
    answer = interrupt("Do you accept, haggle or refuse?")
    return {"choice": answer, "log": [f"Player answered: {answer}"]}


def build_quest(checkpointer=None, with_ask=False):
    """Build the full quest graph.
    with_ask=True inserts an ask node after intro for Task 5.
    """
    g = StateGraph(Quest)
    g.add_node("intro", intro)
    g.add_node("haggle", haggle)
    g.add_node("fight", fight)
    g.add_node("reward", reward)
    g.add_node("defeated", defeated)
    g.add_node("refused", refused)

    if with_ask:
        g.add_node("ask", ask)
        g.add_edge(START, "intro")
        g.add_edge("intro", "ask")
        g.add_conditional_edges(
            "ask",
            route_choice,
            {"fight": "fight", "haggle": "haggle", "refused": "refused"},
        )
    else:
        g.add_edge(START, "intro")
        g.add_conditional_edges(
            "intro",
            route_choice,
            {"fight": "fight", "haggle": "haggle", "refused": "refused"},
        )

    g.add_conditional_edges(
        "haggle",
        route_haggle,
        {"haggle": "haggle", "fight": "fight", "refused": "refused"},
    )
    g.add_conditional_edges(
        "fight",
        route_fight,
        {"fight": "fight", "reward": "reward", "defeated": "defeated"},
    )
    g.add_edge("reward", END)
    g.add_edge("defeated", END)
    g.add_edge("refused", END)

    return g.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------------------
# Activity 1 – simple linear graph
# ---------------------------------------------------------------------------
class Hello(TypedDict):
    name: str
    log: Annotated[list, operator.add]


def greet(state):
    return {"log": [f"Guard: Halt, {state['name']}!"]}


def farewell(state):
    return {"log": ["Guard: You may pass."]}


def activity1():
    g = StateGraph(Hello)
    g.add_node("greet", greet)
    g.add_node("farewell", farewell)
    g.add_edge(START, "greet")
    g.add_edge("greet", "farewell")
    g.add_edge("farewell", END)
    return g.compile()


# ---------------------------------------------------------------------------
# Demo / verification runners
# ---------------------------------------------------------------------------
def run_activity2_and_task1():
    print("== Activity 2 / Task 1: three choices")
    app = build_quest()
    cases = [
        ("Yes, I will help", "won", 50, 0),
        ("Pay me more gold", "won", 80, 2),
        ("Give me 200 gold", "refused", 0, 3),
        ("No way", "refused", 0, 0),
    ]
    for text, exp_out, exp_gold, exp_hag in cases:
        state = new_quest(choice=text, seed=1)
        result = app.invoke(state)
        print(
            f"'{text}'   -> outcome={result['outcome']:<8} gold={result['gold']} haggles={result['haggles']}"
        )


def run_task2_path():
    print("\n== Task 2: path of a haggling player")
    app = build_quest()
    state = new_quest(choice="Pay me more gold", seed=1)
    # stream updates to collect node names
    path = []
    for update in app.stream(state, stream_mode="updates"):
        node = list(update.keys())[0]
        path.append(node)
    print(" -> ".join(path))


def run_task3_fights():
    print("\n== Task 3: 100 fights")
    app = build_quest()
    wins = losses = 0
    for s in range(1, 101):
        state = new_quest(choice="Yes, I will help", seed=s)
        result = app.invoke(state)
        if result["outcome"] == "won":
            wins += 1
        else:
            losses += 1
    print(f"won {wins} | lost {losses}")

    # recursion limit demo
    try:
        state = new_quest(choice="Yes, I will help", seed=1)
        app.invoke(state, {"recursion_limit": 3})
    except Exception as e:
        print(f"recursion limit 3 -> {type(e).__name__}")


def run_task4_checkpoint():
    print("\n== Task 4: checkpoint per player")
    saver = MemorySaver()
    app = build_quest(checkpointer=saver)
    cfg1 = {"configurable": {"thread_id": "player-1"}}
    state = new_quest(choice="Yes, I will help", seed=1)
    result = app.invoke(state, cfg1)
    # count checkpoints
    history = list(app.get_state_history(cfg1))
    print(f"player-1 outcome: {result['outcome']} | checkpoints: {len(history)}")

    cfg2 = {"configurable": {"thread_id": "player-2"}}
    snap = app.get_state(cfg2)
    print(f"player-2 state: {snap.values if snap.values else {}}")


def run_task5_interrupt():
    print("\n== Task 5: interrupt and resume")
    saver = MemorySaver()
    app = build_quest(checkpointer=saver, with_ask=True)
    cfg = {"configurable": {"thread_id": "hitl-1"}}
    state = new_quest(seed=1)  # choice will be set by interrupt
    # first invoke pauses at interrupt
    result = app.invoke(state, cfg)
    # when interrupted the result contains the interrupt payload
    # In recent langgraph the pause appears as an interrupt in the state
    snap = app.get_state(cfg)
    print(f"paused with question: Do you accept, haggle or refuse? | next node: {snap.next}")

    # resume
    result2 = app.invoke(Command(resume="yes"), cfg)
    print(f"after resume: {result2['outcome']} gold {result2['gold']}")


def run_task6_coverage():
    print("\n== Task 6: path coverage")
    app = build_quest()
    all_nodes = {"intro", "haggle", "fight", "reward", "defeated", "refused"}
    visited = set()
    # many inputs + seeds to hit every path
    inputs = [
        "Yes, I will help",
        "Pay me more gold",
        "Give me 200 gold",
        "No way",
        "I accept",
        "haggle for more",
        "refuse",
    ]
    for text in inputs:
        for seed in range(1, 30):
            state = new_quest(choice=text, seed=seed)
            for update in app.stream(state, stream_mode="updates"):
                visited.update(update.keys())
    missing = sorted(all_nodes - visited)
    print(f"nodes covered: {len(visited)} of {len(all_nodes)} | missing: {missing}")

    print("\n== Task 6: tricky sentences")
    tricky = [
        "I will not help",
        "I know, yes",
        "Maybe later",
    ]
    for text in tricky:
        decision = classify(text)
        print(f"'{text}'    -> {decision}")


def print_mermaid():
    print("\n== Graph diagram (Mermaid)")
    app = build_quest()
    print(app.get_graph().draw_mermaid())


if __name__ == "__main__":
    print("=== Activity 1 ===")
    print(activity1().invoke({"name": "Aria", "log": []})["log"])

    print("\n=== Activity 2 (intro only) ===")
    g = StateGraph(Quest)
    g.add_node("intro", intro)
    g.add_edge(START, "intro")
    g.add_edge("intro", END)
    app2 = g.compile()
    print(app2.invoke(new_quest())["log"])

    run_activity2_and_task1()
    run_task2_path()
    run_task3_fights()
    run_task4_checkpoint()
    run_task5_interrupt()
    run_task6_coverage()
    print_mermaid()
