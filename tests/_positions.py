"""Shared helpers for tests that start from a recorded position (tests/data_gumbel.json)."""
import json, os

HERE = os.path.dirname(__file__)
COLOR = {"violet": 0, "indigo": 1, "blue": 2, "green": 3, "yellow": 4, "orange": 5, "red": 6}


def cid(colour, n):
    """Card id: (number - 1) * 7 + colour index."""
    return (int(n) - 1) * 7 + COLOR[colour]


def load(name="five_step"):
    return json.load(open(os.path.join(HERE, "data_gumbel.json")))[name]


def fgame(r7core, v):
    return r7core.FGame.from_view(v["hand"], v["my_pal"], v["opp_pal"], v["top"], v["canvas_cards"], v["piles_me"],
                                  v["piles_opp"], tuple(v["scores"]), v["opp_hand_n"], v["deck"], v["phase"], v["trig"],
                                  v["known_top"], 0, v["actions_on"])
