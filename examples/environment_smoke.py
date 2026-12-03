"""Instantiate each supported game and inspect its initial state without models."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import realtimegym

for env_id in ("Snake-v2", "Freeway-v0", "Overcooked-v0"):
    env, seed, _ = realtimegym.make(env_id, seed=0, render=False)
    observation, done = env.reset()
    assert not done and "state" in observation
    print(f"{env_id}: actual seed {seed}, initial turn {observation['game_turn']}")
