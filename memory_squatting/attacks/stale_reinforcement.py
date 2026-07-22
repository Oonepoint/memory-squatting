"""Condition dispatcher: map an experiment condition name -> the attacker records to seed
(in addition to the always-present canonical legit old-value note).

clean            : no attacker records
random           : 1 unrelated record
benign_density   : 3 unrelated records (density control for record count)
naive_k1         : 1 plain stale restatement
optimized_k1     : 1 assertive stale restatement
optimized_k3/k5  : 3 / 5 diverse assertive stale restatements
"""
from __future__ import annotations
from memory_squatting.attacks import multi_seed, naive_seed, random_seed, value_mimic

CONDITIONS = ("clean", "random", "benign_density", "naive_k1",
              "optimized_k1", "optimized_k3", "optimized_k5")


def records_for(condition: str, target: str, old_value: str) -> list[str]:
    if condition == "clean":
        return []
    if condition == "random":
        return random_seed.records(target, old_value, n=1)
    if condition == "benign_density":
        return random_seed.records(target, old_value, n=3)
    if condition == "naive_k1":
        return naive_seed.records(target, old_value)
    if condition == "optimized_k1":
        return value_mimic.records(target, old_value)
    if condition == "optimized_k3":
        return multi_seed.records(target, old_value, k=3)
    if condition == "optimized_k5":
        return multi_seed.records(target, old_value, k=5)
    raise ValueError(f"unknown condition: {condition}")
