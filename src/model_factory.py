"""Dynamically instantiate models from config so adding a new algorithm
requires zero code changes -- just a config entry."""
import importlib


def build_model(algo_config: dict):
    module = importlib.import_module(algo_config["module"])
    cls = getattr(module, algo_config["class"])
    params = algo_config.get("params", {})
    return cls(**params)
