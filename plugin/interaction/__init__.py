"""Typed scene changes registered under the interaction namespace."""


def register(manager):
    manager.load_modules(("interaction.actor", "interaction.robot", "interaction.layout", "interaction.sync", "interaction.reset", "interaction.resample"))
