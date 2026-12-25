"""Grouped implementations, one public skill.* namespace."""


def register(manager):
    manager.load_modules(tuple('skill.' + group for group in (
        'motion', 'gripper', 'pick_place', 'bimanual', 'articulation', 'contact', 'cloth', 'fluid', 'debug')))
