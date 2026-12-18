"""Press/release and repeated displacement/orientation strokes."""
from .common import skill, register_tools


@skill(signals=('depth',), positional=('actor',))
def press(ctx, actor, *, depth, contact_point_id=0, hover=.1, approach=None, on_contact=None):
    if approach is None:
        yield from ctx.run('grasp_actor', actor=actor, pre_grasp_dis=hover, grasp_dis=hover,
                           contact_point_id=contact_point_id)
    else:
        yield from ctx.command(approach)
    depth = ctx.signal(depth, name='depth')
    yield from ctx.run('move_by_displacement', z=-depth)
    if on_contact is not None:
        on_contact()
    yield from ctx.run('move_by_displacement', z=depth)
    if on_contact is not None:
        on_contact()
    return True


@skill(signals=('rest_quat', 'strokes.*.*'))
def oscillate(ctx, *, strokes, cycles, rest_quat=None):
    if type(cycles) is not int or cycles < 0:
        raise ValueError('cycles must be a nonnegative integer')
    for _ in range(cycles):
        for z, quat in strokes:
            yield from ctx.run('move_by_displacement', z=z, quat=quat)
    if rest_quat is not None:
        yield from ctx.run('move_by_displacement', quat=rest_quat)
    return True


def register(manager):
    register_tools(manager, (press, oscillate), dependencies=('skill.pick_place',))
