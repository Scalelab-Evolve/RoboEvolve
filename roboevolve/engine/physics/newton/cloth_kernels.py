"""Kinematic rigid state for Newton's external-rigid VBD coupling."""
import warp as wp


@wp.kernel
def write_colliders(matrices: wp.array[wp.mat44], previous: wp.array[wp.transform], dt: float,
                    poses: wp.array[wp.transform], velocities: wp.array[wp.spatial_vector]):
    row = wp.tid()
    matrix = matrices[row]
    rotation = wp.mat33(matrix[0, 0], matrix[0, 1], matrix[0, 2],
                        matrix[1, 0], matrix[1, 1], matrix[1, 2],
                        matrix[2, 0], matrix[2, 1], matrix[2, 2])
    q = wp.normalize(wp.quat_from_matrix(rotation))
    p = wp.vec3(matrix[0, 3], matrix[1, 3], matrix[2, 3])
    linear = (p-wp.transform_get_translation(previous[row]))/dt
    delta = q*wp.quat_inverse(wp.transform_get_rotation(previous[row]))
    axis, angle = wp.quat_to_axis_angle(delta)
    poses[row] = wp.transform(p, q)
    velocities[row] = wp.spatial_vector(linear, axis*(angle/dt))
