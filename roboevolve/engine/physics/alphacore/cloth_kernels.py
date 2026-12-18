"""VeraFiber boundary conditions on its Ektro stream."""
import ektro as ek


@ek.kernel
def pin_positions(positions: ek.array[ek.vec3], indices: ek.array[ek.int64], targets: ek.array[ek.vec3]):
    row = ek.tid()
    positions[indices[row]] = targets[row]
