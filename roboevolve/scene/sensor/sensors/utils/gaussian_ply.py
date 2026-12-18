"""Standard and SuperSplat PLY decoding, ported from RoboEvolve's gaussian_scene.

Asset decoding is CPU-only. Observation values never pass through this loader.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from pathlib import Path
import numpy as np
_SUPERSPLAT_CHUNK_SIZE = 256
_SH_C0 = 0.28209479177387814

@dataclass(frozen=True)
class GaussianSplats:
    """Decoded SuperSplat-compressed 3D Gaussian parameters."""

    means: np.ndarray
    colors: np.ndarray
    opacities: np.ndarray
    quats: np.ndarray
    scales: np.ndarray
    sh_coefficients: np.ndarray | None
    sh_degree: int | None
    source_point_count: int


def _load_gaussian_ply(path: Path, *, max_points=-1, seed=0, include_sh=True):
    header, offset = _read_ply_header(path)
    if any(line.startswith("element chunk ") for line in header):
        return _load_supersplat_gaussians(path, max_points=max_points, seed=seed,
                                          include_sh=include_sh, preserve_dc=include_sh)
    if "format binary_little_endian 1.0" not in header:
        raise ValueError(f"Standard Gaussian PLY must be binary little endian: {path}")
    elements = _parse_ply_elements(header)
    if list(elements) != ["vertex"]:
        raise ValueError(f"Standard Gaussian PLY must contain only a vertex element: {path}")
    count, fields = elements["vertex"]
    dtype = _ply_dtype(fields)
    vertices = np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=(count,))
    selected = vertices[_sample_indices(count, max_points, seed)]
    def columns(prefix, n):
        return np.column_stack([selected[f"{prefix}{i}"] for i in range(n)]).astype(np.float32)
    means = np.column_stack([selected[k] for k in ("x", "y", "z")]).astype(np.float32)
    scales = np.exp(columns("scale_", 3))
    from scipy.special import expit
    opacities = expit(np.asarray(selected["opacity"], dtype=np.float32))
    quats = columns("rot_", 4)
    norms = np.linalg.norm(quats, axis=1, keepdims=True)
    if np.any(norms < 1e-8):
        raise ValueError("Zero-length Gaussian quaternion")
    quats /= norms
    dc = columns("f_dc_", 3)
    sh, degree = None, None
    if include_sh:
        rest_fields = [name for name in dtype.names if name.startswith("f_rest_")]
        n = len(rest_fields)
        degree = int(round(np.sqrt(n / 3 + 1) - 1))
        if n != 3 * ((degree+1)**2 - 1) or degree > 3:
            raise ValueError("Invalid Gaussian spherical harmonics layout")
        rest = columns("f_rest_", n).reshape(len(selected), 3, n//3).transpose(0, 2, 1) if n else np.empty((len(selected),0,3),np.float32)
        sh = np.concatenate([dc[:,None,:], rest], axis=1)
    colors = np.clip(.5 + 0.28209479177387814 * dc, 0, 1)
    return GaussianSplats(means=means, colors=colors, opacities=opacities, quats=quats,
                          scales=scales, sh_coefficients=sh, sh_degree=degree, source_point_count=count)


def _load_supersplat_gaussians(path: Path, max_points: int, seed: int | None, include_sh: bool,
                              preserve_dc: bool = False) -> GaussianSplats:
    header, data_offset = _read_ply_header(path)
    if "binary_little_endian" not in next((line for line in header if line.startswith("format ")), ""):
        raise ValueError(f"Unsupported 3DGS PLY format: {path}")

    elements = _parse_ply_elements(header)
    if tuple(elements) not in (("chunk", "vertex"), ("chunk", "vertex", "sh")):
        raise ValueError("Compressed PLY requires chunk, vertex, then optional sh elements")
    chunk_info = elements.get("chunk")
    vertex_info = elements.get("vertex")
    if not chunk_info or not vertex_info:
        raise ValueError(f"Compressed 3DGS PLY must contain chunk and vertex elements: {path}")

    chunk_count, chunk_properties = chunk_info
    vertex_count, vertex_properties = vertex_info
    chunk_dtype = _ply_dtype(chunk_properties)
    vertex_dtype = _ply_dtype(vertex_properties)
    required_chunk_fields = {
        "min_x",
        "min_y",
        "min_z",
        "max_x",
        "max_y",
        "max_z",
        "min_scale_x",
        "min_scale_y",
        "min_scale_z",
        "max_scale_x",
        "max_scale_y",
        "max_scale_z",
        "min_r",
        "min_g",
        "min_b",
        "max_r",
        "max_g",
        "max_b",
    }
    required_vertex_fields = {"packed_position", "packed_rotation", "packed_scale", "packed_color"}
    if not required_chunk_fields.issubset(chunk_dtype.names or ()) or not required_vertex_fields.issubset(vertex_dtype.names or ()):
        raise ValueError(f"Compressed 3DGS PLY is missing required SuperSplat fields: {path}")

    sample_indices = _sample_indices(vertex_count, max_points=max_points, seed=seed)
    if sample_indices.size == 0:
        raise ValueError(f"No Gaussian samples selected from {path}")

    sh_info = elements.get("sh")
    sh_dtype = _ply_dtype(sh_info[1]) if sh_info and include_sh else None

    with path.open("rb") as file:
        file.seek(data_offset)
        chunks = np.frombuffer(file.read(chunk_dtype.itemsize * chunk_count), dtype=chunk_dtype).copy()
        vertices = np.frombuffer(file.read(vertex_dtype.itemsize * vertex_count), dtype=vertex_dtype)
        packed_positions = vertices["packed_position"][sample_indices].copy()
        packed_rotations = vertices["packed_rotation"][sample_indices].copy()
        packed_scales = vertices["packed_scale"][sample_indices].copy()
        packed_colors = vertices["packed_color"][sample_indices].copy()
        sh_values = None
        if sh_dtype is not None and sh_info:
            sh_count = sh_info[0]
            sh_raw = np.frombuffer(file.read(sh_dtype.itemsize * sh_count), dtype=sh_dtype)
            if sh_count == vertex_count:
                sh_values = sh_raw[sample_indices].copy()

    points = _decode_supersplat_positions(packed_positions, sample_indices, vertex_count, chunks)
    colors, opacities, f_dc = _decode_supersplat_colors(packed_colors, sample_indices, vertex_count, chunks)
    quats = _decode_supersplat_rotations(packed_rotations)
    scales = _decode_supersplat_scales(packed_scales, sample_indices, vertex_count, chunks)
    sh_coefficients, sh_degree = _decode_supersplat_sh(sh_values, f_dc)
    if preserve_dc and include_sh and sh_coefficients is None:
        if sh_info:
            raise ValueError(f"Invalid compressed SH data in {path}")
        sh_coefficients, sh_degree = f_dc[:, None, :], 0
    return GaussianSplats(
        means=points.astype(np.float32, copy=False),
        colors=colors.astype(np.float32, copy=False),
        opacities=opacities.astype(np.float32, copy=False),
        quats=quats.astype(np.float32, copy=False),
        scales=scales.astype(np.float32, copy=False),
        sh_coefficients=sh_coefficients.astype(np.float32, copy=False) if sh_coefficients is not None else None,
        sh_degree=sh_degree,
        source_point_count=vertex_count,
    )


def _read_ply_header(path: Path) -> tuple[list[str], int]:
    header: list[str] = []
    with path.open("rb") as file:
        while True:
            line = file.readline()
            if not line:
                raise ValueError(f"PLY header has no end_header: {path}")
            text = line.decode("ascii", errors="ignore").strip()
            header.append(text)
            if text == "end_header":
                return header, file.tell()


def _parse_ply_elements(header: list[str]) -> dict[str, tuple[int, list[tuple[str, str]]]]:
    elements: dict[str, tuple[int, list[tuple[str, str]]]] = {}
    current_name: str | None = None
    for line in header:
        parts = line.split()
        if len(parts) >= 3 and parts[0] == "element":
            current_name = parts[1]
            elements[current_name] = (int(parts[2]), [])
            continue
        if len(parts) >= 3 and parts[0] == "property" and current_name:
            elements[current_name][1].append((parts[1], parts[2]))
    return elements


def _ply_dtype(properties: list[tuple[str, str]]) -> np.dtype:
    type_map = {
        "char": "i1",
        "uchar": "u1",
        "int8": "i1",
        "uint8": "u1",
        "short": "<i2",
        "ushort": "<u2",
        "int16": "<i2",
        "uint16": "<u2",
        "int": "<i4",
        "uint": "<u4",
        "int32": "<i4",
        "uint32": "<u4",
        "float": "<f4",
        "float32": "<f4",
        "double": "<f8",
        "float64": "<f8",
    }
    return np.dtype([(name, type_map[property_type]) for property_type, name in properties])


def _sample_indices(vertex_count: int, max_points: int, seed: int | None) -> np.ndarray:
    if max_points < 0:
        return np.arange(vertex_count, dtype=np.int64)
    if vertex_count <= max_points:
        return np.arange(vertex_count, dtype=np.int64)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(vertex_count, size=max_points, replace=False).astype(np.int64))


def _chunk_indices(sample_indices: np.ndarray, chunk_count: int) -> np.ndarray:
    return np.minimum(sample_indices // _SUPERSPLAT_CHUNK_SIZE, chunk_count - 1).astype(np.int64, copy=False)


def _unpack_111011(packed_values: np.ndarray) -> np.ndarray:
    packed = packed_values.astype(np.uint32, copy=False)
    values = np.column_stack(
        [
            (packed >> np.uint32(21)) & np.uint32(2047),
            (packed >> np.uint32(11)) & np.uint32(1023),
            packed & np.uint32(2047),
        ]
    ).astype(np.float32)
    values[:, 0] /= 2047.0
    values[:, 1] /= 1023.0
    values[:, 2] /= 2047.0
    return values


def _decode_supersplat_positions(packed_positions: np.ndarray, sample_indices: np.ndarray, vertex_count: int, chunks: np.ndarray) -> np.ndarray:
    chunk_count = len(chunks)
    chunk_indices = _chunk_indices(sample_indices, chunk_count)
    quantized = _unpack_111011(packed_positions)
    mins = np.column_stack([chunks["min_x"][chunk_indices], chunks["min_y"][chunk_indices], chunks["min_z"][chunk_indices]])
    maxs = np.column_stack([chunks["max_x"][chunk_indices], chunks["max_y"][chunk_indices], chunks["max_z"][chunk_indices]])
    return mins + quantized * (maxs - mins)


def _decode_supersplat_scales(packed_scales: np.ndarray, sample_indices: np.ndarray, vertex_count: int, chunks: np.ndarray) -> np.ndarray:
    chunk_indices = _chunk_indices(sample_indices, len(chunks))
    quantized = _unpack_111011(packed_scales)
    mins = np.column_stack(
        [chunks["min_scale_x"][chunk_indices], chunks["min_scale_y"][chunk_indices], chunks["min_scale_z"][chunk_indices]]
    )
    maxs = np.column_stack(
        [chunks["max_scale_x"][chunk_indices], chunks["max_scale_y"][chunk_indices], chunks["max_scale_z"][chunk_indices]]
    )
    log_scales = mins + quantized * (maxs - mins)
    return np.exp(np.clip(log_scales, -20.0, 20.0)).astype(np.float32, copy=False)


def _decode_supersplat_rotations(packed_rotations: np.ndarray) -> np.ndarray:
    packed = packed_rotations.astype(np.uint32, copy=False)
    which = (packed >> np.uint32(30)).astype(np.int64)
    norm = math.sqrt(2.0)
    a = (((packed >> np.uint32(20)) & np.uint32(1023)).astype(np.float32) / 1023.0 - 0.5) * norm
    b = (((packed >> np.uint32(10)) & np.uint32(1023)).astype(np.float32) / 1023.0 - 0.5) * norm
    c = ((packed & np.uint32(1023)).astype(np.float32) / 1023.0 - 0.5) * norm
    missing = np.sqrt(np.clip(1.0 - (a * a + b * b + c * c), 0.0, 1.0)).astype(np.float32)
    quats = np.empty((packed.shape[0], 4), dtype=np.float32)
    for dropped_component in range(4):
        mask = which == dropped_component
        if not np.any(mask):
            continue
        components = [a[mask], b[mask], c[mask]]
        components.insert(dropped_component, missing[mask])
        quats[mask] = np.column_stack(components)
    norms = np.linalg.norm(quats, axis=1, keepdims=True)
    return quats / np.maximum(norms, 1e-12)


def _decode_supersplat_colors(
    packed_colors: np.ndarray,
    sample_indices: np.ndarray,
    vertex_count: int,
    chunks: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    packed = packed_colors.astype(np.uint32, copy=False)
    quantized_rgb = np.column_stack(
        [
            (packed >> np.uint32(24)) & np.uint32(255),
            (packed >> np.uint32(16)) & np.uint32(255),
            (packed >> np.uint32(8)) & np.uint32(255),
        ]
    ).astype(np.float32)
    quantized_rgb /= 255.0
    opacities = (packed & np.uint32(255)).astype(np.float32) / 255.0
    chunk_indices = _chunk_indices(sample_indices, len(chunks))
    mins = np.column_stack([chunks["min_r"][chunk_indices], chunks["min_g"][chunk_indices], chunks["min_b"][chunk_indices]])
    maxs = np.column_stack([chunks["max_r"][chunk_indices], chunks["max_g"][chunk_indices], chunks["max_b"][chunk_indices]])
    raw_colors = mins + quantized_rgb * (maxs - mins)
    # SuperSplat's interpolated colors can lie outside [0, 1]. Restore DC
    # before clipping the preview RGB; do not retain a second RGB buffer.
    f_dc = (raw_colors - 0.5) / _SH_C0
    colors = np.clip(raw_colors, 0.0, 1.0, out=raw_colors)
    return colors, np.clip(opacities, 0.0, 1.0), f_dc.astype(np.float32, copy=False)


def _decode_supersplat_sh(sh_values: np.ndarray | None, f_dc: np.ndarray) -> tuple[np.ndarray | None, int | None]:
    if sh_values is None or sh_values.dtype.names is None:
        return None, None
    field_names = [name for name in sh_values.dtype.names if name.startswith("f_rest_")]
    if not field_names:
        return None, None
    field_names.sort(key=lambda name: int(name.split("_")[-1]))
    if len(field_names) % 3 != 0:
        return None, None

    rest_values = np.column_stack([sh_values[name] for name in field_names]).astype(np.float32)
    rest_values = np.where(rest_values == 0.0, 0.0, np.where(rest_values == 255.0, 1.0, (rest_values + 0.5) / 256.0))
    rest_values = (rest_values - 0.5) * 8.0
    rest_terms = len(field_names) // 3
    total_terms = rest_terms + 1
    sh_degree = int(round(math.sqrt(total_terms) - 1))
    if (sh_degree + 1) ** 2 != total_terms or sh_degree > 3:
        return None, None

    sh = np.zeros((f_dc.shape[0], total_terms, 3), dtype=np.float32)
    sh[:, 0, :] = f_dc.astype(np.float32, copy=False)
    sh[:, 1:, :] = rest_values.reshape(f_dc.shape[0], 3, rest_terms).transpose(0, 2, 1)
    return sh, sh_degree
