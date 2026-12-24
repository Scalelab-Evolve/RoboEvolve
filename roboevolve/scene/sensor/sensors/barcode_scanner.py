"""Read four-digit Code 39 labels from a camera and retain per-environment results."""

from collections import Counter
from dataclasses import dataclass, replace

import numpy as np
import torch

from roboevolve.utils.indexing import select_env_ids

from .base_sensor import SensorCfg
from .camera import look_at_offset


# Nine alternating bars and spaces per symbol, most significant bit first.
# A set bit marks a wide element. The asterisk delimits the payload.
_SYMBOLS = dict(
    zip(
        (0x034, 0x121, 0x061, 0x160, 0x031, 0x130, 0x070, 0x025, 0x124, 0x064, 0x094),
        "0123456789*",
    )
)
_LABEL_ANGLES = (0, 90, -15, 15, -30, 30, -45, 45, -60, 60, -75, 75)


def code39_widths(code: str) -> tuple[int, ...]:
    """Return alternating bar and space widths in narrow modules for one scanner payload."""
    if len(code) != 4 or not code.isascii() or not code.isdigit():
        raise ValueError("Expected four ASCII digits for the scanner")
    symbols = {symbol: mask for mask, symbol in _SYMBOLS.items()}
    widths = []
    for symbol in f"*{code}*":
        if widths:
            widths.append(1)  # Narrow inter-character space.
        widths.extend(3 if symbols[symbol] & (1 << bit) else 1 for bit in range(8, -1, -1))
    return tuple(widths)


def _read_line(dark):
    edges = np.flatnonzero(np.diff(np.r_[False, dark, False]))
    if not len(edges):
        return
    widths = np.diff(edges)
    for start in range(0, len(widths) - 8, 2):
        digits = []
        for off in range(start, len(widths) - 8, 10):
            group = widths[off : off + 9]
            ranked = np.sort(group)
            if ranked[6] < ranked[5] * 1.25:
                break
            mask = group >= ranked[6]
            symbol = _SYMBOLS.get(int(mask @ (1 << np.arange(8, -1, -1))))
            if off == start:
                if symbol != "*":
                    break
            elif symbol == "*":
                if digits:
                    return "".join(digits)
                break
            elif symbol is None:
                break
            else:
                digits.append(symbol)


def _scan_lines(dark):
    votes = Counter()
    for line in dark[::3]:
        for row in (line, line[::-1]):
            code = _read_line(row != 0)
            if code and len(code) == 4:
                votes[code] += 1
                if votes[code] >= 3:
                    return code
                break
    return None


def decode_date_label(rgb, *, angles=_LABEL_ANGLES):
    """Require three scan lines in a camera frame to agree on a four-digit code."""
    import cv2

    gray = cv2.cvtColor(np.asarray(rgb)[..., :3], cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    for angle in angles:
        frame = (
            gray
            if angle == 0
            else cv2.warpAffine(
                gray,
                cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1),
                (w, h),
                borderValue=255,
            )
        )
        _, dark = cv2.threshold(frame, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        code = _scan_lines(dark)
        if code is None:
            # A fold can put half the print in shadow. Retry the same rows
            # against a local mean without pooling votes across passes.
            dark = cv2.adaptiveThreshold(
                frame, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 5
            )
            code = _scan_lines(dark)
        if code is not None:
            return code
    return None


def _scanline_bounds(height, width):
    center = height // 2
    tolerance = max(4, height // 30)
    inset = width // 20
    return slice(center - tolerance, center + tolerance + 1), slice(
        inset, width - inset
    )


def decode_centered_barcode(rgb):
    """Read only the horizontal strip centered on the scanner's aiming line."""
    rows, columns = _scanline_bounds(*rgb.shape[:2])
    return decode_date_label(rgb[rows, columns], angles=(0,))


@dataclass(frozen=True)
class BarcodeScannerCfg:
    """Add current and last successful Code 39 readings to an RGB sensor."""

    # The camera and transient decoder state are implementation details.
    public_fields = ("result",)

    @property
    def output_fields(self):
        return ("raw_rgb", "current_code", "result")

    def camera(self, *, name, parent, prim_path, optical):
        """Mount a camera using a local optical transform whose +Z axis points out."""
        from isaaclab.sensors import CameraCfg
        from isaaclab.sim import PinholeCameraCfg

        optical = np.asarray(optical)
        ray = optical[:3, 2]
        eye = optical[:3, 3] + 0.003 * ray
        native = CameraCfg(
            prim_path=prim_path,
            width=320,
            height=240,
            update_period=0.0,
            update_latest_camera_pose=True,
            data_types=["rgb"],
            spawn=PinholeCameraCfg(
                focal_length=26.0,
                horizontal_aperture=14.0,
                vertical_aperture=10.5,
                clipping_range=(0.003, 1.0),
            ),
            offset=look_at_offset(eye, eye + ray),
        )
        return SensorCfg(
            name,
            parent=parent,
            prim_path=prim_path,
            requires_render=True,
            native_cfg=native,
            wrapper=self,
        )

    def prepare_native_cfg(self, native_cfg, *, world=None):
        if "rgb" not in native_cfg.data_types:
            raise ValueError("Barcode scanner requires an RGB camera")
        return native_cfg

    def bind(self, native, *, world=None):
        return BarcodeScanner(native, self)


class BarcodeScanner:
    """Decode each sampled frame once. Only the last successful reading persists."""

    # Decode and draw the reticle in data after native capture on the owner thread.
    prefetch_native_rgb = True

    def __init__(self, native, config):
        self.native = native
        self.cfg = replace(
            native.cfg, data_types=[*native.cfg.data_types, *config.output_fields]
        )
        self.num_instances = native.num_instances
        self._last_codes = [-1] * self.num_instances

    @property
    def data(self):
        frame = self.native.data
        raw = frame.output["rgb"]
        height, width = raw.shape[-3:-1]
        rows, columns = _scanline_bounds(height, width)
        bands = raw[:, rows, columns].detach().cpu().numpy()
        codes = []
        for env_id, band in enumerate(bands):
            code = decode_date_label(band, angles=(0,))
            codes.append(-1 if code is None else int(code))
            if code is not None:
                self._last_codes[env_id] = codes[-1]

        preview = raw.clone()
        center = height // 2
        preview[..., center : center + max(1, height // 240), columns, :3] = (
            raw.new_tensor((255, 45, 36))
        )
        output = {
            **frame.output,
            "rgb": preview,
            "raw_rgb": raw,
            "current_code": raw.new_tensor(codes, dtype=torch.int64),
            "result": raw.new_tensor(self._last_codes, dtype=torch.int64),
        }
        return replace(frame, output=output)

    def reset_envs(self, env_ids):
        for env in select_env_ids(env_ids, self.num_instances):
            self._last_codes[env] = -1

    def invalidate(self):
        # SensorManager owns the frame cache. A camera change preserves the last scan.
        pass

    def close(self):
        pass
