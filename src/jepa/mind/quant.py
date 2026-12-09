"""How a store's payload rows are held in bytes (row A32, "the bytes lever", pre-registered
2026-09-28): ``f16`` as always, or ``int8`` / ``int4`` symmetric per-group quantisation.

The NVMe run measured the mmap tier's cold read at +9.0-10.0 ms a question against a 2.75 ms
line, and the cause was bytes: 6.25 rows of 917 KiB a question (`docs/plan/endgame.md`, row A32).
A ``Codec`` is what a `residence.Payload` stores instead of the float16 row it is handed, and what
it turns back into a row when one is fetched. It knows nothing about tiers: a tier moves stored
rows, a codec says what a stored row is.

* ``F16Codec`` is the identity: stored ``<f2 [K, d_lat]``, today's layout, header and bytes, and
  ``decode`` returns what it is given without a copy -- the default path does not move.
* ``SymIntCodec(bits in {8, 4}, group=128)``: one float16 scale per ``group`` consecutive values of
  a row. A row's ``d_lat`` is ``n_layers x 2 x n_kv x head_dim`` in that order
  (`reader._split_gist`), so at ``group == head_dim`` (128 on Qwen3) a group is one
  (slot, layer, K/V, kv-head) vector and an outlier head spends only its own scale. The codes are
  symmetric in ``[-qmax, qmax]`` (``qmax = 2**(bits-1) - 1``: 127, 7), rounded to nearest; int4
  packs two to a byte, **low nibble element j, high nibble element j + group/2** of the same group,
  two's complement, so an all-zero row decodes to zeros. A stored row is the codes, then the
  scales, then zero padding to a multiple of ``row_align`` (4096 B, one page), so on the mmap tier
  -- whose ``.npy`` header is padded to the same page for a quantised file only
  (`residence.header_bytes`) -- every row starts on a page and a row read is whole pages. At Qwen3's
  458,752 values (8 x 57,344) a row is 229,376 B of int4 codes + 7,168 B of scales, padded to
  237,568 B: 58 pages.

**The scale** is the group's largest magnitude over ``qmax``, rounded *up* to a float16 and never
below float16's smallest normal. Up, so that no code is clipped and every value is within half a
step of its reconstruction (``|x - decode| <= scale / 2``); never subnormal, so that
``encode(decode(encode(x)))`` is ``encode(x)`` byte for byte -- a decoded group's largest magnitude
is ``qmax * scale`` exactly, which rounds back to the same scale, whereas a subnormal scale's
coarse spacing can leave the largest code below ``qmax`` and move the scale on a second pass.
Consolidation copies stored bytes and never re-encodes (`memory.LatentMemory._sleep`), so the
round trip is a property and not something the memory leans on.

Numpy only.
"""
from __future__ import annotations

import numpy as np

PAYLOAD_DTYPES = ("f16", "int8", "int4")
F16 = np.dtype("<f2")
# One page: a quantised row is padded to it, and so is a quantised mmap file's header.
PAGE = 4096
_TINY16 = np.float16(np.finfo(np.float16).tiny)  # 6.1e-05, the smallest normal float16


class Codec:
    """What a stored row is. ``stored_shape(lat_shape)`` and ``stored_dtype`` shape the block a
    payload allocates (``[cap, *stored_shape]``); ``encode`` takes ``[..., K, d_lat]`` values to
    ``[..., *stored_shape]`` and ``decode`` takes them back. ``identity`` is True only where decode
    is a no-op, which is what lets the f16 path skip it entirely."""

    name = "codec"
    identity = False
    stored_dtype: np.dtype = F16
    # The .npy header of a memory-mapped file is padded to this (numpy's own is 64).
    header_align = 64

    def stored_shape(self, lat_shape) -> tuple[int, ...]:
        raise NotImplementedError

    def row_bytes(self, lat_shape) -> int:
        return int(np.prod(self.stored_shape(lat_shape), dtype=np.int64)) * self.stored_dtype.itemsize

    def encode(self, x) -> np.ndarray:
        raise NotImplementedError

    def decode(self, z, lat_shape) -> np.ndarray:
        raise NotImplementedError

    def describe(self) -> dict:
        return {"name": self.name}


class F16Codec(Codec):
    """Today's payload: the float16 row itself."""

    name = "f16"
    identity = True
    stored_dtype = F16

    def stored_shape(self, lat_shape) -> tuple[int, ...]:
        return tuple(int(s) for s in lat_shape)

    def encode(self, x) -> np.ndarray:
        # The cast an assignment into a float16 block makes; nothing more.
        return np.asarray(x, dtype=F16)

    def decode(self, z, lat_shape) -> np.ndarray:
        return z


class SymIntCodec(Codec):
    """Symmetric ``bits``-bit codes, one float16 scale per ``group`` values (module docstring)."""

    stored_dtype = np.dtype(np.uint8)
    header_align = PAGE
    # The two operations a test replaces with a mutant: the rounding, and the per-group maximum
    # the scale is taken from.
    _round = staticmethod(np.rint)

    def __init__(self, bits: int, group: int = 128, row_align: int = PAGE) -> None:
        if bits not in (8, 4):
            raise ValueError(f"bits is 8 or 4, got {bits}")
        if group < 2 or group % 2:
            raise ValueError(f"group must be even and at least 2, got {group}")
        self.bits, self.group, self.row_align = int(bits), int(group), int(row_align)
        self.qmax = 2 ** (self.bits - 1) - 1
        self.name = f"int{self.bits}"
        self.code_bytes_per_group = self.group * self.bits // 8

    # ----- layout ----------------------------------------------------------------------------

    def groups(self, lat_shape) -> int:
        n = int(np.prod(lat_shape, dtype=np.int64))
        if n % self.group:
            raise ValueError(f"a row of shape {tuple(lat_shape)} ({n} values) does not split into groups of {self.group}")
        return n // self.group

    def payload_bytes(self, lat_shape) -> int:
        """Codes and scales, before the padding."""
        g = self.groups(lat_shape)
        return g * self.code_bytes_per_group + 2 * g

    def stored_shape(self, lat_shape) -> tuple[int, ...]:
        raw = self.payload_bytes(lat_shape)
        return (-(-raw // self.row_align) * self.row_align,)

    def describe(self) -> dict:
        return {"name": self.name, "bits": self.bits, "group": self.group, "row_align": self.row_align,
                "scale": "float16, max|x|/qmax rounded up, at least float16's smallest normal",
                "int4_packing": "low nibble element j, high nibble element j + group/2, two's complement"}

    # ----- the scale -------------------------------------------------------------------------

    def _group_maxabs(self, x: np.ndarray) -> np.ndarray:
        """``[m, G, group] -> [m, G]``: each group's largest magnitude."""
        return np.abs(x).max(axis=2)

    def scales(self, x: np.ndarray) -> np.ndarray:
        """The float16 scale of each group of ``x`` (``[m, G, group]`` float32): max|x|/qmax,
        rounded up to a float16 and floored at the smallest normal (module docstring)."""
        want = self._group_maxabs(x) / np.float32(self.qmax)
        s = want.astype(F16)
        low = s.astype(np.float32) < want
        s[low] = np.nextafter(s[low], np.float16(np.inf))
        s = np.maximum(s, _TINY16)
        if not np.isfinite(s).all():
            raise ValueError("a group's scale overflows float16: the payload must be finite in float16")
        return s

    # ----- encode / decode -------------------------------------------------------------------

    def encode(self, x) -> np.ndarray:
        x = np.asarray(x)
        lat_shape = tuple(x.shape[-2:])
        lead = tuple(x.shape[:-2])
        G = self.groups(lat_shape)
        v = x.astype(np.float32).reshape(-1, G, self.group)
        s = self.scales(v)
        q = self._round(v / s.astype(np.float32)[..., None])
        q = np.clip(q, -self.qmax, self.qmax).astype(np.int8)
        m = v.shape[0]
        if self.bits == 8:
            codes = q.view(np.uint8).reshape(m, -1)
        else:
            half = self.group // 2
            u = q.view(np.uint8) & np.uint8(0x0F)
            codes = (u[..., :half] | (u[..., half:] << np.uint8(4))).astype(np.uint8).reshape(m, -1)
        out = np.zeros((m, self.stored_shape(lat_shape)[0]), dtype=np.uint8)
        nc = codes.shape[1]
        out[:, :nc] = codes
        out[:, nc:nc + 2 * G] = np.ascontiguousarray(s).view(np.uint8).reshape(m, 2 * G)
        return out.reshape(*lead, -1)

    def split(self, z, lat_shape) -> tuple[np.ndarray, np.ndarray]:
        """A stored row (or rows) as its int8 codes ``[m, G, group]`` and float16 scales ``[m, G]``."""
        z = np.asarray(z, dtype=np.uint8)
        G = self.groups(lat_shape)
        flat = z.reshape(-1, z.shape[-1])
        m, nc = flat.shape[0], G * self.code_bytes_per_group
        codes = np.ascontiguousarray(flat[:, :nc]).reshape(m, G, self.code_bytes_per_group)
        scales = np.ascontiguousarray(flat[:, nc:nc + 2 * G]).view(F16).reshape(m, G)
        if self.bits == 8:
            q = codes.view(np.int8)
        else:
            lo = (codes << np.uint8(4)).view(np.int8) >> 4    # the low nibble, sign-extended
            hi = codes.view(np.int8) >> 4                     # the high nibble, sign-extended
            q = np.concatenate([lo, hi], axis=2)
        return q, scales

    def decode(self, z, lat_shape) -> np.ndarray:
        """Stored bytes ``[..., row_bytes]`` to float32 ``[..., K, d_lat]``: what the reader reads
        (it takes float32 as it is, `reader.py`'s ``latent_ref``)."""
        z = np.asarray(z)
        lead = tuple(z.shape[:-1])
        q, s = self.split(z, lat_shape)
        out = q.astype(np.float32) * s.astype(np.float32)[..., None]
        return out.reshape(*lead, *tuple(int(d) for d in lat_shape))


def codec_for(name: str, *, group: int = 128) -> Codec:
    """The codec a ``payload_dtype`` names."""
    name = str(name)
    if name == "f16":
        return F16Codec()
    if name == "int8":
        return SymIntCodec(8, group=group)
    if name == "int4":
        return SymIntCodec(4, group=group)
    raise ValueError(f"payload_dtype is one of {PAYLOAD_DTYPES}, got {name!r}")


__all__ = ["Codec", "F16", "F16Codec", "PAGE", "PAYLOAD_DTYPES", "SymIntCodec", "codec_for"]
