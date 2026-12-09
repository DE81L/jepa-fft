"""``jepa.mind.quant``: the codecs row A32's bytes lever stores payload rows with (2026-09-28).

Each property is a function of the codec and is run on the codec, where it must hold, and on a
mutant with one thing broken, where it must not: a control that cannot fail is decoration
(`docs/plan/failure-points.md`, shape 1). Numpy only.
"""
from __future__ import annotations

import io

import numpy as np
import pytest

from jepa.mind import residence
from jepa.mind.quant import PAGE, F16Codec, SymIntCodec, codec_for

TINY16 = float(np.finfo(np.float16).tiny)


def rows_with_an_outlier_group(seed: int = 0, K: int = 2, d_lat: int = 512) -> np.ndarray:
    """``[3, K, d_lat]`` float16 rows of N(0, 1), each with one group of 128 a thousand times
    larger: the data a per-row scale would spend on its outlier."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((3, K, d_lat)).astype(np.float32)
    x[:, 0, 128:256] *= 1000.0
    return x.astype(np.float16)


def group_bound(x: np.ndarray, qmax: int, group: int = 128) -> np.ndarray:
    """What each value's error may be, from the data alone and not from anything the codec
    stored: half of the group's own step, max|x|/qmax rounded up to a float16 (at most one part
    in 2**10 more) and never below float16's smallest normal, plus float32 arithmetic's slack."""
    v = np.asarray(x, dtype=np.float32).reshape(x.shape[0], -1, group)
    step = np.maximum(np.abs(v).max(axis=2) / qmax * (1 + 2.0 ** -10), TINY16)
    return (step / 2 * (1 + 1e-6) + 1e-12)[..., None] * np.ones_like(v)


def error_within_half_a_step(codec: SymIntCodec, x: np.ndarray) -> bool:
    y = codec.decode(codec.encode(x), x.shape[1:])
    err = np.abs(np.asarray(x, dtype=np.float32) - y).reshape(x.shape[0], -1, codec.group)
    return bool((err <= group_bound(x, codec.qmax, codec.group)).all())


class FloorCodec(SymIntCodec):
    """Mutant: truncates toward minus infinity instead of rounding to nearest."""

    _round = staticmethod(np.floor)


class RowScaleCodec(SymIntCodec):
    """Mutant: one scale per row -- every group takes the row's largest magnitude."""

    def _group_maxabs(self, x):
        return np.broadcast_to(np.abs(x).max(axis=(1, 2))[:, None], x.shape[:2]).copy()


@pytest.mark.parametrize("bits", [8, 4])
def test_every_value_is_within_half_its_own_groups_step_and_the_mutants_are_not(bits):
    x = rows_with_an_outlier_group()
    assert error_within_half_a_step(SymIntCodec(bits), x)
    # Small and zero groups, values near float16's subnormals: still within the floored step.
    tiny = x.astype(np.float32) * 1e-6
    tiny[:, 1, :128] = 0
    assert error_within_half_a_step(SymIntCodec(bits), tiny.astype(np.float16))
    assert not error_within_half_a_step(FloorCodec(bits), x), "truncation must break the bound"
    assert not error_within_half_a_step(RowScaleCodec(bits), x), "one scale per row must break it on the outlier's row"


@pytest.mark.parametrize("bits", [8, 4])
def test_encoding_a_decoded_row_gives_back_the_same_bytes(bits):
    codec = SymIntCodec(bits)
    rng = np.random.default_rng(3)
    x = rows_with_an_outlier_group(1).astype(np.float32)
    x[0, 1, :128] = 0.0                                          # a zero group
    x[1, 1, :128] = rng.standard_normal(128) * 1e-7              # below float16's normals
    x[2, 1, :128] = rng.standard_normal(128) * 3e-5              # a floored scale
    x = x.astype(np.float16)
    once = codec.encode(x)
    again = codec.encode(codec.decode(once, x.shape[1:]))
    assert once.dtype == np.uint8 and once.tobytes() == again.tobytes()
    # A single row encodes to one stored row, the same bytes as its place in a batch.
    assert codec.encode(x[1]).tobytes() == once[1].tobytes() and once.shape == (3, codec.stored_shape(x.shape[1:])[0])


def test_int4_packs_element_j_low_and_j_plus_half_high_in_twos_complement():
    codec = SymIntCodec(4)
    q = np.tile(np.arange(-7, 8), 18)[:256].astype(np.float32)    # every code, two groups
    q[0], q[128] = 7, -7                                          # each group's scale is exactly 1
    x = q.reshape(1, 256).astype(np.float16)
    z = codec.encode(x)
    codes = z[:128]
    for g in range(2):
        grp = q[g * 128:(g + 1) * 128].astype(np.int64)
        for j in range(64):
            want = (grp[j] & 0xF) | ((grp[j + 64] & 0xF) << 4)
            assert codes[g * 64 + j] == want, (g, j)
    scales = z[128:132].view(np.float16)
    assert scales.tolist() == [1.0, 1.0]
    assert np.array_equal(codec.decode(z, (1, 256)), x.astype(np.float32))
    assert not z[132:].any(), "the padding is zeros"
    assert np.array_equal(codec.decode(np.zeros_like(z), (1, 256)), np.zeros((1, 256), np.float32))


def test_a_quantised_row_is_whole_pages_and_qwen3s_is_58():
    lat = (8, 57344)
    assert codec_for("int4").row_bytes(lat) == 237_568 == 58 * PAGE
    assert codec_for("int8").row_bytes(lat) == 466_944 and codec_for("int8").row_bytes(lat) % PAGE == 0
    assert codec_for("f16").row_bytes(lat) == 917_504
    assert codec_for("int4").payload_bytes(lat) == 229_376 + 7_168   # 458,752 values in 3,584 groups
    with pytest.raises(ValueError):
        codec_for("int4").stored_shape((3, 16))                   # 48 values do not split into groups of 128
    with pytest.raises(ValueError):
        codec_for("bf16")


def test_the_f16_codec_is_the_identity_and_keeps_numpys_own_header():
    codec = F16Codec()
    x = np.random.default_rng(5).standard_normal((3, 16)).astype(np.float16)
    assert codec.encode(x) is x or codec.encode(x).tobytes() == x.tobytes()
    z = codec.encode(x)
    assert codec.decode(z, x.shape) is z and codec.stored_shape((3, 16)) == (3, 16)

    def numpys_header(shape) -> bytes:
        buf = io.BytesIO()
        np.save(buf, np.zeros(shape, np.float16))
        return buf.getvalue()[:-int(np.prod(shape)) * 2]

    def keeps_numpys_header(c) -> bool:
        return residence.header_bytes((64, 3, 16), c) == numpys_header((64, 3, 16))

    assert keeps_numpys_header(codec) and residence.header_bytes((64, 3, 16)) == numpys_header((64, 3, 16))

    class PaddedF16(F16Codec):
        """Mutant: the quantised files' page-aligned header applied to f16."""

        header_align = PAGE

    assert not keeps_numpys_header(PaddedF16())


def test_a_quantised_header_is_one_page_that_numpy_reads(tmp_path):
    codec = codec_for("int4")
    shape = (5, codec.stored_shape((2, 512))[0])
    h = residence.header_bytes(shape, codec)
    assert len(h) == PAGE and h.endswith(b"\n")
    arr = residence.create_memmap(tmp_path / "q.npy", shape, codec)
    assert arr.offset == PAGE and arr.dtype == np.uint8 and arr.shape == shape
    arr[2] = 7
    arr.flush()
    del arr
    back = np.load(tmp_path / "q.npy", mmap_mode="r")
    assert back.shape == shape and back[2].tolist() == [7] * shape[1] and not back[1].any()
