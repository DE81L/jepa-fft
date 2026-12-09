"""Where a store's payload lives (row A32): ``ram``, ``pinned``, ``mmap`` or ``auto``.

The memory's read path has one boundary. ``LatentMemory.recall`` copies the hit rows out of a
store's ``[rows, K, d_lat]`` float16 payload (`memory.py`), the keys stay a resident ``[n, 384]``
float32 matrix matched on the CPU, and the reader lifts only the hit rows to the GPU
(`reader.py`, ``torch.stack(given).to(self.device)``). So the payload can live somewhere other
than a numpy array in RAM without any other line noticing, and that is what this module is: one
``Payload`` per store, allocated, grown, read and compacted through a fixed interface, in one of

* ``ram`` -- today's ``np.zeros`` block; the default, and the floor every other tier is measured
  against, because a tier that reads faster than RAM is a measurement error;
* ``pinned`` -- the same block in page-locked host memory, which only torch can allocate
  (``pinned_allocator``). Neither this module nor `memory.py` imports torch: the allocator is a
  callable the caller constructs, and a numpy stand-in serves the tests. A fetch gathers its
  rows into a reused page-locked staging buffer and returns the caller's own copy of it
  (``PinnedPayload``: the contract, and why it stopped allocating a pinned copy per row);
* ``mmap`` -- a ``.npy`` file opened with ``np.lib.format.open_memmap`` and grown **in place**
  by rewriting its header and extending the file (``grow_memmap``), so a store larger than RAM
  is a file the kernel pages in on demand. A saved memory keeps it as a sidecar beside the
  ``.npz``, whose members cannot be mapped. A recall's rows are advised together before any is
  copied (``MmapPayload.advise``), so their page-ins are in flight at once and not one fault at a
  time;
* ``auto`` -- `join.py`'s ladder without the GPU rung: ``ram`` while the payload fits
  ``AUTO_RAM_FRACTION`` of the RAM available, ``mmap`` once a growth would take it past that,
  and never back.

**What a row is in bytes** is the payload's ``codec`` (`quant`, row A32's bytes lever,
2026-09-28): ``f16`` -- the default, today's block, header and bytes unchanged -- or ``int8`` /
``int4`` per-group quantised rows padded to whole pages. A payload stores what the codec encodes
and every read (``fetch``, ``fetch_many``) returns the codec's decode of it (float32 when
quantised, the float16 row itself otherwise); ``bytes_fetched`` counts the *stored* bytes, the ones
a tier actually moves. ``fetch_stored`` and ``write_stored`` move the stored bytes as they are,
which is how consolidation copies a row from one store to the other without quantising it twice.

Every tier returns the same bytes for the same row. `scripts/bench_residence.py` asserts that
question by question with ``recall_fingerprint`` and ``first_difference`` below, and the mutant
it is shown to trip on is ``NeighbourRowPayload``, a backing that fetches the row beside the one
asked for -- a control that cannot fail is decoration (`docs/plan/failure-points.md`, shape 1).

Numpy and the standard library only, at import and at every tier but ``pinned``, where the
caller asked for something only a CUDA runtime can give.
"""
from __future__ import annotations

import hashlib
import io
import os
import struct
import tempfile
import time
import uuid
import weakref
from pathlib import Path

import numpy as np

from .quant import Codec, F16Codec

TIERS = ("ram", "pinned", "mmap", "auto")
# `join.py:678`: a payload within this share of the RAM available stays in RAM.
AUTO_RAM_FRACTION = 0.4
# Rows moved per step by a chunked copy or compaction, so that no whole array is ever held: at
# Qwen3's 919,040 B per row this is 73 rows in flight, whatever the store holds.
CHUNK_BYTES = 64 << 20
# The mmap tier's advice is given in pieces of this many bytes: the kernel's default readahead
# window, below which it never caps one ``POSIX_FADV_WILLNEED`` (`MmapPayload`).
PREFETCH_PIECE = 128 << 10
# The f16 payload's dtype, spelt with its byte order because a saved file says it that way; a
# quantised payload's is its codec's ``stored_dtype``.
DTYPE = np.dtype("<f2")


def available_ram() -> int | None:
    """Bytes of RAM available now, or None where the platform cannot say (`join._available_ram`)."""
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):  # pragma: no cover - non-POSIX
        return None


def resolve_auto(payload_bytes: int, *, ram: int | None = None) -> str:
    """``ram`` or ``mmap`` for a payload of this many bytes: `join.py:676-683`'s rule without the
    GPU rung, and its own 2 GiB fallback where the platform cannot say what is available."""
    have = available_ram() if ram is None else ram
    budget = AUTO_RAM_FRACTION * have if have is not None else 2 * 2**30
    return "ram" if payload_bytes <= budget else "mmap"


def parse_latents_on(text: str) -> tuple[str, Path | None]:
    """``"mmap"`` or ``"mmap:runs/latents"``: the tier, and the directory its files go in. One
    flag on the scripts carries both, because a job config cannot set an environment variable
    for the directory and a file under ``/tmp`` is RAM on a box whose ``/tmp`` is tmpfs."""
    tier, _, where = str(text).partition(":")
    if tier not in TIERS:
        raise ValueError(f"latents_on is one of {TIERS} (optionally 'mmap:<dir>'), got {text!r}")
    return tier, (Path(where) if where else None)


def _copy_rows(src, dst, n: int, step: int) -> None:
    """``dst[:n] = src[:n]`` a chunk at a time, so a source larger than RAM streams through."""
    for s in range(0, n, step):
        e = min(n, s + step)
        dst[s:e] = src[s:e]


# --------------------------------------------------------------------------------------
# The tiers
# --------------------------------------------------------------------------------------

class Payload:
    """The ``[cap, *stored_shape]`` payload of one store, in RAM: the ``ram`` tier and the base of
    the others. At ``f16`` that is today's ``[cap, K, d_lat]`` float16 block; a quantised codec
    stores ``[cap, row_bytes]`` uint8 (`quant`).

    ``array`` is the block as the store indexes it, None until the first write shapes it; it is
    what `memory._Store.latents` returns, so a caller that reads ``store.latents[row]`` reads the
    same *stored* bytes at every tier. Everything the store does in bulk goes through ``reserve``,
    ``write_rows``, ``rows``, ``zero`` and ``keep``, so that a tier which cannot afford to hold
    the whole block never has to; ``fetch`` is the one read ``recall`` makes, and it is where the
    per-tier counters live -- how many rows, how many stored bytes, how many seconds to move them,
    and (quantised only) how many seconds to decode them.

    ``codec`` may be set after construction and before the first ``reserve``: a payload shapes
    itself at its first write, which is how ``make_payload`` gives a caller's factory the memory's
    codec without every factory taking one.
    """

    tier = "ram"

    def __init__(self, *, codec: Codec | None = None, chunk_bytes: int = CHUNK_BYTES) -> None:
        self.array: np.ndarray | None = None
        self.codec: Codec = codec if codec is not None else F16Codec()
        self._lat_shape: tuple[int, ...] = ()
        self.chunk_bytes = int(chunk_bytes)
        self.n_fetch = 0
        self.bytes_fetched = 0
        self.seconds_fetch = 0.0
        self.seconds_decode = 0.0

    # ----- shape -----------------------------------------------------------------------------

    @property
    def cap(self) -> int:
        return 0 if self.array is None else int(self.array.shape[0])

    @property
    def lat_shape(self) -> tuple[int, ...]:
        """The row as the memory sees it, ``(K, d_lat)``; () before the first write."""
        return () if self.array is None else self._lat_shape

    @property
    def stored_row_shape(self) -> tuple[int, ...]:
        return self.codec.stored_shape(self.lat_shape)

    @property
    def row_bytes(self) -> int:
        """Stored bytes per row: what a fetch moves and what a row costs on every tier."""
        return 0 if self.array is None else self.codec.row_bytes(self.lat_shape)

    @property
    def nbytes(self) -> int:
        """What the block reserves, whether or not anything is in it (`stats.bytes_allocated`)."""
        return 0 if self.array is None else int(self.array.nbytes)

    def bytes_used(self, n: int) -> int:
        return int(n) * self.row_bytes

    def chunk_rows(self) -> int:
        return max(1, self.chunk_bytes // max(1, self.row_bytes or DTYPE.itemsize))

    # ----- allocation ------------------------------------------------------------------------

    def _allocate(self, shape: tuple[int, ...]) -> np.ndarray:
        return np.zeros(shape, dtype=self.codec.stored_dtype)

    def _check_shape(self, lat_shape: tuple[int, ...]) -> tuple[int, ...]:
        lat_shape = tuple(int(s) for s in lat_shape)
        if self.array is not None and self.lat_shape != lat_shape:
            raise ValueError(f"this payload holds rows of shape {self.lat_shape}, not {lat_shape}")
        self.codec.stored_shape(lat_shape)  # a quantised codec refuses a row its groups do not divide
        return lat_shape

    def reserve(self, cap: int, lat_shape: tuple[int, ...], n: int) -> "Payload":
        """Room for ``cap`` rows of logical shape ``lat_shape``, keeping the first ``n``. Returns
        the payload the store uses from here on: this one, unless a tier decides to move (``auto``)."""
        lat_shape = self._check_shape(lat_shape)
        if self.cap >= cap:
            return self
        old, new = self.array, self._allocate((int(cap), *self.codec.stored_shape(lat_shape)))
        self._lat_shape = lat_shape
        if old is not None and n:
            _copy_rows(old, new, n, self.chunk_rows())
        self.array = new
        return self

    # ----- reads -----------------------------------------------------------------------------

    def _gather(self, rows: list[int]) -> list[np.ndarray]:
        """Copies of the stored ``rows``, in order, each the caller's own: the one copy every read
        makes, and the one thing a tier (``pinned``) or the mutant overrides, so ``fetch``,
        ``fetch_many`` and ``fetch_stored`` can never read differently."""
        return [np.array(self.array[r], dtype=self.codec.stored_dtype, copy=True) for r in rows]

    def decode(self, stored: np.ndarray) -> np.ndarray:
        """A stored row back to values, timed into ``seconds_decode``. At ``f16`` it is the row
        itself and nothing is timed: the default path does exactly what it did."""
        if self.codec.identity:
            return stored
        t0 = time.perf_counter()
        out = self.codec.decode(stored, self.lat_shape)
        self.seconds_decode += time.perf_counter() - t0
        return out

    def fetch_stored(self, row: int) -> np.ndarray:
        """A copy of one row's stored bytes, counted and timed as ``fetch`` is and not decoded:
        consolidation's read, so a quantised row moves between stores as it was encoded."""
        t0 = time.perf_counter()
        out = self._gather([int(row)])[0]
        self.seconds_fetch += time.perf_counter() - t0
        self.n_fetch += 1
        self.bytes_fetched += out.nbytes
        return out

    def fetch(self, row: int) -> np.ndarray:
        """A copy of one row, unadvised: the write path's reads (the gate's content check, the
        twin check) and ``LatentMemory.latents``. Counted and timed, per tier; decoded."""
        return self.decode(self.fetch_stored(row))

    def advise(self, rows) -> None:
        """Say that ``rows`` are about to be read. Nothing to do in RAM; the mmap tier starts their
        page-ins here, all at once. Any time spent is the fetch's, in ``seconds_fetch``."""

    def fetch_many(self, rows, *, advise: bool = True) -> list[np.ndarray]:
        """Copies of several rows, in order, bit for bit what ``fetch`` would return for each:
        what ``recall`` hands the reader. With ``advise`` the rows are advised first, together
        (``advise``), and then copied. The counters mean what ``fetch``'s mean: one ``n_fetch`` per
        row, its bytes, and the seconds of the advice and the copies."""
        rows = [int(r) for r in rows]
        if not rows:
            return []
        if advise:
            self.advise(rows)
        t0 = time.perf_counter()
        out = self._gather(rows)
        self.seconds_fetch += time.perf_counter() - t0
        self.n_fetch += len(out)
        self.bytes_fetched += sum(int(z.nbytes) for z in out)
        return [self.decode(z) for z in out]

    def rows(self, start: int, stop: int):
        """Stored rows ``[start, stop)`` as a view, for a bulk read that is consumed at once and
        never held: a chunk of a compaction, or what ``save`` streams into a file."""
        return self.array[start:stop]

    # ----- writes ----------------------------------------------------------------------------

    def write(self, row: int, latents) -> None:
        self.array[row] = self.codec.encode(latents)

    def write_stored(self, row: int, stored) -> None:
        """A row's stored bytes, as another payload of the same codec holds them."""
        self.array[row] = stored

    def write_rows(self, start: int, latents, *, stored: bool = False) -> None:
        """``latents[i]`` into row ``start + i``, a chunk at a time: a memmap source larger than
        RAM streams through, and so does a sidecar being loaded. ``stored`` says the rows are
        already this codec's bytes (a sidecar of the same codec) and are copied as they are."""
        m = int(latents.shape[0])
        step = self.chunk_rows()
        for s in range(0, m, step):
            e = min(m, s + step)
            chunk = latents[s:e]
            self.array[start + s:start + e] = chunk if stored else self.codec.encode(chunk)

    def zero(self, start: int, stop: int) -> None:
        step = self.chunk_rows()
        for s in range(start, stop, step):
            self.array[s:min(stop, s + step)] = 0

    def keep(self, mask: np.ndarray, n: int) -> int:
        """Compact rows ``[0, n)`` to the ones ``mask`` keeps, in order, and zero the vacated tail.
        Returns how many were kept.

        Chunked and forward: a kept row only ever moves *down*, to a slot at or before the last
        row already read, so reading a block before writing it is safe at any chunk size and the
        largest thing ever held is one block. The former ``self.latents[:m] = self.latents[:n][mask]``
        materialised the whole selection, which at the mmap tier would page in every row to
        drop one.
        """
        mask = np.asarray(mask, dtype=bool)
        step = self.chunk_rows()
        dst = 0
        for s in range(0, n, step):
            e = min(n, s + step)
            sel = mask[s:e]
            m = int(sel.sum())
            if m == 0:
                continue
            if m == e - s and dst == s:
                dst = e  # a block that keeps every row and has nothing above it to fill
                continue
            block = np.asarray(self.rows(s, e)[sel])  # a copy of at most one chunk
            self.array[dst:dst + m] = block
            dst += m
        self.zero(dst, n)
        return dst

    # ----- bookkeeping -----------------------------------------------------------------------

    def describe(self) -> dict:
        return {
            "tier": self.tier,
            "payload_dtype": self.codec.name,
            "bytes_allocated": self.nbytes,
            "path": None,
            "n_fetch": int(self.n_fetch),
            "bytes_fetched": int(self.bytes_fetched),
            "seconds_fetch": float(self.seconds_fetch),
            "seconds_decode": float(self.seconds_decode),
        }

    def carry(self, other: "Payload") -> None:
        """Take over ``other``'s counters: a payload that moves tiers keeps its history."""
        self.n_fetch, self.bytes_fetched, self.seconds_fetch = other.n_fetch, other.bytes_fetched, other.seconds_fetch
        self.seconds_decode = other.seconds_decode

    def close(self) -> None:
        self.array = None


class PinnedPayload(Payload):
    """The ``pinned`` tier: the block in page-locked host memory, and a fetch gathered through a
    page-locked staging buffer.

    ``allocate`` is ``(shape, dtype) -> np.ndarray`` (zeroed; the codec's stored dtype, float16 or
    uint8) and is the only thing that knows how to pin: ``pinned_allocator`` builds it with torch,
    and a test passes ``np.zeros``.

    **The fetch contract.** A fetch gathers its rows into ``staging``, a page-locked
    ``[m, K, d_lat]`` buffer allocated once and grown by doubling when a batch is larger than it
    -- ``staging[:n]`` is then the batch contiguous in pinned memory, the one shape a single
    ``non_blocking`` device copy takes, and it is valid **until the next fetch**, which overwrites
    it. What the fetch *returns* is a copy of ``staging[:n]`` (one allocation per batch, each row a
    view of it), which is the caller's own and stays valid whatever is fetched next; it is pageable
    memory. Until 2026-09-23 every fetch allocated a fresh page-locked copy through torch, and the
    A32 run measured that at 963 us per row against the ram tier's 525 us (`docs/log/2026-09-23.md`,
    16:40): a pinned allocation and its zero fill per row cost more than the page-locking could
    save, and no reader took the asynchronous path it was for (`reader.py` widens to float32 on
    the CPU and copies pageable).
    """

    tier = "pinned"

    def __init__(self, allocate, *, codec: Codec | None = None, chunk_bytes: int = CHUNK_BYTES) -> None:
        super().__init__(codec=codec, chunk_bytes=chunk_bytes)
        self._allocate_pinned = allocate
        self.staging: np.ndarray | None = None

    def _allocate(self, shape: tuple[int, ...]) -> np.ndarray:
        dtype = self.codec.stored_dtype
        out = self._allocate_pinned(tuple(int(s) for s in shape), dtype)
        if not isinstance(out, np.ndarray) or out.dtype != dtype or tuple(out.shape) != tuple(shape):
            raise TypeError(f"the pinned allocator must return a {dtype} ndarray of shape {shape}")
        return out

    def _gather(self, rows: list[int]) -> list[np.ndarray]:
        n = len(rows)
        have = 0 if self.staging is None else int(self.staging.shape[0])
        if have < n:
            self.staging = self._allocate((max(n, 2 * have), *self.stored_row_shape))
        for i, r in enumerate(rows):
            np.copyto(self.staging[i], self.array[r])
        # A copy and never ``self.staging[:n]`` itself: the next fetch overwrites the buffer, and
        # a recalled row must not change under the reader that holds it.
        return list(self.staging[:n].copy())

    def close(self) -> None:
        self.staging = None
        super().close()


class PinnedUnavailable(RuntimeError):
    """The pinned tier asked for where no CUDA runtime is: the one refusal a caller may treat as
    "this tier cannot run here". Its own class, so that a CUDA out-of-memory or a reader error --
    also ``RuntimeError`` -- is never mistaken for it."""


def pinned_allocator():
    """``(shape, dtype) -> np.ndarray`` in page-locked memory, through torch: built here and not in
    `memory.py`, so the memory imports no torch. The array is a view of a pinned tensor and keeps
    it alive; freed blocks go back to torch's caching host allocator, so a fetch per recall is
    not a driver call per recall. Needs a CUDA runtime -- pinning is the driver's to do."""
    import torch  # only here, and only when the pinned tier was asked for

    if not torch.cuda.is_available():
        raise PinnedUnavailable("latents_on='pinned' needs a CUDA runtime: page-locked host memory is allocated "
                           "through it, and without one the tier would be 'ram' under another name")

    def allocate(shape: tuple[int, ...], dtype=DTYPE) -> np.ndarray:
        dtype = np.dtype(dtype)
        like = {np.dtype(np.float16): torch.float16, np.dtype(np.uint8): torch.uint8}.get(dtype.newbyteorder("="))
        if like is None:
            raise TypeError(f"no pinned allocation for {dtype}")
        return torch.zeros(tuple(shape), dtype=like, pin_memory=True).numpy()

    return allocate


def header_bytes(shape: tuple[int, ...], codec: Codec | None = None) -> bytes:
    """The ``.npy`` header of a memory-mapped payload of this (stored) shape: at ``f16`` exactly
    the one ``open_memmap`` writes for a float16 C-order array; for a quantised codec the same
    dictionary padded with spaces to ``codec.header_align`` (a page), so that the data -- and,
    rows being whole pages, every row -- starts on a page boundary. Version 1.0, whose 16-bit
    length field holds a page; `np.load` and ``open_memmap`` read it as any other header."""
    codec = codec if codec is not None else F16Codec()
    buf = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        buf, {"descr": np.lib.format.dtype_to_descr(np.dtype(codec.stored_dtype)), "fortran_order": False,
              "shape": tuple(int(s) for s in shape)})
    raw = buf.getvalue()
    align = int(codec.header_align)
    if align <= np.lib.format.ARRAY_ALIGN:
        return raw
    body = raw[10:].rstrip(b"\n").rstrip(b" ")
    total = -(-(10 + len(body) + 1) // align) * align
    return raw[:8] + struct.pack("<H", total - 10) + body + b" " * (total - 10 - len(body) - 1) + b"\n"


def create_memmap(path: Path, shape: tuple[int, ...], codec: Codec | None = None) -> np.memmap:
    """A new zeroed ``.npy`` at ``path`` for ``shape`` (stored), mapped read-write, under
    ``header_bytes``: `open_memmap`'s own file at ``f16``, a page-aligned one when quantised. The
    body is a hole from ``os.truncate``, which reads as zeros and costs no write."""
    codec = codec if codec is not None else F16Codec()
    if codec.header_align <= np.lib.format.ARRAY_ALIGN:
        return np.lib.format.open_memmap(path, mode="w+", dtype=codec.stored_dtype, shape=tuple(shape))
    header = header_bytes(shape, codec)
    with open(path, "wb") as fh:
        fh.write(header)
    os.truncate(path, len(header) + int(np.prod(shape, dtype=np.int64)) * np.dtype(codec.stored_dtype).itemsize)
    return np.lib.format.open_memmap(path, mode="r+")


def grow_memmap(path: Path, offset: int, old_shape: tuple[int, ...], shape: tuple[int, ...],
                *, codec: Codec | None = None, chunk_bytes: int = CHUNK_BYTES) -> np.memmap:
    """Reopen the ``.npy`` at ``path`` with the rows of ``shape``, keeping the ones it holds.

    In place when the new header is as long as the old one: the header is rewritten and the
    file extended with ``os.truncate``, which costs no I/O (the extension is a hole that reads
    as zeros). That is every growth in practice, since headers are padded to 64 bytes (a page,
    quantised) and a row count has to cross a padding boundary to change it; when it does, the
    file is copied chunk by chunk into a new one under the new header and moved into place. The
    caller has dropped its mapping first, so nothing holds the old layout.
    """
    path = Path(path)
    codec = codec if codec is not None else F16Codec()
    itemsize = np.dtype(codec.stored_dtype).itemsize
    header = header_bytes(shape, codec)
    if len(header) == offset:
        with open(path, "r+b") as fh:
            fh.write(header)
        os.truncate(path, offset + int(np.prod(shape, dtype=np.int64)) * itemsize)
    else:
        tmp = path.with_name(path.name + ".tmp")
        old = np.lib.format.open_memmap(path, mode="r")
        new = create_memmap(tmp, tuple(shape), codec)
        row_bytes = int(np.prod(shape[1:], dtype=np.int64)) * itemsize
        _copy_rows(old, new, int(old_shape[0]), max(1, chunk_bytes // max(1, row_bytes)))
        new.flush()
        del old, new
        os.replace(tmp, path)
    return np.lib.format.open_memmap(path, mode="r+")


def _unlink(path: Path) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


class MmapPayload(Payload):
    """The ``mmap`` tier: the block is a ``.npy`` file, mapped, grown in place, paged by the kernel.

    The file is this payload's own -- created here, deleted when the payload is closed or
    garbage-collected -- under ``directory`` (default: the system temp directory, which on a box
    whose ``/tmp`` is tmpfs is RAM again, so a run that means the disk names a directory on it).
    ``load`` copies a saved sidecar into one of these rather than mapping the saved file itself,
    so a loaded memory never writes into the file it was loaded from.

    **Concurrent page-in** (``advise``, on by default; ``prefetch`` turns it off). The A32 run read
    a cold recall one page fault at a time -- each fault a synchronous read of one readahead
    window, queue depth 1 -- at 328 MB/s, 17 ms a question (`docs/log/2026-09-23.md`, 16:40).
    ``fetch_many`` now first tells the kernel every row it is about to copy, with
    ``posix_fadvise(POSIX_FADV_WILLNEED)`` on the rows' byte ranges of the file, and only then
    copies: the reads of all of a recall's rows are submitted before the first copy waits on any.

    Why ``posix_fadvise`` and not ``madvise(MADV_WILLNEED)`` on the mapping: on Linux the two are
    the same call underneath -- ``madvise_willneed`` on a file-backed mapping forwards to
    ``vfs_fadvise(..., POSIX_FADV_WILLNEED)`` -- and both end in ``force_page_cache_readahead``,
    which allocates the page-cache pages, submits their reads and returns without waiting for
    them. ``posix_fadvise`` takes file offsets, so it needs neither numpy's private ``_mmap`` nor
    the page alignment ``mmap.madvise`` demands of a mapping that starts at an allocation
    boundary below the ``.npy`` header. One thing both share: the kernel caps one call's
    readahead at ``max(io_pages, ra_pages)`` of the device (``force_page_cache_ra``), which on a
    default ``read_ahead_kb`` of 128 and a small ``max_sectors_kb`` is less than one 917 KiB row --
    so the advice is given in pieces of ``PREFETCH_PIECE`` bytes, each within any such cap, and a
    row is advised whole. The pages are then only faulted into the mapping by the copy, which
    finds them in the cache or already on their way.
    """

    tier = "mmap"
    # The default for every mmap payload, a class attribute so that a process (the bench's
    # ``--no-prefetch``) can turn it off for the memories `Mind` builds without a new argument
    # through every constructor; an instance may still set its own.
    prefetch = True

    def __init__(self, *, directory: str | os.PathLike | None = None, path: str | os.PathLike | None = None,
                 codec: Codec | None = None, chunk_bytes: int = CHUNK_BYTES, prefetch: bool | None = None) -> None:
        super().__init__(codec=codec, chunk_bytes=chunk_bytes)
        if prefetch is not None:
            self.prefetch = bool(prefetch)
        self.n_advised = 0
        if path is None:
            directory = Path(directory) if directory is not None else Path(tempfile.gettempdir()) / "jepa-latents"
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"{uuid.uuid4().hex}.npy"
        self.path = Path(path)
        self._finalizer = weakref.finalize(self, _unlink, self.path)

    def _allocate(self, shape: tuple[int, ...]) -> np.ndarray:
        return create_memmap(self.path, tuple(shape), self.codec)

    def reserve(self, cap: int, lat_shape: tuple[int, ...], n: int) -> "Payload":
        lat_shape = self._check_shape(lat_shape)
        stored = self.codec.stored_shape(lat_shape)
        if self.array is None:
            self.array = self._allocate((int(cap), *stored))
            self._lat_shape = lat_shape
            return self
        if self.cap >= cap:
            return self
        old_shape, offset = tuple(self.array.shape), int(self.array.offset)
        self.array.flush()
        self.array = None  # unmap before the file changes shape
        self.array = grow_memmap(self.path, offset, old_shape, (int(cap), *stored), codec=self.codec,
                                 chunk_bytes=self.chunk_bytes)
        return self

    def advise(self, rows) -> None:
        """Start the page-in of ``rows`` -- contiguous rows as one range -- without waiting for it
        (see the class docstring for why this call). Opens its own descriptor, because a growth
        by copy replaces the file under the same path; the open costs microseconds against the
        milliseconds it overlaps. A no-op with ``prefetch`` off, before the first write, and where
        the platform has no ``posix_fadvise``."""
        if not self.prefetch or self.array is None or not hasattr(os, "posix_fadvise"):
            return
        t0 = time.perf_counter()
        want = sorted({int(r) for r in rows})
        rb, base = self.row_bytes, int(self.array.offset)
        fd = os.open(self.path, os.O_RDONLY)
        try:
            i = 0
            while i < len(want):
                j = i
                while j + 1 < len(want) and want[j + 1] == want[j] + 1:
                    j += 1
                start, stop = base + want[i] * rb, base + (want[j] + 1) * rb
                for s in range(start, stop, PREFETCH_PIECE):
                    os.posix_fadvise(fd, s, min(PREFETCH_PIECE, stop - s), os.POSIX_FADV_WILLNEED)
                i = j + 1
        finally:
            os.close(fd)
        self.n_advised += len(want)
        self.seconds_fetch += time.perf_counter() - t0

    def evict(self) -> bool:
        """Drop this file's pages from the kernel's cache, so the next fetch is a disk read: the
        cold-cache floor the bench measures. The mapping is closed and reopened around the advice,
        because a mapped page is in use and stays. Returns whether the advice was given; a
        platform without ``posix_fadvise`` cannot, and says so rather than reporting a warm
        read as a cold one."""
        if self.array is None:
            return False
        self.array.flush()
        self.array = None
        given = False
        fd = os.open(self.path, os.O_RDONLY)
        try:
            os.fsync(fd)
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                given = True
        finally:
            os.close(fd)
        self.array = np.lib.format.open_memmap(self.path, mode="r+")
        return given

    def describe(self) -> dict:
        out = super().describe()
        out["path"] = str(self.path)
        out["prefetch"] = bool(self.prefetch)
        out["n_advised"] = int(self.n_advised)
        try:
            out["file_bytes"] = os.path.getsize(self.path)
        except OSError:
            out["file_bytes"] = None
        return out

    def close(self) -> None:
        self.array = None
        self._finalizer()


class AutoPayload(Payload):
    """The ``auto`` tier: RAM until a growth would take the block past ``AUTO_RAM_FRACTION`` of
    the RAM available at that moment, then a memmap under ``directory``, and never back. A
    memory loaded from a file reserves its whole size in one step, so the decision there is made
    on the file's size, as `join.py` makes it on the corpus's."""

    tier = "ram"

    def __init__(self, *, directory: str | os.PathLike | None = None, codec: Codec | None = None,
                 chunk_bytes: int = CHUNK_BYTES) -> None:
        super().__init__(codec=codec, chunk_bytes=chunk_bytes)
        self.directory = directory

    def reserve(self, cap: int, lat_shape: tuple[int, ...], n: int) -> Payload:
        need = int(cap) * self.codec.row_bytes(lat_shape)
        if self.cap < cap and resolve_auto(need) == "mmap":
            moved = MmapPayload(directory=self.directory, codec=self.codec, chunk_bytes=self.chunk_bytes)
            moved.reserve(cap, lat_shape, 0)
            if self.array is not None and n:
                _copy_rows(self.array, moved.array, n, self.chunk_rows())
            moved.carry(self)
            self.close()
            return moved
        return super().reserve(cap, lat_shape, n)


class NeighbourRowPayload(Payload):
    """The mutant the identity check is shown to trip on: every fetch returns the row **beside**
    the one asked for. Never a tier.

    What is guaranteed depends on when it is in place. ``fetch`` is not only the read ``recall``
    makes: the write gate's content check, consolidation and the twin check in sleep read through
    it too, so a memory *built* on this backing (``latents_on=NeighbourRowPayload``) can store,
    merge and drop differently, and its ids, stores and cosines are not guaranteed to be the
    honest memory's. Swapped in over an honest memory after it was built (``over``), for asks that
    do not sleep, it changes the bytes a recall returns and nothing a recall is chosen by: the keys
    are the same matrix, so the ids, stores and cosines of every recall whose choice does not
    depend on the bytes read (a first look; not a second look or a learned hop, which read the
    recalled rows) are exactly the honest ones. That is how `scripts/bench_residence.py` runs it,
    and ``mutant_verdict`` is the check that the trip it causes is the payload's and no other."""

    tier = "mutant-neighbour"

    @classmethod
    def over(cls, honest: Payload) -> "NeighbourRowPayload":
        """The mutant reading the same block an honest payload holds, with its counters: what
        replaces a built store's payload for the asks alone. The honest payload is left intact."""
        out = cls(codec=honest.codec, chunk_bytes=honest.chunk_bytes)
        out.array = honest.array
        out._lat_shape = honest._lat_shape
        out.carry(honest)
        return out

    def _gather(self, rows: list[int]) -> list[np.ndarray]:
        # Through ``_gather`` so that ``fetch`` and ``fetch_many`` are both the mutant.
        return super()._gather([max(0, r + 1 if r + 1 < self.cap else r - 1) for r in rows])


def make_payload(latents_on, *, directory=None, allocator=None, codec: Codec | None = None,
                 chunk_bytes: int = CHUNK_BYTES) -> Payload:
    """One store's payload for a ``latents_on`` setting: a tier name, or a callable that builds
    the payload (a test's stand-in, the bench's mutant). ``allocator`` is the pinned tier's,
    built once per memory by the caller; the default is ``pinned_allocator()``. ``codec`` is the
    memory's (`quant`); a factory's payload is handed it before its first write."""
    codec = codec if codec is not None else F16Codec()
    if callable(latents_on):
        out = latents_on()
        if out.array is not None:
            raise ValueError("a payload factory must return an empty payload")
        out.codec = codec
        return out
    tier = str(latents_on)
    if tier == "ram":
        return Payload(codec=codec, chunk_bytes=chunk_bytes)
    if tier == "pinned":
        return PinnedPayload(allocator or pinned_allocator(), codec=codec, chunk_bytes=chunk_bytes)
    if tier == "mmap":
        return MmapPayload(directory=directory, codec=codec, chunk_bytes=chunk_bytes)
    if tier == "auto":
        return AutoPayload(directory=directory, codec=codec, chunk_bytes=chunk_bytes)
    raise ValueError(f"latents_on is one of {TIERS} or a payload factory, got {latents_on!r}")


# --------------------------------------------------------------------------------------
# The identity check: what two tiers are compared on
# --------------------------------------------------------------------------------------

def latents_digest(latents) -> str:
    """SHA-256 of a recalled row's bytes: the same bytes at every tier, or not. A float16 row --
    every row of an ``f16`` memory -- is hashed as it always was (cast to float16, so the digest
    of a given row has not moved); any other dtype, the float32 a quantised memory decodes to, is
    hashed in its own bytes, because casting it to float16 would hide a difference below
    float16's precision."""
    a = np.asarray(latents)
    if a.dtype.kind != "f" or a.dtype.itemsize == 2:
        a = np.asarray(a, dtype=DTYPE)
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def recall_fingerprint(recalls) -> list[dict]:
    """What a recall returned, in a form two tiers are compared on: entry ids, cosines, stores,
    and a digest of the payload bytes -- the three things a tier could change, and the one it
    must not. Exact floats, because the keys are the same resident matrix at every tier."""
    return [{"entry_id": int(r.entry_id), "sim": float(r.sim), "store": str(r.store), "inferred": bool(r.inferred),
             "latents_sha256": latents_digest(r.latents), "nbytes": int(np.asarray(r.latents).nbytes)}
            for r in recalls]


def first_difference(reference, other, path: str = "") -> dict | None:
    """The first place two JSON-like values differ, as ``{"path", "reference", "other"}``, or
    None when they are identical. Exact: a float is compared to the digit, because the row's bar
    is identity and not tolerance, and a difference in the tenth decimal is a difference."""
    if isinstance(reference, dict) and isinstance(other, dict):
        for key in list(reference) + [k for k in other if k not in reference]:
            if key not in reference or key not in other:
                return {"path": f"{path}.{key}", "reference": reference.get(key, "<absent>"), "other": other.get(key, "<absent>")}
            found = first_difference(reference[key], other[key], f"{path}.{key}")
            if found is not None:
                return found
        return None
    if isinstance(reference, (list, tuple)) and isinstance(other, (list, tuple)):
        if len(reference) != len(other):
            return {"path": f"{path}.len", "reference": len(reference), "other": len(other)}
        for i, (a, b) in enumerate(zip(reference, other)):
            found = first_difference(a, b, f"{path}[{i}]")
            if found is not None:
                return found
        return None
    if isinstance(reference, float) and isinstance(other, float) and reference != reference and other != other:
        return None  # two NaNs, the one value that is not equal to itself
    if reference != other or type(reference) is not type(other):
        return {"path": path or ".", "reference": reference, "other": other}
    return None


def mutant_verdict(reference: list[dict], mutant: list[dict]) -> dict:
    """Whether the payload mutant tripped the identity comparison **for the payload's reason**.

    ``reference`` and ``mutant`` are per-question records with ``qid`` and ``recalled`` (a
    ``recall_fingerprint``), asked the same way on the same honest memory, the mutant with
    ``NeighbourRowPayload.over`` in place. Only those two fields are compared: the answer text
    after a changed payload may differ for any reason, and a GPU's own nondeterminism is one, so
    a comparison that counted any difference would trip on noise. Tripped means all three of:
    a difference exists, the first one is a payload digest (``....latents_sha256``), and every
    recalled entry's id, cosine, store and ``inferred`` bit agree everywhere -- the mutant changed
    the bytes and nothing that chose them."""
    strip = lambda rows: [{"qid": r["qid"], "recalled": r["recalled"]} for r in rows]  # noqa: E731
    diff = first_difference(strip(reference), strip(mutant))
    chosen = lambda rows: [[(h["entry_id"], h["sim"], h["store"], h["inferred"]) for h in r["recalled"]]  # noqa: E731
                           for r in rows]
    same_choice = first_difference(chosen(reference), chosen(mutant)) is None
    path = None if diff is None else diff["path"]
    on_payload = path is not None and path.endswith(".latents_sha256")
    return {"n_questions": len(mutant), "first_difference": diff, "first_difference_path": path,
            "first_difference_is_payload": bool(on_payload), "ids_and_cosines_equal": bool(same_choice),
            "tripped": bool(on_payload and same_choice)}


__all__ = ["AUTO_RAM_FRACTION", "AutoPayload", "CHUNK_BYTES", "DTYPE", "MmapPayload", "NeighbourRowPayload",
           "PREFETCH_PIECE", "Payload", "PinnedPayload", "PinnedUnavailable", "TIERS", "available_ram", "create_memmap",
           "first_difference", "grow_memmap",
           "header_bytes", "latents_digest", "make_payload", "mutant_verdict", "parse_latents_on", "pinned_allocator",
           "recall_fingerprint", "resolve_auto"]
