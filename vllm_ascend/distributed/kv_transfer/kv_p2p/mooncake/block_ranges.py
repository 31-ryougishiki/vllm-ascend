# SPDX-License-Identifier: Apache-2.0
"""Reusable offsets for Mooncake whole-block pulls, local to one transfer."""

from itertools import repeat
from operator import add


class BlockRanges:
    """Compute request-relative byte ranges once per stride combination.

    Reuse only within one validated request/spec. Absolute addresses always
    come from the current layer and TP peer. A gap on either side ends a run.
    """

    def __init__(self, local: list[int], remote: list[int]):
        if len(local) != len(remote):
            raise ValueError("Mismatched Mooncake block counts")
        self.local = local
        self.remote = remote
        self.offsets: dict[tuple[int, int, int], tuple[list[int], list[int], list[int]]] = {}

    def _build(self, ls: int, rs: int, size: int) -> tuple[list[int], list[int], list[int]]:
        local, remote = self.local, self.remote
        if ls != size or rs != size:
            # Padding in either allocation must never be copied.
            return [x * ls for x in local], [y * rs for y in remote], [size] * len(local)
        src: list[int] = []
        dst: list[int] = []
        lengths: list[int] = []
        start = 0
        for i in range(1, len(local) + 1):
            if i < len(local) and local[i] == local[i - 1] + 1 and remote[i] == remote[i - 1] + 1:
                continue
            src.append(local[start] * ls)
            dst.append(remote[start] * rs)
            lengths.append((i - start) * size)
            start = i
        return src, dst, lengths

    def append(
        self,
        local_base: int,
        remote_base: int,
        local_stride: int,
        remote_stride: int,
        size: int,
        src: list[int],
        dst: list[int],
        lengths: list[int],
    ) -> None:
        if size <= 0:
            return
        key = local_stride, remote_stride, size
        offsets = self.offsets.get(key)
        if offsets is None:
            offsets = self.offsets[key] = self._build(*key)
        local, remote, sizes = offsets
        if len(sizes) == 1:
            src.append(local_base + local[0])
            dst.append(remote_base + remote[0])
        else:
            src.extend(map(add, local, repeat(local_base)))
            dst.extend(map(add, remote, repeat(remote_base)))
        lengths.extend(sizes)
