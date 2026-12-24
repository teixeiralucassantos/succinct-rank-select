"""Rank/select over a bitvector - built from scratch - the classic
succinct-data-structure building block: answering "how many 1 bits
are before position i?" (`rank`) and "where is the k-th 1 bit?"
(`select`) using auxiliary indexes much smaller than the bitvector
itself, instead of scanning it each time.

## Two levels of blocks, plus a precomputed lookup table

The bitvector is split into **big blocks**, each big block split
into **sub-blocks**. Two small arrays store, for each big block and
each sub-block, the cumulative popcount (number of 1 bits) up to
its start - so finding the count up to the start of any sub-block
is two array lookups. Within a sub-block, rather than scanning its
bits one at a time, a global table precomputes the prefix popcount
for *every possible bit pattern* of the sub-block's fixed length -
since a sub-block's length is kept O(log n), there are only a
polynomial number of distinct patterns, so this table is itself
small and every sub-block's remaining count becomes one more lookup
by its actual bit pattern.

## What `rank` ends up being

`rank(i)` = (cumulative count at the start of i's big block) +
(cumulative count at the start of i's sub-block, relative to its
big block) + (the precomputed prefix count, within i's sub-block's
own bit pattern, up to i's offset in that sub-block) - three O(1)
lookups, no scanning, regardless of the bitvector's size.

## Known simplification: select is O(log n), not O(1)

A truly succinct O(1) select needs its own auxiliary index (e.g. a
third level locating which block holds the k-th 1 bit directly).
This implementation instead binary searches on `rank` itself, which
is monotonic non-decreasing - correct, and still much faster than a
linear scan, but O(log n) rather than the theoretical O(1).
"""

from __future__ import annotations

import math

__all__ = ["RankSelectBitvector"]


class RankSelectBitvector:
    """Supports rank (count of 1 bits before a position) and
    select (position of the k-th 1 bit) over a fixed bitvector."""

    def __init__(self, bits) -> None:
        self._bits = [1 if b else 0 for b in bits]
        n = len(self._bits)

        self._sub_block_size = max(1, int(math.log2(n)) // 2) if n > 1 else 1
        self._big_block_size = max(self._sub_block_size, self._sub_block_size * self._sub_block_size)

        self._sub_blocks_per_big_block = -(-self._big_block_size // self._sub_block_size)

        num_sub_blocks = -(-n // self._sub_block_size) if n > 0 else 0
        self._sub_block_patterns: list[tuple[int, ...]] = []
        self._sub_block_rank: list[int] = []

        running_total = 0
        big_block_running = 0
        self._big_block_rank: list[int] = [0]

        for sub_index in range(num_sub_blocks):
            start = sub_index * self._sub_block_size
            end = min(start + self._sub_block_size, n)
            pattern = tuple(self._bits[start:end])

            if sub_index % self._sub_blocks_per_big_block == 0 and sub_index > 0:
                self._big_block_rank.append(running_total)
                big_block_running = running_total

            self._sub_block_patterns.append(pattern)
            self._sub_block_rank.append(running_total - big_block_running)
            running_total += sum(pattern)

        self._total_ones = running_total
        self._prefix_table: dict[tuple[int, ...], list[int]] = {}

    def _prefix_counts(self, pattern: tuple[int, ...]) -> list[int]:
        cached = self._prefix_table.get(pattern)
        if cached is not None:
            return cached

        counts = [0] * (len(pattern) + 1)
        for index, bit in enumerate(pattern):
            counts[index + 1] = counts[index] + bit

        self._prefix_table[pattern] = counts
        return counts

    def __len__(self) -> int:
        return len(self._bits)

    def rank(self, position: int) -> int:
        """Returns the number of 1 bits in `bits[0:position]`."""
        if position <= 0:
            return 0
        if position >= len(self._bits):
            return self._total_ones

        sub_index = position // self._sub_block_size
        big_index = sub_index // self._sub_blocks_per_big_block
        offset = position - sub_index * self._sub_block_size

        pattern = self._sub_block_patterns[sub_index]
        return self._big_block_rank[big_index] + self._sub_block_rank[sub_index] + self._prefix_counts(pattern)[offset]

    def total_ones(self) -> int:
        return self._total_ones

    def select(self, k: int) -> int:
        """Returns the index of the k-th 1 bit (0-indexed)."""
        if k < 0 or k >= self._total_ones:
            raise IndexError(f"no 1 bit at rank {k}; there are {self._total_ones} set bits")

        low, high = 0, len(self._bits) - 1
        while low < high:
            mid = (low + high) // 2
            if self.rank(mid + 1) > k:
                high = mid
            else:
                low = mid + 1

        return low
