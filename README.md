# succinct-rank-select

Rank and select over a bitvector - built entirely from scratch -
the classic succinct-data-structure building block: `rank(i)`
answers "how many 1 bits are before position i?" and `select(k)`
answers "where is the k-th 1 bit?", both using auxiliary indexes
much smaller than scanning the bitvector itself each time.

## Decisions worth knowing

- **Two levels of blocks**: the bitvector is split into big blocks,
  each split into sub-blocks. Two small arrays store the cumulative
  popcount at the start of each big block and each sub-block, so
  finding the count up to any sub-block's start is two lookups.
- **A precomputed prefix-count table keyed by bit pattern**: within
  a sub-block, rather than scanning bits one at a time, a table
  caches the prefix popcount for every bit pattern actually seen
  (sub-block length is kept O(log n), so there are only a
  polynomial number of distinct patterns). `rank(i)` ends up being
  three O(1) lookups - big-block count, sub-block count, and the
  table lookup for the remaining offset - no scanning regardless of
  the bitvector's size.
- **`select` is O(log n), not O(1)** (an honest simplification): a
  truly succinct O(1) select needs its own auxiliary index (e.g. a
  third level locating which block holds the k-th 1 bit directly).
  This implementation instead binary searches on `rank`, which is
  monotonic non-decreasing - correct, much faster than a linear
  scan, but not the theoretical O(1).

## Usage

```python
from succinct_rank_select import RankSelectBitvector

venue = RankSelectBitvector([1, 0, 1, 1, 0, 0, 1])
venue.rank(5)          # number of 1 bits before position 5
venue.select(2)        # position of the 3rd (0-indexed 2nd) 1 bit
venue.total_ones()
```

## Tests

`pytest` (8 tests) plus an end-to-end demo: a 5,000-seat venue
occupancy scenario answering both rank and select queries, a
select/rank round-trip check, and 100 random bitvectors of varying
size checked against brute force.

- `test_many_random_bitvectors_match_brute_force_rank_and_select`
  is the strongest available correctness check - matching rank at
  every position and select for every valid k against a brute-force
  prefix sum / linear scan, across bitvector sizes that exercise
  many different block and sub-block sizes.

## Known limitations

- `select` is O(log n) via binary search on `rank`, not the
  theoretical O(1) a fully succinct structure achieves with a third
  auxiliary index.
- The bitvector is built once from a fixed sequence; there is no
  support for flipping a bit or resizing it afterward.
