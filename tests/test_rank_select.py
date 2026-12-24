import random

import pytest

from succinct_rank_select import RankSelectBitvector


def brute_rank(bits, position):
    return sum(bits[: max(0, min(position, len(bits)))])


def brute_select(bits, k):
    count = -1
    for index, bit in enumerate(bits):
        if bit:
            count += 1
            if count == k:
                return index
    raise IndexError


class TestRankSelectBitvector:
    def test_an_empty_bitvector_has_zero_ones(self):
        rsb = RankSelectBitvector([])
        assert rsb.total_ones() == 0
        assert len(rsb) == 0

    def test_rank_at_the_start_and_end(self):
        rsb = RankSelectBitvector([1, 0, 1, 1, 0])
        assert rsb.rank(0) == 0
        assert rsb.rank(5) == 3
        assert rsb.rank(10) == 3

    def test_rank_matches_a_prefix_sum_at_every_position(self):
        bits = [1, 0, 1, 1, 0, 0, 1, 1, 1, 0]
        rsb = RankSelectBitvector(bits)
        for position in range(len(bits) + 1):
            assert rsb.rank(position) == brute_rank(bits, position)

    def test_select_finds_each_set_bit_in_order(self):
        bits = [0, 1, 0, 0, 1, 1, 0, 1]
        rsb = RankSelectBitvector(bits)
        for k in range(rsb.total_ones()):
            assert rsb.select(k) == brute_select(bits, k)

    def test_select_rejects_an_out_of_range_rank(self):
        rsb = RankSelectBitvector([1, 0, 1])
        with pytest.raises(IndexError):
            rsb.select(-1)
        with pytest.raises(IndexError):
            rsb.select(2)

    def test_a_bitvector_of_all_zeros_has_no_set_bits_to_select(self):
        rsb = RankSelectBitvector([0, 0, 0, 0])
        assert rsb.total_ones() == 0
        with pytest.raises(IndexError):
            rsb.select(0)

    def test_a_bitvector_of_all_ones(self):
        rsb = RankSelectBitvector([1, 1, 1, 1, 1])
        assert rsb.total_ones() == 5
        assert rsb.rank(3) == 3
        assert [rsb.select(k) for k in range(5)] == [0, 1, 2, 3, 4]


class TestRandomStressAgainstBruteForce:
    def test_many_random_bitvectors_match_brute_force_rank_and_select(self):
        """The core correctness property: rank at every position,
        and select for every valid k, must match a brute-force
        prefix sum / linear scan - across bitvector sizes that
        exercise many different block and sub-block sizes."""
        rng = random.Random(0)
        for _ in range(200):
            n = rng.randint(0, 200)
            bits = [rng.randint(0, 1) for _ in range(n)]
            rsb = RankSelectBitvector(bits)

            assert rsb.total_ones() == sum(bits)

            for position in range(-5, n + 5):
                assert rsb.rank(position) == brute_rank(bits, position)

            for k in range(sum(bits)):
                assert rsb.select(k) == brute_select(bits, k)
