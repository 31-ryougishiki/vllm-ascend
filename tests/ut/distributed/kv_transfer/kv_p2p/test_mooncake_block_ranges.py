# SPDX-License-Identifier: Apache-2.0
import random
import unittest

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.block_ranges import BlockRanges


class TestBlockRanges(unittest.TestCase):
    def test_count_mismatch(self):
        with self.assertRaises(ValueError):
            BlockRanges([1], [])

    def test_contiguous_gaps_and_padding(self):
        rng = random.Random(130)
        for n in (0, 1, 2, 103, 1024):
            local = list(range(n))
            remote = list(range(100, 100 + n))
            for shuffle in (None, remote, local):
                if shuffle is not None:
                    rng.shuffle(shuffle)
                ranges = BlockRanges(local, remote)
                for ls, rs, size in ((16, 16, 16), (20, 16, 16), (16, 20, 16), (20, 24, 16), (16, 16, 0)):
                    actual = ([], [], [])
                    expected = ([], [], [])
                    for layer in range(3):
                        a, b = 2**63 + layer * 100000, 200000 * layer
                        ranges.append(a, b, ls, rs, size, *actual)
                        if size == 0:
                            continue
                        for i, (x, y) in enumerate(zip(local, remote)):
                            if i and ls == rs == size and x == local[i - 1] + 1 and y == remote[i - 1] + 1:
                                expected[2][-1] += size
                            else:
                                expected[0].append(a + x * ls)
                                expected[1].append(b + y * rs)
                                expected[2].append(size)
                    self.assertEqual(actual, expected)
