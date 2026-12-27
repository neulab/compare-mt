import unittest

from compare_mt.scorers import ExactMatchScorer
from compare_mt.sign_utils import eval_with_paired_bootstrap


class TestBootstrapOutcomes(unittest.TestCase):
  def test_each_draw_has_exactly_one_outcome(self):
    ref = [['a'], ['b']]
    outs = [ref, [['x'], ['y']], ref]
    wins, _ = eval_with_paired_bootstrap(
      ref, outs, [None, None], ExactMatchScorer(),
      compare_directions=[(0, 1), (1, 0), (0, 2)], num_samples=10)
    self.assertEqual(wins, [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
