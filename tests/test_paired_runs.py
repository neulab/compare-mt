import unittest

from compare_mt import scorers, sign_utils


class TestPairedRuns(unittest.TestCase):
  def setUp(self):
    self.ref = [['a'], ['b']]
    self.good = self.ref
    self.bad = [['x'], ['y']]

  def evaluate(self, left, right, **kwargs):
    return sign_utils.eval_with_paired_runs(
      self.ref, left, right, scorers.ExactMatchScorer(), **kwargs)

  def test_two_sided_and_zero_pairs(self):
    left = [self.good] * 6
    right = [self.bad] * 6
    self.assertEqual(self.evaluate(left, right), (1.0, 2 / 64))
    self.assertEqual(self.evaluate(right, left), (-1.0, 2 / 64))
    self.assertEqual(self.evaluate(left, left), (0.0, 1.0))
    self.assertEqual(self.evaluate(left + left, right + left), (0.5, 2 / 64))

  def test_partial_wins(self):
    # Six positive gaps and one negative. Either tail includes one
    # unanimous assignment and seven assignments with a single dissent.
    self.assertEqual(self.evaluate([self.good] * 6 + [self.bad],
                                   [self.bad] * 6 + [self.good]), (5 / 7, 16 / 128))

  def test_alignment_and_limits(self):
    for left, right in [([], []), ([self.good], [self.bad]),
                        ([self.good] * 2, [self.bad] * 3),
                        ([self.good] * 2, [self.bad, []]),
                        ([self.good] * 21, [self.bad] * 21)]:
      with self.assertRaises(ValueError):
        self.evaluate(left, right)
    with self.assertRaises(ValueError):
      self.evaluate([self.good] * 2, [self.bad] * 2, src=[['a']])

  def test_corpus_scoring_and_source(self):
    class CorpusScorer:
      def score_corpus(self, ref, out, src):
        return sum(a == b for a, b in zip(out, src)) ** 2, None

    # Mean of corpus gaps, not a score on concatenated runs.
    self.assertEqual(sign_utils.eval_with_paired_runs(
      self.ref, [self.good, self.good], [self.bad, self.good],
      CorpusScorer(), src=self.ref), (2.0, 1.0))

  def test_nonfinite(self):
    with self.assertRaises(ValueError):
      sign_utils._paired_run_test([0.0, float('nan')])
