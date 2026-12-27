import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from compare_mt import reporters, scorers


class TestSentenceHeadings(unittest.TestCase):
  @patch.object(reporters, 'sys_names', ['A', 'B'])
  def test_short_and_one_sided_reports(self):
    rows = [(0, 1, 1, None, None, 0), (1, 0, 1, None, None, 1)]
    ref = [['same'], ['good']]
    for requested, count in [(5, 2), (1, 1), (0, 0)]:
      with self.subTest(requested=requested):
        report = reporters.SentenceExampleReport(
          requested, [rows], scorers.ExactMatchScorer(), ref,
          [[['same'], ['bad']], ref])
        output = io.StringIO()
        with redirect_stdout(output):
          report.print()
        html = report.html_content()
        for rendered in [output.getvalue(), html]:
          for end in ['largest', 'smallest']:
            self.assertIn(f'{end} exact match differences (A - B), showing {count}', rendered)
          self.assertNotIn('A>B', rendered)
        self.assertEqual(output.getvalue().count('Ref:'), 2 * count)
        self.assertEqual(html.count('<table '), 2 * count)
