########################################################################################
# Compare two systems using bootstrap resampling                                       #
#  adapted from https://github.com/neubig/util-scripts/blob/master/paired-bootstrap.py #
#                                                                                      #
# See, e.g. the following paper for references                                         #
#                                                                                      #
# Statistical Significance Tests for Machine Translation Evaluation                    #
# Philipp Koehn                                                                        #
# http://www.aclweb.org/anthology/W04-3250                                             #
#                                                                                      #
########################################################################################

import itertools
import math

import numpy as np


def eval_with_paired_bootstrap(ref, outs, src,
                               scorer,
                               compare_directions=[(0, 1)],
                               num_samples=1000, sample_ratio=0.5,
                               cache_stats=None):
  """
  Evaluate with paired boostrap.
  This compares several systems, performing a signifiance tests with
  paired bootstrap resampling to compare the accuracy of the specified systems.

  Args:
    ref: The correct labels
    outs: The output of systems
    src: The source corpus
    scorer: The scorer
    compare_directions: A string specifying which two systems to compare
    num_samples: The number of bootstrap samples to take
    sample_ratio: The ratio of samples to take every time
    cache_stats: The precomputed statistics

  Returns:
    A tuple containing the win ratios, statistics for systems
  """
  sys_scores = [[] for _ in outs] 
  wins = [[0, 0, 0] for _ in compare_directions] if compare_directions is not None else None
  n = len(ref)
  ids = list(range(n))

  if cache_stats is None:
    cache_stats = [scorer.cache_stats(ref, out, src=src) for out in outs]
  sample_size = int(n*sample_ratio)
  for _ in range(num_samples):
    # Subsample the gold and system outputs (with replacement)
    reduced_ids = np.random.choice(ids, size=sample_size, replace=True)
    # Calculate accuracy on the reduced sample and save stats
    if cache_stats[0]:
      sys_score, _ = zip(*[scorer.score_cached_corpus(reduced_ids, cache_stat) for cache_stat in cache_stats])
    else:
      reduced_ref = [ref[i] for i in reduced_ids]
      reduced_outs = [[out[i] for i in reduced_ids] for out in outs]
      reduced_src = [src[i] for i in reduced_ids]
      sys_score, _ = zip(*[scorer.score_corpus(reduced_ref, reduced_out, reduced_src) for reduced_out in reduced_outs])

    if wins is not None:
      for i, compare_direction in enumerate(compare_directions): 
        left, right = compare_direction
        if sys_score[left] > sys_score[right]:
          wins[i][0] += 1
        if sys_score[left] < sys_score[right]:
          wins[i][1] += 1
        else:
          wins[i][2] += 1
    
    for i in range(len(outs)): 
      sys_scores[i].append(sys_score[i])

  # Print win stats
  wins = [[x/float(num_samples) for x in win] for win in wins] if wins is not None else None

  # Print system stats
  sys_stats = []
  for i in range(len(outs)): 
    sys_scores[i].sort()
    sys_stats.append({
      'mean':np.mean(sys_scores[i]),
      'median':np.median(sys_scores[i]),
      'lower_bound':sys_scores[i][int(num_samples * 0.025)],
      'upper_bound':sys_scores[i][int(num_samples * 0.975)]
    })
 
  return wins, sys_stats


def _paired_run_test(differences):
  """Mean paired gap and two-sided exact randomization p-value."""
  if not all(math.isfinite(gap) for gap in differences):
    raise ValueError("Run score differences must be finite")
  nonzero = [gap for gap in differences if gap != 0]
  if not nonzero:
    return 0.0, 1.0
  if len(nonzero) > 20:
    raise ValueError("Exact enumeration supports at most 20 nonzero run pairs")

  # Swapping two complete runs negates their gap. Zero gaps just duplicate
  # assignments. Fix the first sign by symmetry of the two-sided test.
  observed = math.fsum(nonzero)
  choices = [(gap, -gap) for gap in nonzero[1:]]
  extreme = sum(
    abs(math.fsum((nonzero[0],) + tail)) >= abs(observed)
    for tail in itertools.product(*choices)
  )
  return observed / len(differences), extreme / (2 ** len(choices))


def eval_with_paired_runs(ref, left_runs, right_runs, scorer, src=None):
  """Compare independently replicated pairs of systems on one fixed corpus.

  Each side is a sequence of output corpora, paired by index. Under the
  null, exchanging the two complete outputs within any subset of pairs
  must preserve their joint distribution. Do not pair unrelated runs or
  select only the best runs. Test-set sampling uncertainty is excluded.

  Returns the mean left-minus-right corpus score and a two-sided exact
  randomization p-value. Enumeration costs O(2**k) for k nonzero pairs.
  """
  if len(left_runs) != len(right_runs) or len(left_runs) < 2:
    raise ValueError("Provide at least two matched pairs of runs")
  if not len(ref) or (src is not None and len(src) != len(ref)):
    raise ValueError("Provide a nonempty reference and an aligned source")
  gaps = []
  for left, right in zip(left_runs, right_runs):
    if len(left) != len(ref) or len(right) != len(ref):
      raise ValueError("Every output must align with the reference")
    left_score, _ = scorer.score_corpus(ref, left, src)
    right_score, _ = scorer.score_corpus(ref, right, src)
    gaps.append(float(left_score) - float(right_score))
  return _paired_run_test(gaps)
