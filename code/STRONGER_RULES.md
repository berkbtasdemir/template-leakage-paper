# New tests to strengthen the reply-length paper. Fixed 2026-12-30, before any of them was run.
Data: the WildChat sample of 60,000 chats. "Loss" = relative fall in Kendall's tau from random to new-template training, mean of both halves.

A. A FEW EXAMPLES (separates recognition from a changed training mix). First split. Take the new-template training set (8,000) and swap in k real chats
   from each common template of the test half (never test chats), replacing k random rows each. k = 1 and 5. SSJF and LTR.
   SUPPORTED if k = 5 wins back at least half of the loss for both predictors. Report the share of training rows changed.
B. OTHER AI MODEL, AND A PREDICTOR THAT READS ITS INTERNAL STATE. Qwen2.5-1.5B-Instruct answers 12,000 of the chats (temperature 1, at most 512 new
   tokens, prompts up to 1,024 tokens). Train 4,000, test 1,000 per half. Predictors: ridge regression on the served model's hidden state at the last
   prompt token (a simple stand-in for TRAIL/LEAP, not their code; layer and penalty picked on a random tenth of training), SSJF and LTR as before.
   GENERALIZES if at least two of the three lose 25% or more. Report the hidden-state predictor on its own either way.
C. OTHER TEMPLATE RULES. SSJF, first-split procedure, templates matched on the first 30 and the first 200 characters.
   ROBUST if the loss is at least 25% under both.
D. A CHEAP REMEDY. In time order, keep a running mean of finished replies for each opening and blend it with the trained model:
   (n * template mean + m * model) / (n + m), on log length, m = 1. LTR scores are first mapped to lengths by rank on the training lengths.
   USEFUL if, on the past-to-future test, the blend beats the frozen model by at least 10% in tau for both SSJF and LTR.
   Also report the running mean alone, m = 0.3, 3 and 10, and delays before a finished reply can be used. SageSched already predicts from similar past
   requests, so the idea of using history is not ours.
All results are reported, whatever they show.

## D result (2026-12-30): USEFUL. SSJF 0.388 -> 0.503 (+30%), LTR 0.544 -> 0.641 (+18%) with m = 1 and no delay.
Added after seeing that result (exploratory): the same blend on all five template splits and PARS, plus queue savings and resampling ranges (n_blend5.py).

## C result (2026-12-30): NOT ROBUST by the rule
SSJF loss: 50.4% with 30 characters (halves 32.1 / 67.8), 23.5% with 200 characters (halves 28.2 / 18.0), against 41.9% with 60. The 200-character rule misses
the 25% bar. It treats prompts that share their first 60 characters but differ before character 200 as different templates. Report this.

RESULT A (2026-12-30): SUPPORTED. First split, mean of two halves, Kendall's tau.
  SSJF: new-template .363, +1 example .442, +5 examples .536, random .625. Loss won back: 30% (k=1), 66% (k=5). Halves at k=5: 69%, 62%.
  LTR : new-template .466, +1 example .514, +5 examples .628, random .673. Loss won back: 23% (k=1), 78% (k=5). Halves: 78%, 78%.
  Training rows changed: 1.0-1.1% (k=1), 4.6-5.3% (k=5); 77-87 templates per half. The training mix is otherwise the same,
  so most of the loss comes from not having seen the templates, not from a changed mix. One split only.


RESULT B (2026-12-30): GENERALIZES by the rule (2 of 3 lose 25% or more). Qwen2.5-1.5B-Instruct, one split, mean of two halves, Kendall's tau.
  SSJF : random .540, new-template .315, loss 41.8% (halves 40.4, 43.1)
  LTR  : random .541, new-template .329, loss 39.2% (halves 45.3, 32.2)
  Ridge on the served model's hidden state: random .602, new-template .526, loss 12.6% (halves 12.9, 12.3). It misses the bar on its own.
  Hidden-state loss on common-template chats 20.4% (halves 29.5, 10.2), on other chats 2.4%. 12.8% and 22.6% of test replies hit the 512-token limit
  for LTR and ridge; SSJF drops them. Report the hidden-state result next to the others.
