# Reviewer attacks and the test that answers each (fixed 2026-12-30, before any of these were run)

Known so far: WildChat, one split. SSJF drops 42%, LTR (NeurIPS 2024) 31%, PARS unfinished. Ordinary chats: no drop (SSJF), 7% (LTR).

1. "Only WildChat." -> Same three-arm test on LMSYS-Chat-1M, the data these tools were built on. One LLM (vicuna-13b, the SSJF default).
   Claim generalizes if at least two of three predictors drop 25% or more there. If not, the paper is about WildChat and says so.
2. "One lucky split." -> Four more template splits for SSJF and LTR. Report all of them and the range over splits, not only over chats.
3. "The predictor did learn; you just made the test harder." -> Lookup baseline: predict the average reply length of training chats with
   the same first 60 characters. If plain lookup gets at least 80% of a predictor's random-split score on templated chats, memory is enough
   to explain most of that score.
4. "Real services see repeated prompts, so random splits are fair." -> Train on the past, test on the future, with and without the test
   chats' templates in training. Report both. If past-to-future scores match the random split, say plainly that random splits suit that use.
5. "Does it matter in practice?" -> Simulate one server queue ordered by predicted length. Compare the waiting time saved over
   first-come-first-served under each split.
6. "Your 60-character rule is arbitrary." -> Repeat the measurement of shared openings at 30, 60, 100 and 200 characters.
7. "You changed the original setups." -> List every change; rerun SSJF at a larger training size.
8. "Already known." -> Related work must name arXiv 2605.29018 (templates in WildChat) and 2510.06552 (deduplicated, split by user).

Negative answers are reported the same way as positive ones.

## Added 2026-12-30 after LMSYS missed the 25% rule, before this test was run: does the drop follow the amount of repetition?
Prompted by the LMSYS result, so it is a follow-up, not part of the original plan. WildChat only, SSJF and LTR, split seed 1.
Fix the share of common-template chats at 0, 20, 40 and 60 percent, in training (8,000) and in the test (2,000) alike. Arms: random, template.
SUPPORTED if, for both predictors, the drop averaged over both halves rises at every step AND is under 10% at share 0. Otherwise NOT supported.
Limit: part of any rise is arithmetic, because templated chats already drop more. The test shows size and shape, not a new mechanism.

### Result (2026-12-30): SUPPORTED for both predictors
Drop at 0/20/40/60 percent templated: SSJF 2.5/15.2/28.9/39.2; LTR 0.9/16.6/30.4/41.8. One split seed, one training run per setting.

## Attack 7, fixed before running (2026-12-30): SSJF with 20,000 training chats instead of 8,000
20,000 is about the most the template split allows (one half holds 21,985). Same test chats as the first split. Arms: random, template.
HOLDS if the drop averaged over both halves is still 25% or more. If it is smaller, the paper says more data shrinks the problem, and by how much.
