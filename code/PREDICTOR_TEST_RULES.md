# Published-predictor test: rules fixed before any score was seen (2026-12-30)

Predictors: SSJF BERT regression (4b86686), LTR OPT-125M ListMLE (13bbf6f), PARS BERT pairwise (fd4e125).
Model classes, losses, learning rates and epochs come from each repository.

Data: WildChat-4.8M, first message and first reply, one LLM as in the papers: gpt-4o-2024-08-06, the most common model in the log.
Template = same first 60 normalized characters. Repeated conversation ids removed.

Design: rank templates by size and deal them alternately into halves A and B; other chats go to a half at random.
Test = 2,000 chats from one half. Three training sets of 8,000 chats, never containing a test chat:
- random: from everything
- user: from everything, minus any IP address in the test set
- template: only from the other half, so no test template appears in training
Then swap halves. Same test chats and same training size in all three arms.

Primary score: Kendall's tau between predicted and true reply length, averaged over both halves.
Rule: GO if at least two of three predictors have tau(template) at least 25% below tau(random). Otherwise DROP.
Also reported: each paper's own metric, the user arm, and test chats with and without a common template (>=100 chats).

Changes from the papers: SSJF's 1-512 token filter is applied to SSJF only. LTR input is cut from 2,048 to 512 tokens, and its batch of 64
is kept. PARS uses 10 pairs per prompt instead of 50. These are for memory and time, and are the same in every arm.

## Amendment 1 (2026-12-30, after one SSJF score was seen: random arm, half A, tau 0.079)
That run was invalid: it predicted 67 tokens for nearly every chat. Kept in results_invalid/, not used. Fixes, the same in every arm:
SSJF targets are standardized for training and converted back; SSJF keeps the last 512 tokens, as its repository does; all predictors score in
full precision. A predictor whose random-arm tau is below 0.2 counts as "did not learn" and cannot count toward GO. The GO/DROP rule is unchanged.

## Second dataset: LMSYS-Chat-1M (fixed before any of its rows were read, 2026-12-30)
One LLM: vicuna-13b (SSJF's default). First message and first reply. 60,000 random chats, repeated ids removed. Reply length in tokens
from the vicuna tokenizer. Template = same first 60 normalized characters, common = 100 or more chats in the full dataset.
Same training code, sizes, halves and scores. No user arm, because the data has no user field.
GENERALIZES if at least two of three predictors drop 25% or more. Otherwise the paper is about WildChat only, and this result is reported.
