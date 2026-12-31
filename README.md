# Recognizing the Template: How Repeated Prompts Inflate Reply-Length Prediction for LLM Scheduling

Code, experiment scripts and results for the paper by Berk Burak Tasdemir
(Independent researcher, <tasdemir.berkburak@gmail.com>).

## Layout

- `paper/` — LaTeX source (`paper_corrected.tex`), bibliography, tables, figure
  and the number-check script (`check_numbers.py`). Build with
  `pdflatex` / `bibtex` / `pdflatex` / `pdflatex`.
- `code/` — experiment scripts and run logs from the working directory.
  Includes the aggregation script `all_results.py`, which writes
  `results/all_results.json`.
- `results/` — per-run summary JSON files and prediction arrays (`.npy`)
  for every experiment, plus `all_results.json`.

## What is not included

- Chat data: WildChat-4.8M and LMSYS-Chat-1M must be obtained from their
  providers. No chat text is redistributed.
- Derived data files (`.parquet`, `.npz`, hidden-state arrays), model
  weights, Python environments and Hugging Face caches.
- Upstream predictor code. The three predictors are used as published, at
  pinned commits (see below), and are not relicensed here:

  | Predictor | Repository | Commit |
  |---|---|---|
  | SSJF | https://github.com/James-QiuHaoran/LLM-serving-with-proxy-models | `4b86686` |
  | LTR | https://github.com/hao-ai-lab/vllm-ltr | `13bbf6f` |
  | PARS | https://github.com/SPEAR-UIC/PARS | `fd4e125` |

## Re-running

1. Obtain WildChat-4.8M and LMSYS-Chat-1M from their providers and place
   them where the data scripts expect them (see `code/*_data.py`).
2. Clone the three predictor repositories at the commits above.
3. Install the dependencies in `requirements.txt` plus the predictor
   repositories' own requirements.
4. Run the `code/` scripts in the order given by the run logs; then run
   `python all_results.py` to regenerate `results/all_results.json`.

## Licence

Code in `code/` and `paper/` scripts: MIT (`LICENSE`).
Paper text and tables in `paper/`: CC BY 4.0 (`LICENSE-paper`).
Upstream predictor code remains under its own licences.

## Disclosure

An AI assistant was used only to build test environments and run
experiments; the study idea and design, analysis, and writing are the
author's. Funding: none. Competing interests: the author has a commercial
interest in LLM gateways.
