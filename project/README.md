# Accuracy versus Energy in Retrieval-Augmented Question Answering

ID2223 final project, Group 11 (Rui Zhang). I measure how much GPU energy a small RAG question-answering system
uses per question, and what accuracy that energy buys, when the reader model (Qwen2.5-Instruct 0.5B, 1.5B, 3B),
its precision (FP16 or AWQ 4-bit), the retrieval setting (closed book, dense top-k with k = 1, 3, 5, 10, an
iterative retriever) and the way requests are served (batched or one at a time) change. The 2-page report is
`Project_Group11_Report.pdf`.

## Files

| File | What it is |
|---|---|
| `rag_energy.py` | The experiment. One call evaluates one reader on the whole grid and writes one JSON file. |
| `run_experiments.ipynb` | Kaggle notebook that installs the packages and runs `rag_energy.py` once per reader. |
| `analyze.py` | Tables, Pareto plot, session comparison and CO2 estimates from the JSON files. |
| `results/A`, `results/B` | Raw results of my two Kaggle sessions (one JSON and one log per reader). A: 0.5B and 1.5B; B: 3B, plus 0.5B-FP16 again. |
| `results/pilot` | The 0.5B-FP16 pilot run (a third session), used only for the comparison between sessions. |
| `analysis/` | Output of `analyze.py` on the three folders above; the numbers in the report come from here. |

## Setup that the results come from

* Data: 300 SQuAD v1.1 dev questions over all 48 dev articles (chunks of 3 sentences, 1 sentence overlap), and
  200 HotpotQA distractor questions over the 4,955 paragraphs of 500 questions (one chunk per paragraph). Same
  sampling (seed 42) as in my Lab 2.
* Retrieval: `intfloat/e5-small-v2` embeddings in an in-memory Chroma collection, cosine distance.
* Reader: vLLM 0.34.0, greedy decoding, `dtype=half`, prefix caching off (otherwise repeated runs would reuse
  the KV cache and look cheaper). AWQ models are Qwen's own `Qwen/Qwen2.5-*-Instruct-AWQ`.
* Hardware: Kaggle, 2 x NVIDIA T4 (70 W power limit). Everything runs on GPU 0; GPU 1 stays idle and its energy
  is recorded as a check.
* Energy: NVML's cumulative energy counter of GPU 0 (`nvmlDeviceGetTotalEnergyConsumption`), read before and
  after each run. A run covers the whole answer step: query embedding, vector search and generation. CPU and
  DRAM energy are not measured (the Kaggle VM does not expose RAPL).
* Every configuration runs in three modes: `batch` (all questions in one batched call), `batch50` (first 50
  questions, batched) and `seq50` (the same 50 questions, one request at a time). Each configuration is repeated
  3 times, interleaved over the grid in a different order each time. Runs shorter than 5 s are repeated until
  they last 5 s, and time and energy are divided by the number of passes. Idle power is measured for 30 s
  before and after each reader.

## Running the experiment on Kaggle

1. Create a notebook, *File -> Import Notebook*, and upload `run_experiments.ipynb`.
2. Settings: Accelerator *GPU T4 x2*, Internet on.
3. In the configuration cell, set `RUN` to the readers to run. I used
   `RUN = ["0.5B-FP16", "0.5B-AWQ", "1.5B-FP16", "1.5B-AWQ"]` (session A) and
   `RUN = ["0.5B-FP16", "3B-FP16", "3B-AWQ"]` (session B), about 3 h each, so that no session is close to
   Kaggle's 12 h limit.
4. *Save Version -> Save & Run All (Commit)*. Each reader runs in its own process, so the notebook needs no
   restart after installing the packages.
5. Download `results.zip` from the *Output* tab of the version and unpack it into `results/<session>/`.

Outside Kaggle, one reader can be run directly (the two environment variables make CUDA and NVML number the
GPUs in the same order; on a machine with one GPU they can be left out):

```
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
    python rag_energy.py --model Qwen/Qwen2.5-1.5B-Instruct-AWQ --label 1.5B-AWQ --out results/X/1.5B-AWQ.json
```

The script resumes: runs already in the output file are skipped. For a quick test without vLLM (for example on
Windows) use `--backend hf` with a small grid, e.g.
`--n-squad 16 --n-hotpot 8 --n-sequential 4 --ks 1,3 --idle-seconds 5`. The `hf` backend is much slower and
its energy numbers are not comparable with vLLM's.

## Reproducing the analysis

Needs Python 3 with `numpy`, `pandas` and `matplotlib` (no GPU):

```
python analyze.py results/A results/B results/pilot --out analysis
```

The first folder that contains a reader is used for it in the main tables, so 0.5B-FP16 comes from session A;
its runs in B and in the pilot only appear in `across_sessions.csv`. Outputs:

* `main_batch.csv`: accuracy (EM, F1, lenient accuracy), retrieval recall, energy per question (total, and above
  idle power), time, tokens and Pareto flag for every reader and configuration, batched, mean of 3 repetitions.
* `seq_vs_batch.csv`: the first 50 questions served one at a time versus batched.
* `across_sessions.csv`: the same reader in different Kaggle sessions (different machines).
* `co2.csv`: grams of CO2e per 1,000 questions for three carbon intensities: the US 2018 EPA factor used by
  Strubell et al. (2019), and Ember's 2025 lifecycle values for the world and for Sweden (via Our World in Data).
* `pareto_batch.png` / `.pdf`: accuracy against energy per question, with the Pareto front.
* `checks.txt`: all tables as text, the spread over repetitions, and the checks (idle GPU 1, identical answers
  over repetitions, temperatures, clocks, truncated contexts).

## Credits

The data loading, prompts and answer metrics follow the Lab 2 starter notebook of the course. The sentence
chunker and the dense and iterative retrievers are my own Lab 2 code; the iterative retriever here uses dense
retrieval in every round.
