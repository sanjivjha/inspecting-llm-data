# Inspecting LLM Data: What Did the Model Read? (companion code)

Companion code for *Inspecting LLM Data: What Did the Model Read?* by Sanjiv Kumar Jha (a Step by Step book, 2026). Every number and figure in the book is printed by a script here.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python code/get_data.py      # if the book uses downloaded data; data is not shipped
python code/ch01.py          # one script per chapter
```

CPU is enough for every script.

Data files are downloaded from their original publishers by `code/get_data.py` and are not redistributed here; see each source's own terms.

## Notes from the code folder

# Companion code for *What Did the Model Read?*

One script per chapter. Each recomputes every number printed in its chapter (text and tables) and redraws its figures into `../images/`. Slow steps (embeddings, model scores, MinHash, language detection, corpus-index queries) are cached in `../data/cache_*` and rebuilt when missing.

## Setup

```bash
pip install pandas numpy scipy matplotlib pyarrow tiktoken \
    datasketch lingua-language-detector sentence-transformers \
    scikit-learn statsmodels torch transformers gliner rank-bm25
python get_data.py        # downloads the public datasets into ../data/
python ch01.py            # then any chapter, in any order
```

| Script | Chapter | Data |
|---|---|---|
| `ch00_front.py` | Start here (the six-stage map) | none |
| `ch01.py` | 1. Which data do you hold? | all six datasets (inventory) |
| `ch02.py` | 2. First look at a text dataset | Dolly 15k, MMLU-Redux notes |
| `ch03.py` | 3. Duplicates and near-duplicates | Dolly 15k, C4 shard |
| `ch04.py` | 4. Reading a corpus | C4 shard, Dolly contexts |
| `ch05.py` | 5. Instruction, preference and eval sets | Dolly 15k, UltraFeedback, MMLU-Redux, Stanford Alpaca |
| `ch06.py` | 6. Contamination and leakage | GSM8K, MMLU-Redux, C4 shard, Dolly, WikiMIA (scored with Pythia-160m; cached in `../data/cache_mink_pythia160m.npz`, several minutes on a CPU) |
| `ch07.py` | 7. Sensitive content | C4 shard, Dolly, UltraFeedback (downloads the LDNOOBW list C4 used) |
| `ch08.py` | 8. Model outputs, and the decision | MT-Bench human judgments |

Token counts use tiktoken `cl100k_base` unless a line says otherwise. Embeddings use `sentence-transformers/all-MiniLM-L6-v2` on CPU.

Data licenses: Dolly 15k CC BY-SA 3.0; C4 ODC-BY; GSM8K MIT; MMLU-Redux 2.0 CC BY 4.0; UltraFeedback binarized MIT; MT-Bench human judgments CC BY 4.0; WikiMIA MIT; Stanford Alpaca CC BY-NC 4.0 (non-commercial; measured in section 5.3, not for training a commercial model); Pythia-160m Apache 2.0. The scripts print counts and masked shapes, never contact details; a few print the opening characters of rows chosen for hand reading.

## License

Code: MIT (see `LICENSE`). Datasets keep their own licenses; `code/get_data.py` names each source, and its terms apply.
