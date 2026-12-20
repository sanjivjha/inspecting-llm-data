# Companion code for *Inspecting LLM Data: What Did the Model Read?*

One script per chapter. Each recomputes every number printed in its chapter (text and tables) and redraws its figures into `../images/`. Slow steps (embeddings, model scores, MinHash, language detection, corpus-index queries) are cached in `../data/cache_*` and rebuilt when missing.

## Setup

```bash
pip install -r ../requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install --no-deps gliner==0.2.30   # its metadata caps transformers below 5.23; it runs on 5.27.1
python get_data.py        # downloads the public datasets into ../data/
python ch01.py            # then any chapter, in any order
```

| Script | Chapter | Data |
|---|---|---|
| `ch00_front.py` | Start here (the six-stage map) | none |
| `ch01.py` | 1. Which data do you hold? | all six datasets (inventory) |
| `ch02.py` | 2. First look at a text dataset | Dolly 15k, MMLU-Redux notes |
| `ch03.py` | 3. Duplicates and near-duplicates | Dolly 15k, C4 shard |
| `ch04.py` | 4. Reading a corpus | C4 shard, Dolly contexts; FineWeb-Edu classifier; cross-encoder reranker (4.8) |
| `ch05.py` | 5. Instruction, preference and eval sets | Dolly 15k, UltraFeedback, MMLU-Redux, Stanford Alpaca, hermes-function-calling-v1, s1K-1.1 |
| `ch06.py` | 6. Contamination and leakage | GSM8K, MMLU-Redux, C4 shard, Dolly, WikiMIA (scored with Pythia-160m; cached in `../data/cache_mink_pythia160m.npz`, several minutes on a CPU) |
| `ch07.py` | 7. Sensitive content | C4 shard, Dolly, UltraFeedback, Gretel synthetic PII finance; gliner-PII and toxic-bert detectors (downloads the LDNOOBW list C4 used) |
| `ch08.py` | 8. Model outputs, and the decision | MT-Bench human judgments |

Token counts use tiktoken `cl100k_base` unless a line says otherwise. Embeddings use `sentence-transformers/all-MiniLM-L6-v2` on CPU.

Data licenses: Dolly 15k CC BY-SA 3.0; C4 ODC-BY; GSM8K MIT; MMLU-Redux 2.0 CC BY 4.0; UltraFeedback binarized MIT; MT-Bench human judgments CC BY 4.0; WikiMIA MIT; Stanford Alpaca CC BY-NC 4.0 (non-commercial; measured in section 5.3, not for training a commercial model); Pythia-160m Apache 2.0; hermes-function-calling-v1 Apache 2.0; s1K-1.1 MIT; Gretel synthetic_pii_finance_multilingual Apache 2.0; nvidia/gliner-PII NVIDIA Open Model License. The scripts print counts and masked shapes, never contact details; a few print the opening characters of rows chosen for hand reading.
