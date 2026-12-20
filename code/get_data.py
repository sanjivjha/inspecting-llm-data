"""Download the public datasets used in 'Inspecting LLM Data: What Did the Model Read?' into ../data/.

Run once:  python get_data.py
"""
import json
import os
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
os.makedirs(os.path.join(DATA, "mmlu_redux"), exist_ok=True)
HF = "https://huggingface.co/datasets/"

FILES = {
    "dolly.jsonl": "databricks/databricks-dolly-15k/resolve/main/"
                   "databricks-dolly-15k.jsonl",
    "c4_val_00.json.gz": "allenai/c4/resolve/main/en/"
                         "c4-validation.00000-of-00008.json.gz",
    "gsm8k_train.parquet": "openai/gsm8k/resolve/main/main/"
                           "train-00000-of-00001.parquet",
    "gsm8k_test.parquet": "openai/gsm8k/resolve/main/main/"
                          "test-00000-of-00001.parquet",
    "uf_test_prefs.parquet": "HuggingFaceH4/ultrafeedback_binarized/"
                             "resolve/main/data/"
                             "test_prefs-00000-of-00001.parquet",
    "mtb_human.parquet": "lmsys/mt_bench_human_judgments/resolve/main/"
                         "data/human-00000-of-00001-25f4910818759289"
                         ".parquet",
    "mtb_gpt4_pair.parquet": "lmsys/mt_bench_human_judgments/resolve/"
                             "main/data/gpt4_pair-00000-of-00001-"
                             "c0b431264a82ddc0.parquet",
    "wikimia32.parquet": "swj0419/WikiMIA/resolve/main/data/"
                         "WikiMIA_length32-00000-of-00001-"
                         "6d31a92f6d59bcdc.parquet",
    "alpaca.parquet": "tatsu-lab/alpaca/resolve/main/data/"
                      "train-00000-of-00001-a09b74b3ef9c3b56.parquet",
    "hermes_fc_singleturn.json": "NousResearch/hermes-function-calling-v1/"
                                 "resolve/main/func-calling-singleturn.json",
    "s1k11.parquet": "simplescaling/s1K-1.1/resolve/main/data/"
                     "train-00000-of-00001.parquet",
    "gretel_pii_en_test.parquet": "gretelai/synthetic_pii_finance_"
                                  "multilingual/resolve/main/data/"
                                  "English_test-00000-of-00001.parquet",
}


def fetch(url, dst):
    if os.path.exists(dst):
        print("have", os.path.basename(dst))
        return
    print("downloading", url)
    urllib.request.urlretrieve(url, dst)


for name, path in FILES.items():
    fetch(HF + path, os.path.join(DATA, name))

# MMLU-Redux 2.0: one Arrow file per subject
api = "https://huggingface.co/api/datasets/edinburgh-dawg/mmlu-redux-2.0/tree/main"
with urllib.request.urlopen(api) as r:
    subjects = [x["path"] for x in json.load(r) if x["type"] == "directory"]
for s in subjects:
    fetch(HF + "edinburgh-dawg/mmlu-redux-2.0/resolve/main/"
          + s + "/data-00000-of-00001.arrow",
          os.path.join(DATA, "mmlu_redux", s + ".arrow"))

print("done:", sorted(os.listdir(DATA)))
