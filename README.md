# Inspecting LLM Data: What Did the Model Read? (companion code)

Companion code for *Inspecting LLM Data: What Did the Model Read?* by Sanjiv Kumar Jha (a Step by Step book, 2026). Every number and figure in the book is printed by a script here. Script-by-script notes, models and data licenses are in `code/README.md`.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install --no-deps gliner==0.2.30   # gliner's metadata caps transformers below 5.23; it runs fine on 5.27.1
python code/get_data.py      # downloads the public datasets into data/ (not shipped)
python code/ch01.py          # one script per chapter
```

CPU is enough for every script.

Data files are downloaded from their original publishers by `code/get_data.py` and are not redistributed here; see each source's own terms.

## License

Code: MIT (see `LICENSE`). Datasets keep their own licenses; `code/get_data.py` names each source, and its terms apply.
