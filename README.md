# AutoGuide PK

## Quick start (Windows)

1. Install Python 3.10+ and tick "Add Python to PATH".
2. Unzip.
3. Double-click `setup.bat` once (needs internet; the first run downloads about 90 MB).
4. Double-click `run.bat` to use the app.

Notes:

- `.env` contains a working API key for evaluation; it will be revoked after grading.
  Do not share it outside the group.
- Teammates share one key with a daily limit: don't run `eval/run_answer_eval.py`
  at the same time as someone else.
- If the key is missing or the limit is reached, the app still shows the relevant
  manual pages.

What to expect:

- `setup.bat` creates a `.venv` folder inside the project and installs the Python packages
  into it (PyTorch and others). This is a much larger download than the 90 MB model: allow
  10 to 30 minutes and about 2 GB of disk space. It uses the `python` command, or the `py`
  launcher if `python` is not on PATH.
- The 90 MB download is the embedding model, fetched the first time the app starts.
- The first time `run.bat` starts Streamlit, the black window may ask for an email address.
  Press Enter to skip it. The app then opens in the browser at http://localhost:8501.
- To stop the app, close the black window.

## About

A RAG question-answering bot over the owner's manuals of three cars sold in Pakistan:
Suzuki Cultus, Honda Civic and Toyota Corolla. You pick a car, ask a question, and get a
short answer with the manual page numbers it came from.

Course category: *RAG Bot for a Niche Domain*. Only pretrained models and APIs are used;
nothing is trained or fine-tuned, and everything runs on a laptop CPU.

## Method

Each manual is read page by page with PyMuPDF, cleaned (repeated headers and footers,
standalone page numbers and hyphenated line breaks are removed) and cut into overlapping
chunks of about 800 characters (150 overlap), each tagged with its car, page and section.
For every car we build two indexes: a BM25 keyword index and a FAISS index of
`all-MiniLM-L6-v2` sentence embeddings (normalised, so inner product = cosine similarity).
A question is answered by retrieving the top 5 chunks with BM25, dense search, or a hybrid
of both (Reciprocal Rank Fusion, written by hand), and passing them to an LLM on Groq with
a prompt that tells it to answer only from the excerpts, cite page numbers, and reply
"Not found in the manual." otherwise. Two experiments measure this: **Experiment A**
compares the three retrievers with Hit@1, Hit@3, Hit@5 and MRR, and **Experiment B**
compares the LLM alone with RAG on correctness, faithfulness and refusals.

## Documents used

| Car (as sold in Pakistan) | Manual edition actually used | Source website | Pages |
| --- | --- | --- | --- |
| Suzuki Cultus | Maruti Suzuki Celerio owner's manual, March 2026 edition (part no. 99011M81R09-74W), Indian edition. Covers the second-generation Celerio (2021 onwards, K10C engine). | marutisuzuki.com (Arena car manuals page) | 405 (first 283 used) |
| Honda Civic | 2022 Honda Civic Sedan, US edition | techinfo.honda.com | 775 |
| Toyota Corolla | 2016 Toyota Corolla (11th generation), US/Canada edition. The PDF does not print a year; 2016 is inferred from its creation date (July 2015) and engine codes. | toyota.ca | 623 |

**Limitation.** The Pakistani-market manuals are not published online, so we use the
manufacturers' official English manuals for the same models. Pakistani versions can differ
in small details (right-hand drive, trims, units). The bot answers what these manuals say,
and the test set is built from these same manuals, so the evaluation is valid for these
documents.

**Note on the Cultus.** The Pakistani Cultus is a rebadged *first-generation* Celerio
(K10B engine). Maruti Suzuki only publishes the manual of the current *second-generation*
Celerio, so for this car the manual is one generation newer than the car sold in Pakistan.

## Manual setup (Windows)

`setup.bat` does these steps for you; they are listed here for reference.

You need Python 3.10 or newer (built and tested with 3.13). Open PowerShell in the
`autoguide_pk` folder.

1. Create and activate a virtual environment:

   ```powershell
   py -3.13 -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

   If PowerShell refuses to run the activate script, run
   `Set-ExecutionPolicy -Scope Process RemoteSigned` first and try again.

2. Install the packages (this downloads PyTorch, so it takes several minutes):

   ```powershell
   pip install -r requirements.txt
   ```

3. Put the three manuals in `data/manuals/` as `cultus.pdf`, `civic.pdf` and `corolla.pdf`
   (see "Documents used" for the sources).

4. Create your `.env` file and paste your Groq API key into it after `GROQ_API_KEY=`
   (get a key at https://console.groq.com/keys). `.env` is ignored by git; never share it.

   ```powershell
   Copy-Item .env.example .env
   ```

   To use a local Ollama model instead, set `LLM_PROVIDER=ollama` and the two Ollama lines
   shown in `.env.example`.

## How to run

All commands are run from the `autoguide_pk` folder with the virtual environment active.

| What | Command |
| --- | --- |
| Build the chunks and indexes (run once, about 2 minutes) | `python -m src.ingest` |
| Retrieval demo (no API key needed) | `python -m src.retrievers` |
| RAG vs no-RAG demo | `python -m src.pipeline` |
| The app (opens at http://localhost:8501; see "Interface" below) | `streamlit run app.py` |
| Smoke tests (no API key needed) | `python -m pytest` |
| Experiment A: retrieval evaluation | `python -m eval.run_retrieval_eval` |
| Experiment B: answer evaluation (90 LLM calls) | `python -m eval.run_answer_eval` |
| Tables and charts | open `eval/analysis.ipynb` with `jupyter notebook` and run all cells |

The first run downloads the embedding model (about 90 MB) from Hugging Face.

## Interface

The app (`app.py`) is styled as a dark car showroom. It only changes how things look:
every answer still comes from `pipeline.answer(...)`, the same function the evaluation uses.

- **Car cards.** Three clickable cards pick the car. Each car has an accent colour
  (Cultus red, Civic blue, Corolla silver) that the whole page takes on.
- **3D car.** The selected car is shown as a slowly rotating 3D model that you can drag to
  spin. A "3D view" switch replaces it with a still picture if the laptop is slow, and the
  viewer shows the same picture by itself if the browser cannot do 3D (no WebGL).
- **Chat.** One chat history per car. Quick-question chips are coloured like dashboard
  warning lights (amber and red). Answers from the manual appear in a card with the cited
  pages as chips; clicking a chip opens a pop-up manual reader at that page, so the answer
  can be checked against its source. The reader has Previous and Next buttons and a page
  box, so the whole manual can be read from there. (Each page is drawn from the PDF in
  `data/manuals` with PyMuPDF.) "Not found in the manual." appears as a neutral grey card.
- **No-key fallback.** If the language model cannot be reached (no API key, invalid key,
  rate limit or no internet), the app does not stop. It shows the top 5 retrieved passages
  (car, page number, text) under the note "Answer generation unavailable (reason) - showing
  the most relevant manual pages." Retrieval and Engineer mode need no key at all.
- **Engineer mode.** The sidebar (the `»` button at the top left) holds the controls for
  the viva demo: the retriever (BM25 / Dense / Hybrid; Dense is the default because it
  scored best in Experiment A), the "Use RAG" switch (off = the LLM alone), the top 5
  retrieved passages of the last answer, and a "Retrieval confidence" gauge.
- **About the gauge.** It shows the retriever's raw score for its top passage (BM25 score,
  cosine similarity or RRF score) against a full-scale value for that retriever. It is not
  a probability and does not say whether the answer is correct.

### How the look is built

- Colours and fonts are set in Streamlit's theme, in `.streamlit/config.toml`.
- Everything the theme cannot do is in one file, `static/style.css`. `app.py` sets a single
  CSS variable, `--accent`, to the selected car's colour.
- The 3D view is Google's `<model-viewer>` web component. `app.py` fills in the small page
  `static/viewer.html` with the selected car and shows it in an iframe. The page only
  changes when the car changes, so the model does not reload when a question is asked.

### Static files (works offline)

`[server] enableStaticServing = true` in `.streamlit/config.toml` makes Streamlit serve the
`static/` folder at `/app/static/...`. The font, the CSS, the 3D viewer script, the car
models and the pictures are all loaded from there, so the interface needs no internet
connection. Only the call to the Groq API does.

```
static/style.css            the showroom look
static/viewer.html          the 3D viewer page (filled in by app.py)
static/js/                  model-viewer.min.js
static/fonts/               Rajdhani heading font
static/models/              cultus.glb, civic.glb, corolla.glb (small versions used by the app)
static/models/raw/          the original downloads (not needed to run the app)
static/img/                 still picture of each car, steering-wheel icon
```

### Third-party files and credits

| File | What | Author | Licence |
| --- | --- | --- | --- |
| `static/models/cultus.glb` | "2024 Suzuki Celerio GL" (representative model: second-generation Celerio) | Ddiaz Design, [Sketchfab](https://sketchfab.com/3d-models/2024-suzuki-celerio-gl-9a399ea7792d4fd28c2b34d525ff91b1) | CC BY-NC-SA 4.0 |
| `static/models/civic.glb` | "Honda Civic Sedan Touring US 2022" | Nieve5677, [Sketchfab](https://sketchfab.com/3d-models/honda-civic-sedan-touring-us-2022-35cbd73adbe8411b80bdeeaa4f3cd151) | CC BY 4.0, as stated by the uploader |
| `static/models/corolla.glb` | "toyota-corolla-e170-2017" | Blender Boy, [Sketchfab](https://sketchfab.com/3d-models/toyota-corolla-e170-2017-d87af59849814c5cb35a0c233f2c2f19) | CC BY-SA 4.0 |
| `static/js/model-viewer.min.js` | `<model-viewer>` 4.4.0 | Google | Apache 2.0 |
| `static/fonts/Rajdhani-*.ttf` | Rajdhani font | Indian Type Foundry | SIL Open Font License 1.1 |

All three models were changed for this project: simplified and compressed with
`gltf-transform`, and repainted in the car's accent colour. The Civic model was also
rotated, scaled and given colours, because the download is a single grey shape. The script
`tools/prepare_models.py` does all of this (it needs Node.js; run
`python tools/prepare_models.py`). The models are used here for a non-commercial course
project. The Civic model's number plate reads "HUM3D", a commercial model shop, so its
CC BY label may not be reliable; do not redistribute it without checking.

## Evaluation workflow

1. **Verify the test set.** `eval/questions.csv` has 45 questions (15 per car: 12 answerable,
   3 unanswerable). Check each row against the PDF and set `verified` to `yes`. Both
   evaluation scripts print a warning while any row is unverified.
2. **Run Experiment A:** `python -m eval.run_retrieval_eval`. A hit means that a retrieved
   chunk comes from one of the question's gold pages.
3. **Run Experiment B:** `python -m eval.run_answer_eval`. It will not overwrite an existing
   `results/answers.csv` (which may hold your scores) unless you add `--overwrite`.
4. **Score by hand.** In `results/answers.csv` fill in `no_rag_score` and `rag_score`
   (0 = wrong, 1 = partly correct, 2 = correct) and `rag_faithful` (yes / no: is the RAG
   answer supported by the pages it cites?). Refusals are counted automatically.
5. **Run the notebook** `eval/analysis.ipynb` to get the final tables, the two bar charts
   and the list of failed questions.

## Where the results are saved

| File | Contents |
| --- | --- |
| `results/retrieval_results.csv` | Experiment A: one row per question and retriever, with the retrieved pages, Hit@1/3/5 and reciprocal rank |
| `results/answers.csv` | Experiment B: the no-RAG and RAG answer for every question, cited pages, refusal flags and the columns for manual scores |
| `results/chart_retrieval.png` | Bar chart: Hit@k and MRR by retriever (written by the notebook) |
| `results/chart_correctness.png` | Bar chart: average correctness, no-RAG vs RAG (written by the notebook once scores are filled in) |

## Page numbers

Page numbers in answers and in `gold_pages` are **PDF page numbers** (the number your PDF
viewer shows, starting at 1), not the numbers printed on the pages. The three manuals print
page numbers in different styles (for example `154`, `2-34`), so the PDF page number is the
one consistent choice, and it lets you jump straight to the page in any PDF viewer. Note
that the manuals' own cross-references in the text (such as "P. 333") use printed numbers.

## What ingestion does to the text

- skips table-of-contents and index pages (pages with many dotted lines like `Flat tire .... 512`)
- stops reading the Cultus PDF at page 283, because the rest is a list of Indian dealer addresses
- removes header and footer lines that repeat at the top or bottom of pages, and uses the
  header as the chunk's `section`
- removes standalone page numbers, joins words hyphenated across a line break, and collapses whitespace
- chunks each page on its own, so every chunk belongs to exactly one page

## Files

```
config.py                 paths, car list, chunk size, top_k, RRF settings
app.py                    Streamlit app (showroom interface)
.streamlit/config.toml    theme, static file serving, local-only server
static/                   CSS, fonts, 3D viewer and car models (see "Interface")
tools/prepare_models.py   one-off script that shrinks and repaints the 3D models
src/ingest.py             extract -> clean -> chunk -> tag -> build indexes
src/retrievers.py         bm25_search, dense_search, hybrid_search (RRF)
src/generator.py          prompt templates, call_llm, answer_with_rag, answer_without_rag
src/pipeline.py           answer(question, car, retriever="hybrid", use_rag=True)
eval/questions.csv        the test set
eval/run_retrieval_eval.py, eval/run_answer_eval.py, eval/analysis.ipynb
tests/test_smoke.py       index loads, search returns 5 chunks, RRF order, no-key fallback
setup.bat, run.bat        one-click setup and start on Windows (see "Quick start")
data/manuals/             the three PDFs
data/processed/chunks.jsonl   one chunk per line: id, car, page, section, text
indexes/                  <car>.faiss and <car>_bm25.pkl (created by ingestion)
results/                  evaluation output
```
