# Natural Disaster Intelligence Platform

University Information Retrieval project. A multi-page Streamlit app over the **40 source documents**
(8 per category) on earthquakes, floods, hurricanes & tornadoes, wildfires and volcanic eruptions.

Stack: Python 3, Streamlit, Sentence Transformers (`all-MiniLM-L6-v2`, 384-d), ChromaDB `PersistentClient`,
Scikit-learn, Pandas, Plotly, NetworkX, python-dotenv.

## Quick start (local)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/build_index.py      # optional: a ready-made vector_store/ is already included
streamlit run app.py
```

The first run downloads the embedding model (about 90 MB) and needs internet once.
Open http://localhost:8501.

## Run in Google Colab

```python
# 1) upload/unzip the project (or mount Drive and cd into it)
%cd /content/natural_disaster_platform
!pip install -q -r requirements.txt
!python scripts/build_index.py
!python tests/smoke_test.py
# 2) start Streamlit through a tunnel
!pip install -q pyngrok
from pyngrok import ngrok
ngrok.set_auth_token("YOUR_NGROK_TOKEN")      # free token from ngrok.com
import subprocess; subprocess.Popen(["streamlit","run","app.py","--server.port","8501","--server.headless","true"])
print(ngrok.connect(8501))
```
Alternative without ngrok: `!npx localtunnel --port 8501` (the password is the output of `!curl ipv4.icanhazip.com`).

## Using your own documents / Google Drive

The documents are already in `data/documents/<Category>/` (the original DOCX files, same IDs and filenames).
To use your converted TXT files instead (e.g. `/content/drive/MyDrive/Processed_Documents`), arrange them in
sub-folders `Earthquakes`, `Floods`, `Hurricanes_Tornadoes`, `Wildfires`, `Volcanic_Eruptions`, then set
`DOCUMENTS_DIR=/path/to/that/folder` in `.env` and run `python scripts/build_index.py`.
Document IDs are assigned per category in file order (EQ-01 ... VE-08).

## Safety Assistant and API keys

Copy `.env.example` to `.env` and set `GEMINI_API_KEY` or `OPENAI_API_KEY` (never commit `.env`).
Without a key the assistant runs in **retrieval-only** mode and shows the relevant passages.
If the passages are not relevant enough, it says the documents do not contain enough information.

## Sample test queries

See `tests/sample_queries.txt`. Run the automated check with `python tests/smoke_test.py`.

## Notes on accuracy

- Search results are deterministic: same query, same ranking.
- Re-running `build_index.py` never duplicates data (documents are upserted by ID; a hash skips unchanged corpora).
- Disaster Explorer, Comparison and Knowledge Explorer only show text taken from the documents (grouped by section
  heading and document title). Key terms are TF-IDF terms, not generated facts.
- The Analytics evaluation table (P@5, R@5, MAP, MRR) holds the **reference values from your Colab experiment**
  and is labelled as such. It is not recomputed live, because the Colab relevance judgments (D1..D40) use
  different document IDs than this app.
- Your earlier Colab work is kept in `docs/original_colab_notebook.ipynb`.
