# AI/ML Study Assistant (RAG)

Ask a question about AI or machine learning and get an answer grounded in open study notes, with citations to the exact document, section and chunk. Everything runs locally: embeddings on CPU, a Chroma vector store, and an LLM served by [Ollama](https://ollama.com).

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline: notebooks/rag_pipeline.ipynb"]
        D[PDF and Markdown notes] --> C[Clean and chunk] --> E[MiniLM embeddings] --> V[(Chroma store + config.json)]
    end
    subgraph Online["Online"]
        U[User] --> S[Streamlit :8501]
        S -->|POST /query| A[FastAPI :8000]
        A --> R[Hybrid retrieval<br/>dense + BM25]
        R --> T{Similar enough?}
        T -->|no| X[Refuse: I don't know]
        T -->|yes| P[Prompt with numbered passages] --> L[Ollama LLM] --> G[Check citations]
        G --> S
        X --> S
    end
    V --> R
```

## Tech stack

| Layer | Choice |
|---|---|
| Document parsing | pypdf, custom Markdown cleaner |
| Embeddings | `all-MiniLM-L6-v2` on ONNX Runtime (through Chroma, no PyTorch needed) |
| Vector store | Chroma, persisted to disk, cosine distance |
| Retrieval | Hybrid: embeddings + BM25 (light stemming), merged with reciprocal rank fusion |
| LLM | Ollama, `llama3.2:3b` by default |
| Backend | FastAPI, Pydantic, Uvicorn |
| Frontend | Streamlit |
| Tests | pytest with FastAPI `TestClient` |

## Project structure

```
├── notebooks/rag_pipeline.ipynb   # load, chunk, embed, retrieve, evaluate, export
├── scripts/download_data.py       # fetches the corpus at pinned commits
├── backend/
│   ├── app/                       # main.py, api/routes, core, schemas, services, utils
│   ├── data/vector_store/         # produced by the notebook
│   ├── tests/test_query.py
│   ├── requirements.txt
│   ├── .env.example
│   └── Dockerfile
├── frontend/                      # app.py, styles.py, api_client.py, .streamlit/, .env.example, requirements.txt
├── docs/                          # evaluation results, screenshots
└── requirements.txt               # notebook dependencies
```

## Data

| Collection | Used | License |
|---|---|---|
| [Stanford CS229 cheatsheets](https://github.com/afshinea/stanford-cs-229-machine-learning) by Afshine and Shervine Amidi | 6 English PDFs | MIT |
| [Microsoft AI-For-Beginners](https://github.com/microsoft/AI-For-Beginners) | 30 English lesson notes (Markdown) | MIT, Copyright (c) Microsoft Corporation |

The raw documents are not committed. `scripts/download_data.py` downloads them into `data/raw/` at fixed commits. The compiled "super cheatsheet" (duplicate content), setup pages, labs and assignments are excluded. The vector store (under 10 MB) contains text excerpts from these sources and is committed so the app runs without rebuilding.

## Setup

**Requirements:** Python 3.10 or newer, Git, [Ollama](https://ollama.com/download), about 4 GB of free disk space. Internet access is needed on the first run to download the embedding model (about 80 MB) and the LLM (about 2 GB).

### 1. Clone and install

```bash
git clone https://github.com/Sahar-Elgebaly/rag-assistant-app-iti.git
cd rag-assistant-app-iti
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt -r backend/requirements.txt -r frontend/requirements.txt
ollama pull llama3.2:3b
```

Make sure Ollama is running (the desktop app, or `ollama serve`).

### 2. (Optional) Rebuild the vector store and re-run the evaluation

Do this before starting the backend.

```bash
python scripts/download_data.py
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 notebooks/rag_pipeline.ipynb
```

Or open the notebook with `jupyter notebook` and choose **Kernel → Restart & Run All**.

### 3. Start the backend (terminal 1)

```bash
cd backend
cp .env.example .env            # Windows: copy .env.example .env
uvicorn app.main:app --reload
```

Swagger UI: <http://localhost:8000/docs>

### 4. Start the frontend (terminal 2, with the virtual environment activated)

```bash
cd frontend
cp .env.example .env            # Windows: copy .env.example .env
streamlit run app.py
```

Open <http://localhost:8501>.

### Tests

```bash
cd backend
pytest
```

The tests replace Ollama with a fake client, so they run without it.

### Docker (backend only)

```bash
docker build -t rag-backend backend
docker run --rm -p 8000:8000 --add-host=host.docker.internal:host-gateway rag-backend
```

On Linux, Ollama must also listen outside localhost (`OLLAMA_HOST=0.0.0.0 ollama serve`); only do this on a trusted network.

## Environment variables

| Variable | File | Default | Purpose |
|---|---|---|---|
| `VECTOR_STORE_DIR` | backend/.env | `data/vector_store` | Vector store folder (relative to `backend/`) |
| `OLLAMA_BASE_URL` | backend/.env | `http://localhost:11434` | Ollama server |
| `OLLAMA_MODEL` | backend/.env | `llama3.2:3b` | LLM to use (also read by the notebook) |
| `OLLAMA_TIMEOUT` | backend/.env | `300` | Seconds to wait for the LLM |
| `TOP_K` | backend/.env | `6` (from the notebook) | Passages given to the LLM |
| `MIN_SIMILARITY` | backend/.env | `0.30` | Below this, the question is refused |
| `CORS_ORIGINS` | backend/.env | `http://localhost:8501,http://127.0.0.1:8501` | Allowed frontend origins |
| `LOG_LEVEL` | backend/.env | `INFO` | Log verbosity |
| `API_BASE_URL` | frontend/.env | none (required) | Backend URL |
| `API_TIMEOUT` | frontend/.env | `320` | Seconds the frontend waits |

## API reference

### `GET /health`

```bash
curl http://localhost:8000/health
```

```json
{"status": "ok", "chunks": 471, "llm_model": "llama3.2:3b", "llm_available": true}
```

`status` is `degraded` when Ollama or the model is unavailable.

### `POST /query`

Body: `{"question": string}` (3 to 1000 characters).

```bash
curl -X POST http://localhost:8000/query -H "Content-Type: application/json" -d "{\"question\": \"How does k-means clustering work?\"}"
```

(In Windows PowerShell, use `curl.exe` or the Swagger UI.)

Response shape:

```json
{"answer": "... [1]", "sources": ["[1] cs229/cheatsheet-unsupervised-learning.pdf (page 1), chunk 003"]}
```

| Status | Meaning |
|---|---|
| 200 | Answer, or a refusal with an empty `sources` list |
| 422 | Invalid input |
| 503 | Ollama or the model is unavailable |

## Evaluation results

Updated automatically by the notebook. The first run is kept in [docs/evaluation_baseline.md](docs/evaluation_baseline.md). Full table, retriever comparison and chunk-size experiment: [docs/evaluation_results.md](docs/evaluation_results.md).

<!-- EVAL:START -->
- Corpus: 36 documents, 471 chunks
- Retrieval hit rate@6: **1.00**, MRR: **0.90** (12 answerable questions)
- Passage-level evidence recall@6: **1.00**
- Answers judged correct: **14/15** with `llama3.2:3b`

| # | question | retrieved source (top 1) | context relevant | answer | correct? |
|---|---|---|---|---|---|
| 1 | What is the role of positional encoding in transformers? | AI-For-Beginners/lessons/5-NLP/18-Transformers/README.md#006 | yes | The role of positional encoding in transformers is to augment the sequence of tokens with a sequence of token positions, and then mix the token position with... | correct |
| 2 | What is the difference between a discriminative model and a generative model? | AI-For-Beginners/lessons/4-ComputerVision/10-GANs/README.md#001 | yes | A discriminative model directly estimates P(y\|x), whereas a generative model estimates P(x\|y) to deduce P(y\|x) [4]. Generative models aim to learn probabilit... | correct |
| 3 | How does the k-means clustering algorithm work? | cs229/cheatsheet-unsupervised-learning.pdf#004 | yes | The k-means clustering algorithm works as follows:  1. Initialize the cluster centroids μ1, μ2, ..., μk ∈ Rn randomly. 2. For each data point x(i), find the ... | correct |
| 4 | What are precision and recall? | AI-For-Beginners/lessons/4-ComputerVision/11-ObjectDetection/README.md#005 | yes | Precision and recall are metrics used to assess the performance of a classification model.  Precision is the ratio of true positives (TP) to the sum of true ... | correct |
| 5 | What is dropout and why is it used in neural networks? | AI-For-Beginners/lessons/4-ComputerVision/08-TransferLearning/TrainingTricks.md#007 | yes | Dropout is a technique that removes a certain percentage of random neurons during training, typically 10%-50%. [1] It is implemented as a layer with one para... | correct |
| 6 | How do the generator and discriminator work in a GAN? | AI-For-Beginners/lessons/4-ComputerVision/10-GANs/README.md#006 | yes | The generator takes a random vector and produces an image as a result [2]. The discriminator takes an image and tells whether it is a real image or a generat... | correct |
| 7 | What is an autoencoder used for? | AI-For-Beginners/lessons/4-ComputerVision/09-Autoencoders/README.md#002 | yes | An autoencoder is used for learning efficient codings of unlabeled data, and its main goal is to reconstruct the original image [1]. Autoencoders are especia... | correct |
| 8 | What does Bayes' rule state? | cs229/cheatsheet-supervised-learning.pdf#011 | yes | Bayes' rule states that for events A and B such that P (B) > 0, we have: P (A\|B) = P (B\|A)P (A) P (B) [2]  This is an extended form of Bayes' rule, which is ... | incorrect |
| 9 | How is the perceptron trained? | AI-For-Beginners/lessons/3-NeuralNetworks/03-Perceptron/README.md#007 | yes | The perceptron is trained using the gradient descent method, which updates the weights according to the formula: w(t+1) = w(t) - η ∇E(w), where η is the lear... | correct |
| 10 | What is the difference between semantic segmentation and instance segmentation? | AI-For-Beginners/lessons/4-ComputerVision/12-Segmentation/README.md#001 | yes | Semantic segmentation and instance segmentation are two types of segmentation algorithms that differ in their approach to classifying pixels in an image.   S... | correct |
| 11 | What are word embeddings such as Word2Vec? | AI-For-Beginners/lessons/5-NLP/14-Embeddings/README.md#004 | yes | Word embeddings, such as Word2Vec, are a way to represent words as vectors in a high-dimensional space, where similar words are mapped to nearby points [1]. ... | correct |
| 12 | What is an expert system and what are its main components? | AI-For-Beginners/lessons/2-Symbolic/README.md#013 | yes | An expert system is a computer system that was designed to act as an expert in some limited problem domain. [1] It is based on a knowledge base extracted fro... | correct |
| 13 | What is the boiling point of liquid nitrogen? | AI-For-Beginners/lessons/3-NeuralNetworks/05-Frameworks/README.md#009 | out of scope | I don't know based on the provided documents. | correct |
| 14 | Who won the 2022 FIFA World Cup? | cs229/cheatsheet-machine-learning-tips-and-tricks.pdf#004 | out of scope | I don't know based on the provided documents. | correct |
| 15 | How do I bake a sourdough bread? | AI-For-Beginners/lessons/3-NeuralNetworks/03-Perceptron/README.md#010 | out of scope | I don't know based on the provided documents. | correct |
<!-- EVAL:END -->

### How to read these results

- The first run scored **7 correct, 5 partly, 3 incorrect** on the same 15 questions. The retrieval and prompt changes were designed after reviewing those failures, so the later score is optimistic.
- Verdicts come from manual review by a single reviewer.
- **Spot check on 9 new questions** (hand-picked, including two expected to be hard): **6 correct, 1 partly, 2 incorrect**. The failures were an L1/L2 answer that mixed in Elastic Net from a flattened PDF table, a wrong refusal of "What is mode collapse?" (similarity below the threshold), and unsupported detail in a responsible AI answer.

## Screenshots

![Home screen](docs/screenshots/home.png)
---
![Cited answer](docs/screenshots/answer.png)
---
![Refusal of an off-topic question](docs/screenshots/refusal.png)
---
![API documentation](docs/screenshots/swagger.png)

## Limitations

- Equations and tables in the PDFs are flattened by text extraction, so formulas may be garbled.
- Each question is answered independently; there is no conversation memory.
- The similarity threshold only stops clearly off-topic questions, and it can wrongly refuse short questions the notes do answer.
- The model sometimes adds statements the cited passage does not make.
- The source notes can contain errors, which a grounded answer will repeat.
- Citations show which passage the model pointed to; they do not prove the sentence is supported.

## License and attribution

The source documents belong to their authors and are distributed under the MIT License; see the repositories linked above. Their license texts are included in [docs/THIRD_PARTY_LICENSES.md](docs/THIRD_PARTY_LICENSES.md).