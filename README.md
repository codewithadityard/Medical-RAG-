# Rare Disease Triage & Clinical Decision Support Copilot (`Medical-RAG`)

An end-to-end **Multimodal Rare Disease Triage & Clinical Decision Support Engine** that connects plain-English patient symptom intake and clinical imagery to ontology-grounded **Heterogeneous Graph Transformer (HGT)** differential ranking, **Hybrid PubMed RAG** retrieval, and a **Self-Correcting BioLinkBERT-MedNLI** faithfulness verification gate.

> **Clinical Decision Support Disclaimer:** This software is a research prototype intended solely to assist clinicians with triage, ontology mapping, and literature review. Differential rankings and synthesized reports are **not** standalone medical diagnoses and must be reviewed by a qualified physician.

---

## Key Capabilities

- **Multimodal Clinical Phenotyping (`multimodal.py`):** Zero-shot visual phenotype extraction from clinical imagery (X-rays, dermatology, ophthalmology, craniofacial photos) powered by **Microsoft BiomedCLIP**, guarded by an Out-of-Distribution (OOD) similarity gate (`min_similarity=0.28`) to reject non-clinical uploads.
- **Negation-Aware Layman-to-HPO Translation (`query_transformation.py` & `entity_linker.py`):** Translates everyday patient descriptions into structured clinical phenotypes (separating **present** vs. explicitly **absent/negated** symptoms) via Groq LLM, then links each term to canonical **Human Phenotype Ontology (HPO)** nodes using **SapBERT** (`cambridgeltl/SapBERT-from-PubMedBERT-fulltext`) + FAISS.
- **Heterogeneous Graph Transformer Ranking (`gnn.py` & `train.py`):** Ranks ~12,956 rare diseases (OMIM / Orphanet) over a heterogeneous graph integrating HPO taxonomic hierarchy (`symptom - is_a -> symptom`), bipartite clinical annotations (`disease - has -> symptom`), edge attributes (**clinical frequency** and **age of onset**), **Information Content (IC)** rarity weighting, negation penalties, and startup-cached node embeddings for sub-millisecond inference.
- **Active Differential Follow-Up Questions (`pipeline.py`):** Computes high-information-gain unasked symptoms that separate the Top-3 candidate diseases to guide clinician history-taking.
- **Multi-Disease Hybrid PubMed RAG (`retriever.py`, `corpus_build.py`, `build_retriever_index.py`):** Combines dense semantic search (**PubMedBERT** + FAISS) and sparse lexical search (**BM25**) via **Reciprocal Rank Fusion (RRF)**, disease-ID candidate boosting, and **Cross-Encoder** reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`) with clickable PMID links.
- **Self-RAG + Sentence-Level MedNLI Verification (`generator.py` & `verifier.py`):** Audits every atomic sentence in the generated summary against retrieved PubMed passages using **BioLinkBERT-MedNLI** (`cnut1648/biolinkbert-mednli`). If unsupported or contradicted claims are detected, a 1-step **Self-RAG corrective rewrite** revises flagged claims and re-verifies before allowing the summary to be displayed.

---

## System Architecture

```mermaid
flowchart TD
    subgraph Intake["1. Multimodal Patient Intake"]
        IMG["Clinical Image (Optional)"] -->|"BiomedCLIP + OOD Gate"| VP["Visual Phenotypes"]
        TXT["Plain-English Patient Story"] -->|"Groq Structured Translator"| ST["Present vs. Negated Terms"]
    end

    VP --> LINK["SapBERT + FAISS Entity Linker"]
    ST --> LINK

    subgraph Graph["2. HPO + Disease Knowledge Graph"]
        LINK --> HPO["Present & Absent HPO Indices"]
        HPO -->|"IC-Weighted Cosine + Negation Penalty"| HGT["Cached HGT GNN Ranker"]
        HGT --> DIFF["Top-3 Differential Candidates"]
        DIFF --> FQ["High-IC Distinguishing Follow-Up Questions"]
    end

    subgraph RAG["3. Hybrid PubMed Retrieval"]
        DIFF & HPO --> Q["Targeted Per-Candidate Queries"]
        Q --> DENSE["Dense: S-PubMedBert + FAISS"]
        Q --> SPARSE["Sparse: BM25Okapi"]
        DENSE & SPARSE -->|"RRF + Disease-ID Boost"| CAND["Candidate Passages"]
        CAND -->|"Cross-Encoder Reranker"| EVID["Top PubMed Evidence + PMIDs"]
    end

    subgraph Guardrail["4. Self-RAG & MedNLI Faithfulness Gate"]
        EVID & DIFF --> GEN["Groq Clinical Generator"]
        GEN --> DRAFT["Draft Differential Summary"]
        DRAFT & EVID --> NLI{"BioLinkBERT-MedNLI Verifier"}
        NLI -->|"Pass"| VERIFIED["Verified Clinical Report"]
        NLI -->|"Flagged Claims"| REWRITE["1-Step Self-RAG Grounded Rewrite"]
        REWRITE --> NLI2{"Pass 2 MedNLI Audit"}
        NLI2 -->|"Pass"| VERIFIED
        NLI2 -->|"Fail"| BLOCKED["Report Suppressed (Evidence Only)"]
    end

    VERIFIED & BLOCKED & FQ --> UI["FastAPI (/diagnose) + Streamlit Dashboard"]
```

---

## Repository Structure

| File | Description |
| :--- | :--- |
| `app.py` | Interactive Streamlit clinician & patient intake dashboard (presets, HPO audit, MedNLI audit, PMID links). |
| `backend.py` | FastAPI server exposing `POST /diagnose` with startup model caching. |
| `pipeline.py` | End-to-end diagnostic orchestrator (`DiagnosticPipeline`). |
| `gnn.py` | Heterogeneous Graph Transformer (`DiagnosticGNN`) with IC-weighted pooling and negation penalties. |
| `train.py` | GNN training loop with synthetic partial presentations, HPO parent imprecision, and distractor noise. |
| `hpo_parser.py` | Downloads `hp.obo`, extracts taxonomic edges, embeds definitions with SapBERT, and saves `hpo_pyg_graph.pt`. |
| `disease_parser.py` | Downloads `phenotype.hpoa` and builds disease-symptom bipartite edges with frequency & onset attributes. |
| `build_hpo_index.py` | Embeds ~30,000+ HPO terms and synonyms with SapBERT into `hpo_faiss.index`. |
| `entity_linker.py` | Real-time symptom-to-HPO entity linker (`MedicalEntityLinker`). |
| `query_transformation.py` | LLM-based structured layman-to-clinical translator separating present and negated symptoms. |
| `corpus_build.py` | Builds hybrid FAISS + BM25 retrieval indexes from HuggingFace `findzebra/case-reports` (+ optional Orphadata XML). |
| `build_retriever_index.py` | Incremental, resumable NCBI Entrez PubMed abstract fetcher and hybrid index builder with PMID metadata. |
| `retriever.py` | Hybrid dense + BM25 retriever with RRF, disease-ID boosting, and Cross-Encoder reranking. |
| `generator.py` | Grounded clinical differential synthesizer and 1-step Self-RAG claim reviser. |
| `verifier.py` | Sentence-level claim extractor and chunked NLI entailment verifier (`FaithfulnessVerifier`). |
| `multimodal.py` | Zero-shot BiomedCLIP phenotype classifier with OOD filtering. |
| `evaluate.py` | Benchmark suite evaluating GNN Top-1/Top-5/MRR, Retrieval Hit@5, and MedNLI sentence factuality. |
| `start.sh` | Cross-platform Bash launcher starting both FastAPI (`:8000`) and Streamlit (`:8501`) concurrently. |

---

## Setup & Installation

### 1. Create Virtual Environment & Install Dependencies
Requires **Python 3.11 or 3.12**.

```bash
python -m venv medical_rag

# Windows (PowerShell)
.\medical_rag\Scripts\Activate.ps1

# Linux / macOS / WSL
source medical_rag/bin/activate

pip install -r requirements.txt
pip install groq obonet requests
```

### 2. Configure Environment Variables
Create a `.env` file in the repository root:

```env
GROQ_API_KEY=your_groq_api_key_here
# Optional (for higher NCBI Entrez rate limits when running build_retriever_index.py):
NCBI_EMAIL=your_email@example.com
NCBI_API_KEY=your_ncbi_api_key_here
```

---

## Data & Model Build Pipeline (Run Once in Order)

Because large ontology graphs, FAISS indexes, and PyTorch weights are excluded via `.gitignore`, build the local `data/` artifacts in the following order before launching the app:

### Step 1: Parse HPO Ontology & Generate SapBERT Node Features
```bash
python hpo_parser.py
```
*Outputs:* `data/raw/hp.obo`, `data/processed/hpo_pyg_graph.pt`, `data/processed/hpo_mapping.json`

### Step 2: Build Disease–Symptom Bipartite Graph & Clinical Edge Attributes
```bash
python disease_parser.py
```
*Outputs:* `data/processed/phenotype.hpoa`, `data/processed/disease_hpo_edges.pt`, `data/processed/disease_hpo_edge_attr.pt`, `data/processed/disease_mapping.json`

### Step 3: Build SapBERT FAISS Index for HPO Entity Linking
```bash
python build_hpo_index.py
```
*Outputs:* `data/processed/hpo_faiss.index`, `data/processed/hpo_terms_list.json`

### Step 4: Build Hybrid PubMed Literature Retrieval Indexes
Choose **one** of the two corpus builders:
- **Option A — Resumable NCBI PubMed Fetcher with PMID Metadata (Recommended):**
  ```bash
  python build_retriever_index.py --max-diseases 200 --papers-per-disease 3
  ```
- **Option B — HuggingFace `findzebra/case-reports` (+ optional `data/raw/en_product4.xml`):**
  ```bash
  python corpus_build.py
  ```
*Outputs:* `data/processed/retriever/dense.faiss`, `sparse.bm25`, `documents.pkl` (and `doc_metadata.json` with Option A)

### Step 5: Train the Heterogeneous Graph Transformer (HGT) Ranker
```bash
python train.py
```
*Outputs:* `data/models/gnn_ranker.pth`

---

## Running the Application

### Option A: Launch Backend + Frontend Together (`start.sh`)
From Git Bash, WSL, Linux, or macOS:
```bash
bash start.sh
```
- **FastAPI Backend:** `http://localhost:8000` (`POST /diagnose`, Swagger docs at `http://localhost:8000/docs`)
- **Streamlit Frontend:** `http://localhost:8501` (override port with `FRONTEND_PORT=8502 bash start.sh`)
- Press `Ctrl+C` to cleanly stop both services.

### Option B: Run in Two Separate Terminals (PowerShell / CMD)
**Terminal 1 — FastAPI Backend:**
```powershell
python backend.py
```
**Terminal 2 — Streamlit UI:**
```powershell
streamlit run app.py
```

---

## Running the Evaluation Benchmark Suite

To benchmark GNN diagnostic ranking accuracy (Top-1, Top-5, MRR), hybrid literature retrieval (`Hit@5`), and BioLinkBERT-MedNLI sentence-level factuality:

```bash
python evaluate.py --num_gnn_cases 100 --num_retrieval_cases 20 --num_faithfulness_cases 5 --device cpu
```
Results are printed as a Markdown comparison table and saved to `data/processed/evaluation_results.json`.

---

## API Reference (`POST /diagnose`)

**Endpoint:** `http://localhost:8000/diagnose`

**Request Body:**
```json
{
  "patient_text": "I am unusually tall with long spider-like fingers and a sunken chest, but I have no seizures.",
  "symptoms": [],
  "image_base64": null
}
```

**Response Fields:**
- `mapped_symptom_details` / `absent_symptom_details`: Audited HPO links (`input_term`, `matched_term`, `hpo_id`, `score`).
- `top_disease_details`: Ranked Top-3 candidate rare diseases (`id`, `name`, `display`, `score`).
- `followup_questions`: High-IC distinguishing symptoms to ask next (`symptom`, `hpo_id`, `supports_diseases`, `ic_weight`).
- `summary`: Evidence-grounded clinical synthesis.
- `is_faithful` / `self_rag_corrected` / `verification_details`: Sentence-by-sentence BioLinkBERT-MedNLI entailment audit.
- `evidence` / `evidence_metadata`: Retrieved PubMed abstracts, PMIDs, target candidate labels, and Cross-Encoder rerank scores.
- `visual_detections` / `image_warning`: BiomedCLIP phenotype detections or OOD rejection notice.
