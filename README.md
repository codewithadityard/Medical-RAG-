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

## Deep Dive: Architecture & Core Features

Every stage in the block diagram above is purpose-built to solve a specific failure mode of vanilla LLMs in rare disease medicine (colloquial ambiguity, negation blindness, rare-disease knowledge gaps, retrieval drift, and clinical hallucination):

### 1. Multimodal Vision & Out-of-Distribution (OOD) Safety Gate (`multimodal.py`)
- **Model:** `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` (pretrained on 15M+ biomedical image–text pairs from PubMed Central).
- **How It Works:** Pre-encodes 17 clinical syndrome descriptions spanning skeletal/thoracic, dermatological, ocular, craniofacial, and radiological phenotypes (e.g., *arachnodactyly*, *pectus excavatum*, *ectopia lentis*, *malar butterfly rash*, *blue sclerae*). Uploaded images are normalized into the shared vision-language space and scored via cosine similarity and temperature-scaled (`40.0`) softmax confidence.
- **OOD Safety Gate:** If the highest raw cosine similarity falls below `0.28`, the image is automatically flagged as non-clinical / unsupported and excluded from the diagnostic pipeline (`image_warning`) rather than injecting false visual symptoms.

### 2. Negation-Aware Structured Symptom Translation (`query_transformation.py`)
- **Problem Solved:** Patients describe symptoms in everyday language (*"caved-in chest"*, *"spider fingers"*) and frequently state critical **negative findings** (*"no seizures, no intellectual disability"*). Simple comma-splitting loses negation context and can mistakenly treat denied symptoms as present.
- **How It Works:** `MedicalQueryTransformer.transform_query_structured()` converts free-form narratives into strict JSON separating `"present_symptoms"` from `"absent_symptoms"` in standard clinical HPO terminology, enforcing precedence for negated terms so denied phenotypes never leak into positive inputs.

### 3. Semantic Ontology Grounding via SapBERT + FAISS (`entity_linker.py` & `build_hpo_index.py`)
- **Model & Index:** `cambridgeltl/SapBERT-from-PubMedBERT-fulltext` paired with a 768-dimensional inner-product `FAISS` index over ~30,000+ official Human Phenotype Ontology (HPO) terms and synonyms.
- **Two-Tier Lookup:**
  1. **O(1) Exact Dictionary Match (`0 ms`):** Checks `name_to_hpo` for immediate canonical resolution.
  2. **Dense SapBERT Vector Search (`~5 ms`):** Handles spelling variations, clinical paraphrases, and synonyms, gated by a strict cosine similarity threshold (`>= 0.70`) so out-of-vocabulary noise is rejected rather than mislinked.

### 4. Heterogeneous Graph Transformer (HGT) & IC-Weighted Ranking (`gnn.py`, `hpo_parser.py`, `disease_parser.py`, `train.py`)
- **Heterogeneous Knowledge Graph Construction:**
  - **Nodes:** ~17,000+ `symptom` nodes (initialized with 768-dim SapBERT embeddings of HPO names + definitions) and ~12,956 `disease` nodes (OMIM & Orphanet disorders from `phenotype.hpoa`, excluding `NOT` qualifiers).
  - **Edges & Clinical Attributes:** Taxonomic hierarchy edges (`symptom - is_a -> symptom`) and bidirectional clinical edges (`disease - has -> symptom` / `symptom - rev_has -> disease`) annotated with 2D clinical edge attributes: **symptom frequency** (obligate `1.0` down to very rare `0.025`) and **age of onset** (congenital `0.1` to adult `0.9`).
- **HGT Architecture:** Disease representations initialize via frequency-weighted symptom message passing plus projected edge attributes, followed by two 2-head `HGTConv` cross-attention layers with residual connections (`0.2 * h + x`) and `LayerNorm`.
- **Information Content (IC) Pooling & Negation Penalty:**
  - Computes intrinsic rarity weights $IC(s) = -\log\frac{\text{deg}(s) + 1}{N_{\text{diseases}} + 1}$ so pathognomonic hallmark phenotypes outweigh generic symptoms like fever.
  - Penalizes candidate diseases strongly associated with explicitly absent phenotypes (`scores - 0.25 * max(0, neg_scores)`).
  - Pre-computes and caches full-graph HGT embeddings at server startup for **`< 1 ms` per-patient ranking latency**.
- **Noise-Robust Training (`train.py`):** Trains on synthetic patient batches simulating real clinical uncertainty: incomplete symptom sets (40%–80% kept), HPO parent-node imprecision (20% chance to replace a specific term with a broader parent phenotype), and distractor noise (30% chance of an unrelated symptom), optimized with temperature-scaled (`0.05`) cross-entropy loss.

### 5. Active Differential Follow-Up Question Engine (`pipeline.py`)
- **How It Works:** Inspects the Top-3 candidate diseases returned by the GNN, filters out already-reported (present or negated) phenotypes, and identifies **distinguishing symptoms**—phenotypes associated with 1 or 2 of the top candidates (not all 3).
- **Clinical Value:** Ranks these candidate questions by Information Content (`ic_weight`) and surfaces the top 4 highest-yield questions to help the clinician rapidly narrow the differential diagnosis.

### 6. Multi-Disease Hybrid PubMed RAG + Cross-Encoder Reranking (`retriever.py`, `build_retriever_index.py`, `corpus_build.py`)
- **Differential-Wide Evidence Gathering:** Queries PubMed corpus across all Top-3 differential candidates (Top-2 passages for rank #1, Top-1 each for ranks #2 and #3) to support comparative clinical reasoning.
- **Four-Stage Retrieval Pipeline:**
  1. **Dense Semantic Search:** `pritamdeka/S-PubMedBert-MS-MARCO` embeddings over `FAISS` (`IndexFlatIP`).
  2. **Sparse Lexical Search:** `BM25Okapi` keyword scoring to capture exact gene symbols, syndrome eponyms, and rare terminology.
  3. **Reciprocal Rank Fusion (RRF) + Disease-ID Boosting:** Merges dense and sparse rankings ($k=60$) and injects known disease-linked PMIDs (`doc_metadata.json`) to prevent cross-disease retrieval pollution.
  4. **Cross-Encoder Reranking:** `cross-encoder/ms-marco-MiniLM-L-6-v2` jointly attends to `(query, passage)` pairs to score and order the final evidence passages.

### 7. Self-RAG Generation & Sentence-Level MedNLI Faithfulness Gate (`generator.py` & `verifier.py`)
- **Evidence-Constrained Synthesis (`generator.py`):** Prompts the LLM (`temperature=0.1`) with present HPO phenotypes, negated phenotypes, Top-3 GNN candidates, and retrieved PubMed abstracts under strict rules forbidding unstated genes, treatments, or prevalence statistics.
- **Atomic Sentence-by-Sentence NLI Audit (`verifier.py`):**
  - Deconstructs the draft summary into atomic factual sentences and chunks PubMed abstracts into overlapping 250-word windows (preventing 512-token truncation).
  - Evaluates the full $N \times M$ `(passage, claim)` matrix using **`cnut1648/biolinkbert-mednli`** (`Entailment`, `Neutral`, `Contradiction`).
  - A report passes **only** if `contradicted_count == 0` and at least `50%` of atomic claims are mathematically entailed by the retrieved literature.
- **1-Step Self-RAG Corrective Loop (`pipeline.py` & `generator.py`):** If Pass 1 fails verification, flagged claims (`contradicted` or `neutral`) are fed back to `revise_unverified_claims()` (`temperature=0.0`) to delete or rewrite unsupported statements strictly from the PubMed text, followed by a Pass 2 MedNLI re-audit. If Pass 2 still fails, the Streamlit UI **withholds the summary** and surfaces only the verified PubMed evidence and sentence-level audit log.

### 8. Full-Stack Clinical Copilot Dashboard (`backend.py`, `app.py`, `start.sh`)
- **FastAPI Backend (`backend.py`):** Loads all neural models, FAISS/BM25 indexes, and cached HGT embeddings once into memory at startup and serves `POST /diagnose` with UTF-8 safe I/O.
- **Two-Stage Streamlit UI (`app.py`):**
  - **Stage 1 (Patient Pre-Visit Intake):** Plain-English text intake, one-click clinical presets (Marfan-like, Wilson-like, EDS-like), and optional clinical photo upload.
  - **Stage 2 (Clinician Decision Support Dashboard):** Transparent HPO mapping audit (present vs. penalized absent phenotypes), Top-3 GNN differential cards, high-IC follow-up questions, MedNLI verification badge + per-sentence audit trail, and expandable PubMed abstracts with direct clickable `[PMID]` links.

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
