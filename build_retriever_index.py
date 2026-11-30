import os
import json
import time
import pickle
import argparse
import faiss
import numpy as np
from tqdm import tqdm
from dotenv import load_dotenv
from Bio import Entrez
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

load_dotenv()

DISEASE_MAPPING_PATH = "data/processed/disease_mapping.json"
RETRIEVER_DIR = "data/processed/retriever"
CACHE_PATH = os.path.join(RETRIEVER_DIR, "corpus_cache.json")


def load_cache():
    """Loads previously fetched papers so ingestion is resumable and duplicate-free."""
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"fetched_diseases": [], "papers": {}}


def save_cache(cache):
    os.makedirs(RETRIEVER_DIR, exist_ok=True)
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2)


def fetch_pubmed_abstracts(disease_name: str, max_results: int = 3):
    """Searches PubMed for clinical case reports / reviews of a specific rare disease."""
    query = (
        f'"{disease_name}"[Title/Abstract] AND '
        f'("case reports"[Publication Type] OR "clinical"[Title/Abstract])'
    )
    try:
        search_handle = Entrez.esearch(
            db="pubmed", term=query, retmax=max_results, sort="relevance"
        )
        search_results = Entrez.read(search_handle)
        search_handle.close()
        pmids = search_results.get("IdList", [])

        if not pmids:
            return []

        fetch_handle = Entrez.efetch(
            db="pubmed", id=",".join(pmids), rettype="abstract", retmode="xml"
        )
        records = Entrez.read(fetch_handle)
        fetch_handle.close()

        extracted = []
        for article in records.get("PubmedArticle", []):
            medline = article.get("MedlineCitation", {})
            pmid = str(medline.get("PMID", ""))
            art_data = medline.get("Article", {})
            title = str(art_data.get("ArticleTitle", "")).strip()

            abstract_sections = art_data.get("Abstract", {}).get("AbstractText", [])
            abstract_text = " ".join([str(sec) for sec in abstract_sections]).strip()

            # Skip articles without a meaningful abstract
            if len(abstract_text) < 100:
                continue

            extracted.append({
                "pmid": pmid,
                "title": title,
                "text": f"[PMID: {pmid}] {title}\n{abstract_text}",
            })
        return extracted

    except Exception as e:
        print(f"Warning: PubMed fetch failed for '{disease_name}': {e}")
        return []


def collect_clinical_reports(max_diseases: int = 200, papers_per_disease: int = 3):
    """Fetches new PubMed clinical reports for diseases in disease_mapping.json (read-only)."""
    with open(DISEASE_MAPPING_PATH, "r", encoding="utf-8") as f:
        disease_data = json.load(f)

    disease_to_name = disease_data["disease_to_name"]
    cache = load_cache()
    fetched_set = set(cache["fetched_diseases"])
    papers = cache["papers"]

    # Skip the CSV header entry ("database_id") and already-fetched diseases
    pending = [
        (d_id, d_name)
        for d_id, d_name in disease_to_name.items()
        if d_id != "database_id" and len(d_name) > 3 and d_id not in fetched_set
    ][:max_diseases]

    rate_delay = 0.12 if Entrez.api_key else 0.4
    print(f"Loaded {len(papers)} cached papers. Fetching for {len(pending)} new diseases...")

    for idx, (d_id, d_name) in enumerate(tqdm(pending, desc="Fetching PubMed Reports")):
        results = fetch_pubmed_abstracts(d_name, max_results=papers_per_disease)

        for item in results:
            pmid = item["pmid"]
            if pmid not in papers:
                papers[pmid] = {
                    "pmid": pmid,
                    "title": item["title"],
                    "text": item["text"],
                    "disease_ids": [d_id],
                    "disease_names": [d_name],
                }
            else:
                # Paper already exists: attach this disease_id without duplicating the text
                if d_id not in papers[pmid]["disease_ids"]:
                    papers[pmid]["disease_ids"].append(d_id)
                    papers[pmid]["disease_names"].append(d_name)

        fetched_set.add(d_id)
        cache["fetched_diseases"] = list(fetched_set)
        cache["papers"] = papers

        # Checkpoint every 25 diseases so progress is never lost
        if (idx + 1) % 25 == 0:
            save_cache(cache)

        time.sleep(rate_delay)

    save_cache(cache)
    print(f"Collection complete! Total unique clinical reports in cache: {len(papers)}")
    return papers


def rebuild_indexes(papers: dict):
    """Builds synchronized dense.faiss, sparse.bm25, documents.pkl, and doc_metadata.json."""
    if not papers:
        print("No papers found in cache to index.")
        return

    paper_list = list(papers.values())
    documents = [p["text"] for p in paper_list]
    metadata = [
        {
            "pmid": p["pmid"],
            "title": p["title"],
            "disease_ids": p["disease_ids"],
            "disease_names": p["disease_names"],
        }
        for p in paper_list
    ]

    print(f"\nBuilding Dense FAISS index for {len(documents)} documents...")
    bi_encoder = SentenceTransformer("pritamdeka/S-PubMedBert-MS-MARCO")
    embeddings = bi_encoder.encode(
        documents, batch_size=32, show_progress_bar=True, convert_to_numpy=True
    ).astype("float32")
    faiss.normalize_L2(embeddings)

    dim = embeddings.shape[1]
    faiss_index = faiss.IndexFlatIP(dim)
    faiss_index.add(embeddings)

    print("Building Sparse BM25 index...")
    tokenized_docs = [doc.lower().split() for doc in documents]
    bm25_index = BM25Okapi(tokenized_docs)

    os.makedirs(RETRIEVER_DIR, exist_ok=True)
    faiss.write_index(faiss_index, os.path.join(RETRIEVER_DIR, "dense.faiss"))
    with open(os.path.join(RETRIEVER_DIR, "sparse.bm25"), "wb") as f:
        pickle.dump(bm25_index, f)
    with open(os.path.join(RETRIEVER_DIR, "documents.pkl"), "wb") as f:
        pickle.dump(documents, f)
    with open(os.path.join(RETRIEVER_DIR, "doc_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Successfully saved all 4 synchronized retriever artifacts in '{RETRIEVER_DIR}/'!")


def main():
    parser = argparse.ArgumentParser(
        description="Incrementally fetch PubMed clinical reports and build hybrid FAISS + BM25 indexes."
    )
    parser.add_argument(
        "--max-diseases",
        type=int,
        default=200,
        help="Number of new diseases from disease_mapping.json to fetch in this run (default: 200).",
    )
    parser.add_argument(
        "--papers-per-disease",
        type=int,
        default=3,
        help="Max PubMed abstracts to fetch per disease (default: 3).",
    )
    parser.add_argument(
        "--email",
        type=str,
        default=os.getenv("NCBI_EMAIL", "medical_rag_research@example.com"),
        help="Email address required by NCBI Entrez API (or set NCBI_EMAIL in .env).",
    )
    parser.add_argument(
        "--rebuild-only",
        action="store_true",
        help="Skip fetching from PubMed and only rebuild FAISS/BM25 indexes from corpus_cache.json.",
    )
    args = parser.parse_args()

    Entrez.email = args.email
    api_key = os.getenv("NCBI_API_KEY")
    if api_key:
        Entrez.api_key = api_key

    if args.rebuild_only:
        cache = load_cache()
        papers = cache.get("papers", {})
    else:
        papers = collect_clinical_reports(
            max_diseases=args.max_diseases,
            papers_per_disease=args.papers_per_disease,
        )

    rebuild_indexes(papers)


if __name__ == "__main__":
    main()
