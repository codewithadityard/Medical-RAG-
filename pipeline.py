import torch
import json
from gnn import DiagnosticGNN
from generator import MedicalGenerator
from retriever import MedicalHybridRetriever
from verifier import FaithfulnessVerifier
from query_transformation import MedicalQueryTransformer
from entity_linker import MedicalEntityLinker
from multimodal import BiomedCLIPPhenotypeClassifier

class DiagnosticPipeline:
    def __init__(self, device='cpu'):
        self.device = device
        print("Initializing Diagnostic Engine...")
        
        # 1. Load Mappings
        with open("data/processed/hpo_mapping.json", "r") as f:
            self.hpo_map = json.load(f)
            self.hpo_to_idx = self.hpo_map["hpo_to_idx"]
            self.idx_to_hpo = {int(k): v for k, v in self.hpo_map["idx_to_hpo"].items()}
            self.name_to_hpo = self.hpo_map["name_to_hpo"]

            # Reverse lookup: hpo_id -> canonical primary name (first seen)
            self.hpo_to_name = {}
            for term_name, h_id in self.name_to_hpo.items():
                if h_id not in self.hpo_to_name:
                    self.hpo_to_name[h_id] = term_name
            
        with open("data/processed/disease_mapping.json", "r") as f:
            self.disease_map = json.load(f)
            self.idx_to_disease = {int(k): v for k, v in self.disease_map["idx_to_disease"].items()}
            self.disease_to_name = self.disease_map["disease_to_name"]

        # 2. Load Graph Data for GNN context
        self.edge_index_dict = self._load_edges()
        num_symptoms = len(self.hpo_to_idx)
        num_diseases = len(self.idx_to_disease)

        # Build disease -> symptom set lookup for active differential follow-up questions
        bipartite_cpu = self.edge_index_dict[('disease', 'has', 'symptom')].detach().cpu()
        self.disease_to_symptoms = {}
        for d_i, s_i in zip(bipartite_cpu[0].tolist(), bipartite_cpu[1].tolist()):
            self.disease_to_symptoms.setdefault(d_i, set()).add(s_i)

        # 3. Load Trained GNN (Heterogeneous Graph Transformer) & Cache Startup Embeddings
        self.gnn = DiagnosticGNN(num_diseases, num_symptoms, hidden_dim=256).to(self.device)
        self.gnn.load_state_dict(torch.load("data/models/gnn_ranker.pth", map_location=self.device))
        self.gnn.eval()

        self.symptom_ic_weights = DiagnosticGNN.compute_symptom_ic_weights(
            self.edge_index_dict[('disease', 'has', 'symptom')],
            num_symptoms=num_symptoms,
            num_diseases=num_diseases,
        ).to(self.device)

        print("Pre-computing & caching HGT graph node embeddings...")
        with torch.no_grad():
            self.cached_node_embeddings = self.gnn(self.edge_index_dict, self.edge_attr_dict)

        # 4. Load Engine Components
        self.retriever = MedicalHybridRetriever()
        self.generator = MedicalGenerator()
        self.verifier = FaithfulnessVerifier(device=self.device)
        self.query_transformer = MedicalQueryTransformer()
        self.entity_linker = MedicalEntityLinker(threshold=0.70)
        self.multimodal_classifier = None

    def _suggest_followup_questions(self, top_disease_indices, observed_indices, absent_indices, max_questions=4):
        """
        Computes high-information-gain unasked symptoms that distinguish between the Top-3
        candidate diseases (present in 1 or 2 of the top candidates, not all 3, and not yet reported).
        """
        already_known = set(observed_indices) | set(absent_indices)
        candidate_counts = {}

        for d_idx in top_disease_indices:
            d_id = self.idx_to_disease[d_idx]
            d_name = self.disease_to_name.get(d_id, d_id)
            for s_idx in self.disease_to_symptoms.get(d_idx, set()):
                if s_idx in already_known:
                    continue
                candidate_counts.setdefault(s_idx, []).append(d_name)

        # Keep only distinguishing symptoms (those that separate candidates rather than appearing in all of them)
        ic_cpu = self.symptom_ic_weights.detach().cpu()
        scored = []
        for s_idx, supporting_diseases in candidate_counts.items():
            if 0 < len(supporting_diseases) < len(top_disease_indices):
                hpo_id = self.idx_to_hpo.get(s_idx, f"IDX:{s_idx}")
                symp_name = self.hpo_to_name.get(hpo_id, hpo_id)
                scored.append({
                    "symptom": symp_name,
                    "hpo_id": hpo_id,
                    "supports_diseases": supporting_diseases,
                    "ic_weight": round(float(ic_cpu[s_idx].item()), 2),
                })

        scored.sort(key=lambda x: x["ic_weight"], reverse=True)
        return scored[:max_questions]

    def _get_multimodal_classifier(self):
        if self.multimodal_classifier is None:
            self.multimodal_classifier = BiomedCLIPPhenotypeClassifier(device=self.device)
        return self.multimodal_classifier

    def _load_edges(self):
        bipartite_edges = torch.load("data/processed/disease_hpo_edges.pt").to(self.device)
        hpo_graph = torch.load("data/processed/hpo_pyg_graph.pt").to(self.device)
        edge_attr = torch.load("data/processed/disease_hpo_edge_attr.pt").to(self.device)
        self.edge_attr_dict = {
            ('disease', 'has', 'symptom'): edge_attr
        }
        return {
            ('symptom', 'is_a', 'symptom'): hpo_graph.edge_index,
            ('disease', 'has', 'symptom'): bipartite_edges,
            ('symptom', 'rev_has', 'disease'): bipartite_edges.flip([0])
        }

    def run(self, patient_symptoms_list=None, image_input=None):
        print(f"\n--- New Patient Case ---")

        # Preserve free-form natural-language input intact so negation context is not lost
        raw_text_input = ""
        if isinstance(patient_symptoms_list, str):
            raw_text_input = patient_symptoms_list.strip()
        elif isinstance(patient_symptoms_list, list):
            raw_text_input = ", ".join([str(s).strip() for s in patient_symptoms_list if str(s).strip()])

        visual_detections = []
        visual_phenotypes = []
        image_warning = None
        if image_input is not None:
            print("\nAnalyzing clinical image using Microsoft BiomedCLIP...")
            classifier = self._get_multimodal_classifier()
            visual_detections = classifier.classify_image(image_input, top_k=2, min_similarity=0.28)
            if not visual_detections:
                image_warning = "Uploaded image does not appear to exhibit recognizable clinical pathology or supported rare disease phenotypes. It was excluded from diagnosis."
                print(f"BiomedCLIP warning: {image_warning}")
            else:
                for d in visual_detections:
                    visual_phenotypes.append(d["phenotype"])
                    print(f"BiomedCLIP detected: '{d['phenotype']}' (Confidence: {d['confidence']*100:.1f}%)")

        if not raw_text_input and not visual_phenotypes:
            return {
                "error": image_warning or "Please provide at least one symptom or upload a recognizable clinical photograph.",
                "image_warning": image_warning
            }

        # Step 1a: Layman-to-Clinical Structured Translation (Present vs. Absent)
        present_terms = []
        absent_terms = []
        if raw_text_input:
            print(f"Raw Patient Input: {raw_text_input}")
            structured = self.query_transformer.transform_query_structured(raw_text_input)
            present_terms.extend(structured["present_symptoms"])
            absent_terms.extend(structured["absent_symptoms"])

        # Visual detections from BiomedCLIP are always observed (present) phenotypes
        for vp in visual_phenotypes:
            if vp.lower() not in present_terms:
                present_terms.append(vp.lower())

        print(f"Translated Present Terms: {present_terms}")
        if absent_terms:
            print(f"Translated Absent (Negated) Terms: {absent_terms}")

        # Step 1b: Map present & absent clinical terms to HPO graph IDs via SapBERT Entity Linker
        symptom_indices = []
        valid_english_symptoms = []
        mapped_symptom_details = []
        for symp in present_terms:
            match = self.entity_linker.link_symptom(symp)
            if match:
                idx = match["graph_idx"]
                if idx not in symptom_indices:
                    symptom_indices.append(idx)
                    valid_english_symptoms.append(match["matched_term"])
                    mapped_symptom_details.append({
                        "input_term": symp,
                        "matched_term": match["matched_term"],
                        "hpo_id": match["hpo_id"],
                        "score": match["score"],
                    })
                    print(f"Mapped [PRESENT] '{symp}' -> '{match['matched_term']}' (HPO: {match['hpo_id']}, Score: {match['score']})")
            else:
                print(f"Warning: Present symptom '{symp}' could not be linked to ontology.")

        absent_indices = []
        valid_absent_symptoms = []
        absent_symptom_details = []
        for symp in absent_terms:
            match = self.entity_linker.link_symptom(symp)
            if match:
                idx = match["graph_idx"]
                if idx not in absent_indices and idx not in symptom_indices:
                    absent_indices.append(idx)
                    valid_absent_symptoms.append(match["matched_term"])
                    absent_symptom_details.append({
                        "input_term": symp,
                        "matched_term": match["matched_term"],
                        "hpo_id": match["hpo_id"],
                        "score": match["score"],
                    })
                    print(f"Mapped [ABSENT]  '{symp}' -> '{match['matched_term']}' (HPO: {match['hpo_id']}, Score: {match['score']})")
            else:
                print(f"Warning: Absent symptom '{symp}' could not be linked to ontology.")

        if not symptom_indices:
            return {"error": "Could not map the input data to valid clinical ontology terms."}

        patient_tensor = torch.tensor(symptom_indices, dtype=torch.long).to(self.device)
        absent_tensor = (
            torch.tensor(absent_indices, dtype=torch.long).to(self.device)
            if absent_indices
            else None
        )

        # Step 2: Fast Cached GNN Ranking (< 1 ms using startup-cached HGT embeddings & IC weights)
        with torch.no_grad():
            scores = self.gnn.predict_diagnosis(
                patient_tensor,
                self.cached_node_embeddings,
                absent_symptom_indices=absent_tensor,
                symptom_ic_weights=self.symptom_ic_weights,
            )

        # Step 3: Get Top-3 Differential Diagnoses & Active Follow-Up Questions
        top_k = 3
        top_scores, top_indices = torch.topk(scores, top_k)
        top_index_list = top_indices.tolist()
        top_score_list = top_scores.tolist()

        formatted_top_diseases = []
        top_disease_details = []
        for idx, sc in zip(top_index_list, top_score_list):
            d_id = self.idx_to_disease[idx]
            d_name = self.disease_to_name.get(d_id, d_id)
            display_str = f"{d_name} ({d_id})"
            formatted_top_diseases.append(display_str)
            top_disease_details.append({
                "id": d_id,
                "name": d_name,
                "display": display_str,
                "score": round(float(sc), 4),
            })

        print("\nTop Differential Diagnoses from GNN:")
        for d in top_disease_details:
            print(f"- {d['display']} (Score: {d['score']:.4f})")

        followup_questions = self._suggest_followup_questions(
            top_index_list, symptom_indices, absent_indices, max_questions=4
        )

        top_disease_id = top_disease_details[0]["id"]
        top_disease_name = top_disease_details[0]["name"]

        # Step 4: Multi-Disease Differential RAG Retrieval (Top-2 for #1, Top-1 each for #2 & #3)
        print("\nFetching PubMed literature across Top-3 Differential Candidates...")
        evidence = []
        evidence_metadata = []
        seen_docs = set()

        symptom_str = " ".join(valid_english_symptoms)
        for rank_idx, candidate in enumerate(top_disease_details):
            k_for_candidate = 2 if rank_idx == 0 else 1
            search_query = f"{candidate['name']} case report presenting with {symptom_str}"
            retrieved_items = self.retriever.search(
                search_query,
                top_k=k_for_candidate,
                disease_id=candidate["id"],
                return_metadata=True,
            )
            for item in retrieved_items:
                doc_text = item["text"]
                if doc_text not in seen_docs:
                    seen_docs.add(doc_text)
                    evidence.append(doc_text)
                    meta = dict(item.get("metadata", {}))
                    meta["retrieved_for_disease"] = candidate["display"]
                    meta["rerank_score"] = round(float(item.get("score", 0.0)), 3)
                    evidence_metadata.append(meta)

        for i, doc in enumerate(evidence):
            print(f"\n[Evidence {i+1}] {doc[:200]}...")

        # Step 5: Generate Initial Grounded Differential Summary
        print("\nSynthesizing Grounded Clinical Differential...")
        response = self.generator.generate_clinical_summary(
            symptoms=valid_english_symptoms,
            disease_name=top_disease_name,
            evidence_docs=evidence,
            top_diseases=formatted_top_diseases,
            absent_symptoms=valid_absent_symptoms,
        )

        # Step 6: Self-RAG / Corrective MedNLI Faithfulness Verification Loop
        print("\nRunning BioLinkBERT-MedNLI Faithfulness Verification (Pass 1)...")
        context_string = "\n".join(evidence)
        verification = self.verifier.check_hallucination(
            context_string, response, return_details=True
        )
        is_faithful = verification["is_faithful"]
        self_rag_corrected = False

        if not is_faithful and verification.get("claim_details"):
            flagged_claims = [
                c for c in verification["claim_details"] if c["status"] != "entailed"
            ]
            if flagged_claims:
                print(
                    f"\n[SELF-RAG CORRECTION] {len(flagged_claims)} claim(s) flagged by MedNLI. "
                    "Running 1-step grounded rewrite..."
                )
                revised_response = self.generator.revise_unverified_claims(
                    draft_summary=response,
                    flagged_claims=flagged_claims,
                    evidence_docs=evidence,
                )
                print("\nRunning BioLinkBERT-MedNLI Faithfulness Verification (Pass 2 - Post-Correction)...")
                revised_verification = self.verifier.check_hallucination(
                    context_string, revised_response, return_details=True
                )

                # Keep the revised version if it passes verification or improves factuality/reduces contradictions
                improved = (
                    revised_verification["is_faithful"]
                    or revised_verification["contradicted_count"] < verification["contradicted_count"]
                    or revised_verification["factuality_score"] > verification["factuality_score"]
                )
                if improved:
                    response = revised_response
                    verification = revised_verification
                    is_faithful = verification["is_faithful"]
                    self_rag_corrected = True

        if is_faithful:
            tag = "VERIFIED AFTER SELF-RAG CORRECTION" if self_rag_corrected else "VERIFIED DIAGNOSIS"
            print(f"\n[ {tag} ]\n{response}")
        else:
            print(
                f"\n[ HALLUCINATION BLOCKED ]\nInternal Generator Output: {response}\n"
                "Reason: Claims could not be mathematically entailed by the retrieved PubMed context even after Self-RAG revision."
            )

        return {
            "mapped_symptoms": valid_english_symptoms,
            "mapped_symptom_details": mapped_symptom_details,
            "absent_symptoms": valid_absent_symptoms,
            "absent_symptom_details": absent_symptom_details,
            "top_diseases": formatted_top_diseases,
            "top_disease_details": top_disease_details,
            "followup_questions": followup_questions,
            "summary": response,
            "is_faithful": is_faithful,
            "self_rag_corrected": self_rag_corrected,
            "verification_details": verification,
            "evidence": evidence,
            "evidence_metadata": evidence_metadata,
            "visual_detections": visual_detections,
            "image_warning": image_warning,
        }


if __name__ == "__main__":
    from PIL import Image
    engine = DiagnosticPipeline()
    test_image = Image.new("RGB", (224, 224), color=(60, 60, 70))
    engine.run(
        patient_symptoms_list="My fingers are unusually long and skinny",
        image_input=test_image
    )