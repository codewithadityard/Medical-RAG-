import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()


class MedicalGenerator:
    def __init__(self):
        self.model_name = "openai/gpt-oss-120b"
        self.client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

    def generate_clinical_summary(
        self,
        symptoms,
        disease_name,
        evidence_docs,
        top_diseases=None,
        absent_symptoms=None,
    ):
        context = "\n\n".join(evidence_docs)
        differential_str = ", ".join(top_diseases) if top_diseases else disease_name
        absent_str = ", ".join(absent_symptoms) if absent_symptoms else "None reported"

        prompt = f"""
You are a clinical decision-support assistant writing a concise, evidence-grounded summary for a physician.

Patient Present Phenotypes (HPO): {symptoms}
Patient Explicitly Absent Phenotypes: {absent_str}
Top Candidate Differential Diagnoses (from GNN): {differential_str}
Primary Suspected Disease: {disease_name}

Retrieved PubMed Literature:
{context}

Strict Rules:
1. Write a short, focused clinical summary (4 to 6 factual sentences) connecting the patient's symptoms to the primary suspected disease and briefly contrasting the other differential candidates ONLY where supported by the literature above.
2. Every single medical claim MUST be directly supported by the Retrieved PubMed Literature provided above.
3. Do NOT invent genes, treatments, prevalence numbers, or symptoms that are not explicitly stated in the Retrieved PubMed Literature.
4. Use clear, declarative factual sentences without markdown tables.
"""
        response = self.client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model=self.model_name,
            temperature=0.1,
        )
        return response.choices[0].message.content

    def revise_unverified_claims(self, draft_summary: str, flagged_claims: list, evidence_docs: list) -> str:
        """
        Self-RAG / Corrective RAG step:
        Revises or removes specific sentences flagged as contradicted or unentailed
        by the BioLinkBERT-MedNLI verifier, strictly grounding the rewrite in the PubMed evidence.
        """
        context = "\n\n".join(evidence_docs)
        flagged_lines = "\n".join(
            [f'- [{c["status"].upper()}] "{c["sentence"]}"' for c in flagged_claims]
        )

        prompt = f"""
You are a strict medical fact-checking editor. An independent clinical NLI verifier audited the draft report below against the retrieved PubMed literature and flagged unsupported or contradicted claims.

Retrieved PubMed Literature (ONLY ALLOWED SOURCE OF TRUTH):
{context}

Original Draft Report:
{draft_summary}

Flagged Sentences to Fix or Remove:
{flagged_lines}

Instructions:
1. Rewrite the clinical report so that EVERY sentence is 100% directly supported by the Retrieved PubMed Literature above.
2. Delete or rewrite every flagged sentence so it contains zero contradicted or unverified claims.
3. Do NOT add any outside medical knowledge, speculation, or extra facts not present in the PubMed text.
4. Keep the revised report concise (3 to 5 crisp, factual sentences).
"""
        response = self.client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model=self.model_name,
            temperature=0.0,
        )
        return response.choices[0].message.content