import os
import re
import json
from groq import Groq
from dotenv import load_dotenv

load_dotenv()


class MedicalQueryTransformer:
    def __init__(self):
        # 1. Define the specific Groq model
        self.model_name = "openai/gpt-oss-120b"
        self.client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

    def _clean_terms(self, terms) -> list:
        if not isinstance(terms, list):
            return []
        cleaned = []
        seen = set()
        for t in terms:
            val = str(t).strip().lower()
            if val and val not in seen:
                cleaned.append(val)
                seen.add(val)
        return cleaned

    def transform_query_structured(self, query) -> dict:
        """
        Translates free-form layman patient descriptions or symptom lists into
        standardized HPO-style clinical phenotypes, separating PRESENT symptoms
        from explicitly ABSENT / NEGATED symptoms.
        """
        if isinstance(query, list):
            patient_text = ", ".join([str(q).strip() for q in query if str(q).strip()])
        else:
            patient_text = str(query).strip()

        if not patient_text:
            return {"present_symptoms": [], "absent_symptoms": []}

        try:
            prompt = f"""
You are a clinical medical terminology translator specializing in the Human Phenotype Ontology (HPO).
Read the patient or clinician description below and convert every mentioned symptom into standard, concise clinical HPO phenotype terms.

Patient Input: "{patient_text}"

Rules:
1. Separate symptoms the patient HAS ("present_symptoms") from symptoms explicitly DENIED or NEGATED ("absent_symptoms", e.g., "no seizures", "denies vision loss", "without heart defects").
2. Translate colloquial/layman phrases into formal clinical terms (e.g., "spider fingers" -> "arachnodactyly", "caved-in chest" -> "pectus excavatum", "blurry lens" -> "ectopia lentis").
3. Do NOT invent symptoms that are not mentioned in the input.
4. Output ONLY valid JSON in this exact format:
{{"present_symptoms": ["term1", "term2"], "absent_symptoms": ["term3"]}}
"""
            response = self.client.chat.completions.create(
                model=self.model_name,
                temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )

            raw_output = response.choices[0].message.content.strip()

            # Extract JSON object cleanly even if wrapped in markdown code fences
            json_match = re.search(r"\{.*\}", raw_output, re.DOTALL)
            parsed = json.loads(json_match.group(0) if json_match else raw_output)

            present = self._clean_terms(parsed.get("present_symptoms", []))
            absent = self._clean_terms(parsed.get("absent_symptoms", []))

            # Ensure no term appears in both lists (absent takes precedence if explicitly denied)
            absent_set = set(absent)
            present = [p for p in present if p not in absent_set]

            return {
                "present_symptoms": present,
                "absent_symptoms": absent,
            }

        except Exception as e:
            print(f"Error: {e}. Structured query transformation failed, falling back to raw input.")
            fallback = (
                [s.strip().lower() for s in query if str(s).strip()]
                if isinstance(query, list)
                else [s.strip().lower() for s in patient_text.split(",") if s.strip()]
            )
            return {
                "present_symptoms": fallback,
                "absent_symptoms": [],
            }

    def transform_query(self, query) -> list:
        """Backward-compatible wrapper returning only present clinical phenotypes."""
        return self.transform_query_structured(query)["present_symptoms"]