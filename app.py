import streamlit as st
import requests
import base64

# Configure page
st.set_page_config(
    page_title="Rare Disease Triage & Clinical Decision Support Copilot",
    page_icon="🩺",
    layout="wide",
)

# Custom CSS for clean clinical styling
st.markdown(
    """
    <style>
    div[data-testid="stFileUploader"] button,
    .stFileUploader button {
        background-color: #dc3545 !important;
        color: white !important;
        border: 1px solid #dc3545 !important;
        font-weight: 500 !important;
    }
    div[data-testid="stFileUploader"] button:hover,
    .stFileUploader button:hover {
        background-color: #bd2130 !important;
        border-color: #b21f2d !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Header & Clinical Safety Positioning
st.title("🩺 Rare Disease Triage & Clinical Decision Support Copilot")
st.caption(
    "Bridges plain-English patient symptom intake & clinical photos to a 12,956-disease Heterogeneous Graph Transformer (HPO + OMIM/Orphanet), "
    "Hybrid PubMed RAG, and a Self-Correcting BioLinkBERT-MedNLI Faithfulness Gate."
)
st.info(
    "**Clinical Decision Support Only:** Patients describe symptoms in everyday language below. "
    "The differential ranking, HPO mappings, and PubMed-verified synthesis are intended for **physician review and triage**, not standalone self-diagnosis."
)

# Preset Plain-English Demo Cases
DEMO_CASES = {
    "Custom Input": "",
    "Case 1: Connective Tissue (Marfan-like)": (
        "I am unusually tall and thin with very long spider-like fingers and a caved-in chest. "
        "My eye doctor also noticed my eye lens shifted out of place. I have no seizures and no intellectual disability."
    ),
    "Case 2: Copper Metabolism (Wilson-like)": (
        "I have been experiencing hand tremors, slurred speech, yellowing of my skin, and a brownish copper ring around my cornea. "
        "I have no joint hypermobility and no tall stature."
    ),
    "Case 3: Hypermobile Joints (EDS-like)": (
        "My joints bend backwards and dislocate very easily, my skin is unusually stretchy, and I bruise easily with slow wound healing. "
        "I have no vision loss and no seizures."
    ),
}

if "patient_text_input" not in st.session_state:
    st.session_state["patient_text_input"] = ""

# Sidebar: Demo Presets + Clinical Imagery Upload
with st.sidebar:
    st.header("📋 Quick Patient Intake Presets")
    selected_preset = st.selectbox("Load an example patient story:", list(DEMO_CASES.keys()))
    if st.button("Load Selected Preset", use_container_width=True):
        st.session_state["patient_text_input"] = DEMO_CASES[selected_preset]

    st.divider()
    st.header("🖼️ Clinical Imagery (Optional)")
    uploaded_image = st.file_uploader(
        "Upload clinical photo (X-ray, dermatology, eye scan):",
        type=["jpg", "jpeg", "png"],
        help="Microsoft BiomedCLIP extracts observable clinical phenotypes zero-shot with an Out-of-Distribution safety gate.",
    )
    if uploaded_image is not None:
        st.image(uploaded_image, caption="Uploaded Image", use_column_width=True)

# Stage 1: Patient Pre-Visit Symptom Intake
st.subheader("1️⃣ Patient Pre-Visit Intake (Plain English — No Medical Terms Required)")
patient_text = st.text_area(
    "Describe what the patient is experiencing (you may also include symptoms they explicitly do NOT have):",
    key="patient_text_input",
    height=110,
    placeholder="e.g., I am unusually tall with long spider-like fingers and a sunken chest, but I have no seizures and no hearing loss.",
)

if st.button("Run Triage & Clinical Decision Support", type="primary"):
    if not patient_text.strip() and uploaded_image is None:
        st.warning("Please enter a patient symptom description or upload a clinical image.")
    else:
        image_b64 = None
        if uploaded_image is not None:
            image_b64 = base64.b64encode(uploaded_image.getvalue()).decode("utf-8")

        with st.spinner("Translating layman intake ➔ Linking HPO ➔ Running Cached HGT GNN ➔ Self-RAG PubMed Verification..."):
            try:
                payload = {"patient_text": patient_text.strip()}
                if image_b64:
                    payload["image_base64"] = image_b64

                response = requests.post("http://localhost:8000/diagnose", json=payload)
                try:
                    data = response.json()
                except ValueError:
                    data = None

                if not response.ok:
                    detail = data.get("detail") if isinstance(data, dict) else response.text
                    st.error(f"Backend error ({response.status_code}): {detail}")
                elif isinstance(data, str):
                    st.error(data)
                elif not isinstance(data, dict):
                    st.error("Unexpected response format from backend.")
                elif "error" in data:
                    st.error(f"Error: {data['error']}")
                elif "top_diseases" not in data:
                    st.error(f"Incomplete backend response: {data.get('detail', data)}")
                else:
                    st.divider()
                    st.subheader("2️⃣ Clinician Decision Support Dashboard")

                    # --- Section A: Transparent Layman -> HPO Phenotype Audit ---
                    with st.expander("🔎 HPO Ontology Mapping Audit (Verify Patient-to-Clinical Translation)", expanded=True):
                        audit_col1, audit_col2 = st.columns(2)
                        with audit_col1:
                            st.markdown("**✅ Mapped Present Phenotypes (HPO)**")
                            present_details = data.get("mapped_symptom_details", [])
                            if present_details:
                                for item in present_details:
                                    st.markdown(
                                        f"- `{item['input_term']}` ➔ **{item['matched_term']}** "
                                        f"(`{item['hpo_id']}`, match: {item['score']:.2f})"
                                    )
                            else:
                                for symp in data.get("mapped_symptoms", []):
                                    st.markdown(f"- **{symp}**")

                        with audit_col2:
                            st.markdown("**🚫 Explicitly Absent / Negated Phenotypes**")
                            absent_details = data.get("absent_symptom_details", [])
                            if absent_details:
                                for item in absent_details:
                                    st.markdown(
                                        f"- ~~`{item['input_term']}`~~ ➔ **{item['matched_term']}** "
                                        f"(`{item['hpo_id']}`, penalized in GNN)"
                                    )
                            else:
                                st.caption("No negated symptoms reported.")

                            if data.get("image_warning"):
                                st.warning(f"⚠️ **Image Excluded:** {data['image_warning']}")
                            if data.get("visual_detections"):
                                st.markdown("**🖼️ BiomedCLIP Visual Detections**")
                                for d in data["visual_detections"]:
                                    st.markdown(
                                        f"- **{d['phenotype']}** (Confidence: {d['confidence']*100:.1f}%)"
                                    )

                    # --- Section B: Main Two-Column Clinician Workspace ---
                    col1, col2 = st.columns([1, 2])

                    with col1:
                        # Top-3 GNN Differential
                        st.subheader("🧬 Top-3 Rare Disease Differential (HGT GNN)")
                        disease_details = data.get("top_disease_details", [])
                        if disease_details:
                            for idx, d in enumerate(disease_details):
                                score_txt = f" — Similarity: `{d['score']:.3f}`" if "score" in d else ""
                                badge = "🥇" if idx == 0 else ("🥈" if idx == 1 else "🥉")
                                st.markdown(f"{badge} **{d['display']}**{score_txt}")
                        else:
                            for idx, disease in enumerate(data.get("top_diseases", [])):
                                st.markdown(f"**{idx + 1}.** {disease}")

                        # Active Follow-Up Rule-Out Questions
                        followups = data.get("followup_questions", [])
                        if followups:
                            st.subheader("❓ Recommended Follow-Up Questions")
                            st.caption("High-information unasked symptoms that distinguish between the Top-3 candidates:")
                            for fq in followups:
                                targets = ", ".join(fq.get("supports_diseases", []))
                                st.markdown(
                                    f"- Check for **{fq['symptom']}** (`{fq['hpo_id']}`) "
                                    f"— *helps rule in: {targets}*"
                                )

                        # MedNLI Verification Status Card
                        st.subheader("🛡️ BioLinkBERT-MedNLI Verification")
                        ver = data.get("verification_details", {})
                        factuality_pct = ver.get("factuality_score", 0.0) * 100
                        entailed = ver.get("entailed_count", 0)
                        total_claims = ver.get("total_claims", 0)
                        contradictions = ver.get("contradicted_count", 0)

                        if data.get("is_faithful"):
                            if data.get("self_rag_corrected"):
                                st.success(
                                    f"✅ **Verified (Self-RAG Auto-Corrected)**\n\n"
                                    f"Factuality: **{entailed}/{total_claims} ({factuality_pct:.0f}%)** | Contradictions: **{contradictions}**"
                                )
                            else:
                                st.success(
                                    f"✅ **Verified Faithful (Pass 1)**\n\n"
                                    f"Factuality: **{entailed}/{total_claims} ({factuality_pct:.0f}%)** | Contradictions: **{contradictions}**"
                                )
                        else:
                            st.error(
                                f"🚨 **Blocked: Unverified Claims Detected**\n\n"
                                f"Factuality: **{entailed}/{total_claims} ({factuality_pct:.0f}%)** | Contradictions: **{contradictions}**"
                            )

                    with col2:
                        # Clinical Differential Synthesis
                        st.subheader("📝 Evidence-Grounded Clinical Summary")
                        if data.get("is_faithful"):
                            if data.get("self_rag_corrected"):
                                st.caption("✨ *Self-RAG Corrective Loop refined initial draft to eliminate unentailed claims.*")
                            st.info(data["summary"])
                        else:
                            st.error(
                                "⛔ **Report Suppressed Due to Verification Failure**\n\n"
                                "Even after the 1-step Self-RAG rewrite, the BioLinkBERT-MedNLI verifier detected "
                                "claims that contradict or extrapolate beyond the retrieved PubMed literature.\n\n"
                                "Please review the raw PubMed evidence below directly."
                            )
                            with st.expander("⚠️ View Unverified Draft (Clinician Audit Only)"):
                                st.warning("This draft failed mathematical entailment verification and must NOT be used for clinical decisions.")
                                st.markdown(data["summary"])

                        # Sentence-by-Sentence MedNLI Audit Breakdown
                        claim_details = ver.get("claim_details", [])
                        if claim_details:
                            with st.expander("🔬 Sentence-by-Sentence MedNLI Verification Audit"):
                                for i, claim in enumerate(claim_details, 1):
                                    status = claim.get("status", "neutral")
                                    icon = "✅" if status == "entailed" else ("❌" if status == "contradicted" else "⚠️")
                                    st.markdown(f"{icon} **[{status.upper()}]** {claim['sentence']}")

                        # Retrieved PubMed Literature with PMID Links
                        with st.expander("📚 Retrieved PubMed Literature Evidence", expanded=True):
                            evidence_docs = data.get("evidence", [])
                            evidence_meta = data.get("evidence_metadata", [])
                            for i, doc in enumerate(evidence_docs):
                                meta = evidence_meta[i] if i < len(evidence_meta) else {}
                                pmid = meta.get("pmid")
                                target_d = meta.get("retrieved_for_disease", "")
                                rerank_sc = meta.get("rerank_score")

                                header_parts = [f"**Document {i + 1}**"]
                                if pmid:
                                    header_parts.append(f"[PMID: {pmid}](https://pubmed.ncbi.nlm.nih.gov/{pmid}/)")
                                if target_d:
                                    header_parts.append(f"*(Candidate: {target_d})*")
                                if rerank_sc is not None:
                                    header_parts.append(f"• Rerank: `{rerank_sc:.2f}`")

                                st.markdown(" | ".join(header_parts))
                                st.markdown(doc)
                                st.divider()

            except requests.exceptions.ConnectionError:
                st.error("Backend connection failed. Ensure FastAPI is running on port 8000 (`uvicorn backend:app --reload --port 8000`).")
            except Exception as e:
                st.error(f"Unexpected error: {e}")
