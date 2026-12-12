from __future__ import annotations

import io
import importlib.util

import pandas as pd
import streamlit as st
from docx import Document
from pypdf import PdfReader

from screener import (
    REQUIRED_COLUMNS,
    score_resume,
    train_and_evaluate,
)


st.set_page_config(page_title="Resume Screener | Resume-to-Role Review", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner="Loading sentence embedding model...")
def load_embedding_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("all-MiniLM-L6-v2")


def read_resume(uploaded_file: st.runtime.uploaded_file_manager.UploadedFile) -> str:
    data = uploaded_file.getvalue()
    extension = uploaded_file.name.rsplit(".", 1)[-1].lower()
    if extension == "pdf":
        return "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages)
    if extension == "docx":
        document = Document(io.BytesIO(data))
        return "\n".join(paragraph.text for paragraph in document.paragraphs)
    if extension == "txt":
        return data.decode("utf-8", errors="replace")
    raise ValueError(f"Unsupported file type: .{extension}")


def show_review_tab() -> None:
    st.subheader("Compare resumes with a role")
    st.caption(
        "Text matching is an assistive review signal, not a measure of candidate quality. "
        "Review the source documents and make decisions with qualified human judgment."
    )

    job_description = st.text_area(
        "Job description",
        height=190,
        key="job_description",
    )
    st.caption("Paste the responsibilities and qualifications for this role.")
    required_terms_text = st.text_input(
        "Required terms (optional; comma-separated)",
    )
    st.caption("Separate required skills or terms with commas.")

    model_ready = st.session_state.get("trained_model") is not None
    score_mode = st.radio(
        "Scoring method",
        ["Transparent baseline", "Trained model"] if model_ready else ["Transparent baseline"],
        horizontal=True,
        help="The baseline combines text similarity and required-term coverage. The trained model uses your labeled examples.",
    )
    similarity_mode = st.selectbox(
        "Text representation",
        ["TF-IDF vectors", "Sentence embeddings"],
        disabled=score_mode == "Trained model",
        help="Sentence embeddings are optional and require installing the embedding extra.",
    )
    if similarity_mode == "Sentence embeddings" and importlib.util.find_spec("sentence_transformers") is None:
        st.info("Sentence embeddings are not installed. Run `pip install -r requirements-embeddings.txt` to enable them.")

    resume_files = st.file_uploader(
        "Resume files",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        help="Files are processed in this app session and are not saved to disk.",
    )
    if not resume_files:
        st.info("No resumes added yet. Enter a job description and upload PDF, DOCX, or TXT files to begin.")

    if st.button("Score resumes", type="primary", disabled=not job_description.strip() or not resume_files):
        parsed_resumes: list[tuple[str, str]] = []
        for uploaded_file in resume_files:
            try:
                resume_text = read_resume(uploaded_file)
                if resume_text.strip():
                    parsed_resumes.append((uploaded_file.name, resume_text))
                else:
                    st.warning(f"No selectable text found in {uploaded_file.name}.")
            except Exception as error:
                st.error(f"Could not read {uploaded_file.name}: {error}")

        if parsed_resumes:
            encoder = None
            if similarity_mode == "Sentence embeddings" and score_mode != "Trained model":
                if importlib.util.find_spec("sentence_transformers") is None:
                    st.stop()
                try:
                    encoder = load_embedding_model()
                except Exception as error:
                    st.error(f"Could not load sentence embeddings. Check your connection or switch to TF-IDF. Details: {error}")
                    st.stop()

            required_terms = [term.strip() for term in required_terms_text.split(",") if term.strip()]
            rows = []
            trained_model = st.session_state.get("trained_model") if score_mode == "Trained model" else None
            with st.spinner("Comparing resume text..."):
                for filename, resume_text in parsed_resumes:
                    try:
                        result = score_resume(
                            job_description=job_description,
                            resume_text=resume_text,
                            required_terms=required_terms,
                            encoder=encoder,
                            trained_model=trained_model,
                        )
                        rows.append(
                            {
                                "Resume": filename,
                                "Match signal": f"{result['score']:.0f}%",
                                "Text similarity": f"{result['similarity']:.0f}%",
                                "Required terms": f"{result['coverage']:.0f}%" if required_terms else "Not set",
                                "Matched terms": ", ".join(result["matched_terms"]) or "None found",
                                "Missing terms": ", ".join(result["missing_terms"]) or "None",
                            }
                        )
                    except Exception as error:
                        st.error(f"Could not score {filename}. Check the text and try again. Details: {error}")
            if rows:
                st.success(f"Scored {len(rows)} resume{'s' if len(rows) != 1 else ''}.")
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
                st.caption("Text similarity and term coverage are approximate. A high score is not a recommendation to hire.")
            else:
                st.warning("No resumes could be scored. Try files with selectable text and score them again.")


def show_evaluation_tab() -> None:
    st.subheader("Train and evaluate a simple model")
    st.write(
        "Upload labeled job-description and resume pairs. The app holds out a stratified test set, "
        "reports precision, recall, F1, and accuracy, then trains a model on all uploaded examples."
    )
    st.code("job_description,resume_text,label\n\"Role requirements...\",\"Candidate experience...\",1", language="csv")
    st.caption("Use label 1 for a pair that should match and 0 for one that should not. Include varied examples; do not include protected traits as labels or features.")

    training_file = st.file_uploader("Labeled examples (CSV)", type=["csv"], key="training_csv")
    if training_file is None:
        st.info("No training data loaded. Upload a CSV with job_description, resume_text, and label columns to begin.")
    if training_file is not None:
        try:
            data = pd.read_csv(training_file)
            missing_columns = sorted(set(REQUIRED_COLUMNS) - set(data.columns))
            if missing_columns:
                st.error(f"CSV is missing columns: {', '.join(missing_columns)}")
            else:
                st.write(f"Loaded {len(data)} labeled examples.")
                st.dataframe(data.loc[:, REQUIRED_COLUMNS].head(5), use_container_width=True, hide_index=True)
                if st.button("Evaluate and train", type="primary"):
                    try:
                        metrics, model = train_and_evaluate(data)
                        st.session_state["trained_model"] = model
                        st.success("Evaluation complete. The model was then fit on all uploaded examples.")
                        metric_columns = st.columns(4)
                        for column, metric in zip(metric_columns, ("precision", "recall", "f1", "accuracy")):
                            column.metric(metric.title(), f"{metrics[metric]:.2f}")
                        st.caption(
                            f"Held-out test set: {metrics['test_examples']} examples. "
                            "Small or unrepresentative datasets can produce misleading metrics; "
                            "this model is not validated for employment decisions."
                        )
                        st.dataframe(
                            pd.DataFrame(
                                metrics["confusion_matrix"],
                                index=["Actual 0", "Actual 1"],
                                columns=["Predicted 0", "Predicted 1"],
                            ),
                            use_container_width=True,
                        )
                    except ValueError as error:
                        st.error(str(error))
        except Exception as error:
            st.error(f"Could not read the CSV: {error}")

    if st.session_state.get("trained_model") is not None:
        st.success("A trained model is available in this session. Choose Trained model on the review tab to use it.")


def show_onboarding() -> None:
    st.title("Resume Screener")
    st.subheader("Before you begin")
    st.write("Compare resume text with a role description using transparent text-matching signals.")
    st.info("Uploaded files and any trained model stay in this app session; this app does not save them to a database.")
    st.warning("Scores are assistive review signals, not measures of candidate quality or hiring recommendations.")

    acknowledged = st.checkbox("I understand the limits of automated resume matching.")
    if st.button("Continue to Resume Screener", type="primary", disabled=not acknowledged):
        st.session_state["onboarding_complete"] = True
        st.rerun()


if not st.session_state.get("onboarding_complete", False):
    show_onboarding()
    st.stop()


st.title("Resume Screener")
st.caption("Local resume-to-role text matching with an optional, measurable training path")
review_tab, evaluation_tab = st.tabs(["Review resumes", "Train & evaluate"])
with review_tab:
    show_review_tab()
with evaluation_tab:
    show_evaluation_tab()