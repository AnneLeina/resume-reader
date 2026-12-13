from __future__ import annotations

import io
import importlib
import importlib.util
from typing import Any

import pandas as pd
import streamlit as st
from docx import Document
from pypdf import PdfReader
from supabase_auth import SyncGoTrueClient

from account import (
    SupabaseConfig,
    build_auth_client,
    clear_account_state,
    delete_account,
    get_supabase_config,
    load_preferences,
    save_preferences,
)
from screener import (
    REQUIRED_COLUMNS,
    score_resume,
    train_and_evaluate,
)


st.set_page_config(page_title="Resume Screener | Resume-to-Role Review", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner="Loading sentence embedding model...")
def load_embedding_model():
    sentence_transformer_module = importlib.import_module("sentence_transformers")
    return sentence_transformer_module.SentenceTransformer("all-MiniLM-L6-v2")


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


def get_configured_supabase() -> SupabaseConfig | None:
    try:
        return get_supabase_config(st.secrets)
    except Exception:
        return None


def authenticate_user(config: SupabaseConfig) -> tuple[SyncGoTrueClient, Any] | None:
    client = build_auth_client(st.session_state, config)
    session = client.get_session()
    if session is None:
        return None
    try:
        response = client.get_user(session.access_token)
    except Exception:
        return None
    if response is None or response.user is None:
        return None
    return client, response.user


def clear_user_session() -> None:
    clear_account_state(st.session_state)
    for key in (
        "trained_model",
        "job_description",
        "required_terms_text",
        "required_terms",
        "similarity_mode",
        "resume_files",
        "training_csv",
        "onboarding_complete",
    ):
        st.session_state.pop(key, None)


def show_auth_gate(config: SupabaseConfig) -> bool:
    st.title("Resume Screener")
    st.subheader("Sign in to continue")
    st.caption("Your account stores only your review preferences. Resumes and trained models stay in the current app session.")

    client = build_auth_client(st.session_state, config)
    pending_email = st.session_state.get("auth_pending_email", "")
    login_tab, signup_tab, verify_tab, reset_tab = st.tabs(
        ["Log in", "Sign up", "Verify email", "Reset password"]
    )

    with login_tab:
        with st.form("login_form"):
            email = st.text_input("Email address", key="login_email")
            password = st.text_input("Password", type="password", key="login_password")
            login_submitted = st.form_submit_button("Log in", type="primary")
        if login_submitted:
            try:
                with st.spinner("Signing in..."):
                    client.sign_in_with_password({"email": email.strip(), "password": password})
                st.success("Signed in.")
                st.rerun()
            except Exception as error:
                st.error(f"Could not sign in. Check your email and password, and verify your email address. Details: {error}")

    with signup_tab:
        with st.form("signup_form"):
            email = st.text_input("Email address", key="signup_email")
            password = st.text_input("Password", type="password", key="signup_password")
            confirm_password = st.text_input("Confirm password", type="password", key="signup_password_confirm")
            signup_submitted = st.form_submit_button("Create account", type="primary")
        if signup_submitted:
            if password != confirm_password:
                st.error("The passwords do not match.")
            elif len(password) < 8:
                st.error("Use a password with at least 8 characters.")
            elif not email.strip():
                st.error("Enter your email address.")
            else:
                try:
                    with st.spinner("Creating your account..."):
                        response = client.sign_up({"email": email.strip(), "password": password})
                    if response.session is None:
                        st.session_state["auth_pending_email"] = email.strip()
                        st.success("Account created. Enter the verification code sent to your email.")
                    else:
                        st.success("Account created and signed in.")
                        st.rerun()
                except Exception as error:
                    st.error(f"Could not create the account. Check the email and try another password. Details: {error}")

    with verify_tab:
        st.caption("Enter the one-time code from the confirmation email. You can also paste the link token if your email template uses a token-hash link.")
        with st.form("verify_email_form"):
            email = st.text_input("Email address", value=pending_email, key="verify_email")
            verification_value = st.text_input("Email code or token hash", key="verify_code")
            verify_submitted = st.form_submit_button("Verify and continue", type="primary")
        if verify_submitted:
            try:
                with st.spinner("Verifying code..."):
                    if len(verification_value.strip()) > 40:
                        client.verify_otp(
                            {"token_hash": verification_value.strip(), "type": "email"}
                        )
                    else:
                        client.verify_otp(
                            {"email": email.strip(), "token": verification_value.strip(), "type": "email"}
                        )
                st.session_state.pop("auth_pending_email", None)
                st.success("Email verified. Your account is ready.")
                st.rerun()
            except Exception as error:
                st.error(f"That code could not be verified. Request a fresh code and try again. Details: {error}")
        with st.form("resend_verification_form"):
            resend_email = st.text_input("Resend code to", value=pending_email, key="resend_email")
            resend_submitted = st.form_submit_button("Resend verification code")
        if resend_submitted:
            try:
                with st.spinner("Sending verification code..."):
                    client.resend({"type": "signup", "email": resend_email.strip()})
                st.success("A new verification email has been sent.")
            except Exception as error:
                st.error(f"Could not resend the verification email. Wait a moment and try again. Details: {error}")

    with reset_tab:
        pending_recovery_email = st.session_state.get("auth_pending_recovery_email", "")
        with st.form("reset_request_form"):
            reset_email = st.text_input("Account email", value=pending_recovery_email, key="reset_email")
            reset_submitted = st.form_submit_button("Send password reset code", type="primary")
        if reset_submitted:
            try:
                with st.spinner("Sending password reset email..."):
                    client.reset_password_for_email(reset_email.strip())
                st.session_state["auth_pending_recovery_email"] = reset_email.strip()
                st.success("If an account exists for that address, a reset email has been sent. Enter its recovery code in Verify email.")
            except Exception as error:
                st.error(f"Could not send the reset email. Check the address and try again. Details: {error}")

        if pending_recovery_email:
            with st.form("new_password_form"):
                recovery_code = st.text_input("Password reset code", key="recovery_code")
                new_password = st.text_input("New password", type="password", key="new_password")
                confirm_new_password = st.text_input("Confirm new password", type="password", key="confirm_new_password")
                update_password_submitted = st.form_submit_button("Verify code and update password", type="primary")
            if update_password_submitted:
                if len(new_password) < 8:
                    st.error("Use a password with at least 8 characters.")
                elif new_password != confirm_new_password:
                    st.error("The passwords do not match.")
                else:
                    try:
                        with st.spinner("Verifying code and updating password..."):
                            client.verify_otp(
                                {"email": pending_recovery_email, "token": recovery_code.strip(), "type": "recovery"}
                            )
                            client.update_user({"password": new_password})
                        st.session_state.pop("auth_pending_recovery_email", None)
                        st.success("Password updated. Log in with your new password.")
                    except Exception as error:
                        st.error(f"Could not verify the code or update the password. Request another code and try again. Details: {error}")

    return False


def show_account_settings(config: SupabaseConfig, client: SyncGoTrueClient, user: Any) -> None:
    user_id = str(user.id)
    access_token = client.get_session().access_token
    st.sidebar.caption(f"Signed in as {user.email}")
    if st.sidebar.button("Log out", key="logout_button"):
        try:
            client.sign_out()
        except Exception as error:
            st.sidebar.error(f"Could not fully revoke the session: {error}")
        clear_user_session()
        st.rerun()

    with st.sidebar.expander("Review preferences"):
        preference_key = f"supabase_preferences:{user_id}"
        if preference_key not in st.session_state:
            try:
                with st.spinner("Loading saved preferences..."):
                    st.session_state[preference_key] = load_preferences(config, user_id, access_token)
            except Exception as error:
                st.error(f"Could not load preferences. They will remain unchanged until the connection returns. Details: {error}")
                st.session_state[preference_key] = {"required_terms": "", "text_representation": "TF-IDF vectors"}

        preferences = st.session_state[preference_key]
        st.session_state["active_user_preferences"] = preferences
        with st.form("preferences_form"):
            required_terms = st.text_input("Default required terms", value=preferences["required_terms"])
            text_representation = st.selectbox(
                "Default text representation",
                ["TF-IDF vectors", "Sentence embeddings"],
                index=0 if preferences["text_representation"] == "TF-IDF vectors" else 1,
            )
            preferences_submitted = st.form_submit_button("Save preferences")
        if preferences_submitted:
            try:
                with st.spinner("Saving preferences..."):
                    save_preferences(config, user_id, access_token, required_terms, text_representation)
                st.session_state[preference_key] = {
                    "required_terms": required_terms.strip(),
                    "text_representation": text_representation,
                }
                st.session_state["active_user_preferences"] = st.session_state[preference_key]
                st.success("Preferences saved.")
            except Exception as error:
                st.error(f"Could not save preferences. Check your connection and try again. Details: {error}")

    with st.sidebar.expander("Delete account"):
        st.warning("This permanently deletes your account and saved preferences. Resumes are not stored by this app.")
        with st.form("delete_account_form"):
            password = st.text_input("Confirm with your password", type="password", key="delete_password")
            confirmation = st.text_input("Type DELETE to confirm", key="delete_confirmation")
            delete_submitted = st.form_submit_button("Permanently delete account", type="primary")
        if delete_submitted:
            if confirmation != "DELETE":
                st.error("Type DELETE exactly to confirm account deletion.")
            elif not password:
                st.error("Enter your password to re-confirm your identity.")
            else:
                try:
                    with st.spinner("Verifying identity and deleting account..."):
                        fresh_session = client.sign_in_with_password({"email": user.email, "password": password}).session
                        if fresh_session is None:
                            raise ValueError("Please verify your email before deleting the account.")
                        delete_account(config, fresh_session.access_token)
                    clear_user_session()
                    st.success("Your account and saved preferences have been deleted.")
                    st.rerun()
                except Exception as error:
                    st.error(f"Could not delete the account. Re-check your password and try again. Details: {error}")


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
        value=st.session_state.get("active_user_preferences", {}).get("required_terms", ""),
        key="required_terms_text",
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
        index=0 if st.session_state.get("active_user_preferences", {}).get("text_representation") != "Sentence embeddings" else 1,
        disabled=score_mode == "Trained model",
        key="similarity_mode",
        help="Sentence embeddings are optional and require installing the embedding extra.",
    )
    if similarity_mode == "Sentence embeddings" and importlib.util.find_spec("sentence_transformers") is None:
        st.info("Sentence embeddings are not installed. Run `pip install -r requirements-embeddings.txt` to enable them.")

    resume_files = st.file_uploader(
        "Resume files",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        key="resume_files",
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


supabase_config = get_configured_supabase()
if supabase_config is not None:
    authentication = authenticate_user(supabase_config)
    if authentication is None:
        show_auth_gate(supabase_config)
        st.stop()
    auth_client, auth_user = authentication
    show_account_settings(supabase_config, auth_client, auth_user)
else:
    st.info("Account features are not configured. You are using guest mode; session data is not saved.")


st.title("Resume Screener")
st.caption("Local resume-to-role text matching with an optional, measurable training path")
review_tab, evaluation_tab = st.tabs(["Review resumes", "Train & evaluate"])
with review_tab:
    show_review_tab()
with evaluation_tab:
    show_evaluation_tab()