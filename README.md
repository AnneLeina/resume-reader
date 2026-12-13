# Resume Screener

A local Streamlit app for comparing resume text with a job description. It includes a transparent TF-IDF baseline, optional sentence embeddings, and a small logistic-regression training and evaluation path.

## Run locally

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit. To enable the optional dense sentence-embedding representation:

```powershell
python -m pip install -r requirements-embeddings.txt
```

The first embedding run downloads `all-MiniLM-L6-v2`. The lightweight TF-IDF option works offline after the required packages are installed.

## Scoring

The default score combines TF-IDF cosine similarity (65%) with coverage of the user-supplied required terms (35%). With no required terms, the score is TF-IDF cosine similarity alone. Sentence embeddings replace TF-IDF similarity while preserving the explicit term-coverage component. The review view shows the components and missing terms; these are text-matching signals, not an assessment of candidate quality.

The optional model accepts a CSV with `job_description`, `resume_text`, and binary `label` columns (`1` for a positive match, `0` for a negative match). It makes a stratified 75/25 train/test split, reports precision, recall, F1, accuracy, and a confusion matrix, then fits the model on the full uploaded dataset for use in the review tab. The held-out metrics are a basic check only: small, biased, or unrepresentative examples can give misleading results. The model is not calibrated or validated for employment decisions.

## Privacy and limitations

Resume text is parsed in the running app and is not written to disk by this project. Do not upload sensitive data unless permitted by your organization's policies. Avoid protected attributes in training examples, and do not use automated scores as the sole basis for hiring, rejection, or any other consequential employment decision. PDF files need selectable text; scanned-image PDFs are not OCR-processed.

## Accounts and preferences

The app can use Supabase Auth for email/password signup, email verification, login, password recovery, and account deletion. Resumes, scores, and trained models remain session-only. Only default required terms and the preferred text representation are stored in Supabase, protected by row-level security so a user can only access their own row.

To enable account features:

1. Create a Supabase project and enable email/password authentication and email confirmation.
2. Set the app's Supabase project URL and publishable/anon key as Streamlit secrets, using `.streamlit/secrets.toml.example` as the shape. Never put a service-role key in Streamlit secrets or source control.
3. Apply `supabase/migrations/202612120001_user_preferences.sql` to the project.
4. Deploy the `delete-account` Edge Function with `supabase functions deploy delete-account`. Keep `verify_jwt` enabled. The function verifies the caller's JWT and derives the user id from that verified identity before deleting the account.
5. In Supabase Auth email templates, ensure signup confirmation and password recovery emails include the one-time token (`{{ .Token }}`), and make sure email confirmation is enabled. Users enter that code in the app.
6. Add the deployed Streamlit app URL to Supabase's allowed redirect URLs if you customize email templates to redirect back into the app.

With no Supabase secrets configured, the app continues in guest mode and clearly indicates that account preferences are not saved. Supabase project configuration, email delivery, migration application, and Edge Function deployment are external setup steps; they must be completed before hosted account flows can succeed.

## Deploy to Streamlit Cloud

1. Push this project to a GitHub repository.
2. In Streamlit Community Cloud, choose **Deploy an app** and select the repository.
3. Set the main file to `app.py` and use `requirements.txt`.
4. After the first successful deployment, configure a custom subdomain such as `resume.pythonware.com` through **App settings > General > Custom subdomain**.
5. Add a DNS `CNAME` record for the subdomain that points to the value supplied by Streamlit.

A URL path such as `pythonware.com/resume-screener` is not available as a direct Streamlit Cloud domain. To host it under that path, the existing `pythonware.com` server or CDN must proxy `/resume-screener` to the Streamlit app and support WebSocket proxying.