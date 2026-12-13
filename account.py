from __future__ import annotations

from dataclasses import dataclass
from typing import Any, MutableMapping

import requests
from supabase_auth import SyncGoTrueClient


@dataclass(frozen=True)
class SupabaseConfig:
    url: str
    anon_key: str


def build_auth_client(
    session_state: MutableMapping[str, Any], config: SupabaseConfig
) -> SyncGoTrueClient:
    if session_state.get("_supabase_config") != config:
        session_state["_supabase_config"] = config
        session_state["supabase_auth_client"] = SyncGoTrueClient(
            url=f"{config.url.rstrip('/')}/auth/v1",
            headers={"apikey": config.anon_key},
            flow_type="pkce",
        )
    return session_state["supabase_auth_client"]


def get_supabase_config(secrets: MutableMapping[str, Any]) -> SupabaseConfig | None:
    settings = secrets.get("supabase", {})
    url = settings.get("url") or secrets.get("SUPABASE_URL")
    anon_key = settings.get("anon_key") or secrets.get("SUPABASE_ANON_KEY")
    if not url or not anon_key:
        return None
    return SupabaseConfig(str(url), str(anon_key))


def load_preferences(
    config: SupabaseConfig, user_id: str, access_token: str
) -> dict[str, str]:
    response = requests.get(
        f"{config.url.rstrip('/')}/rest/v1/user_preferences",
        params={
            "select": "required_terms,text_representation",
            "user_id": f"eq.{user_id}",
            "limit": "1",
        },
        headers={
            "apikey": config.anon_key,
            "Authorization": f"Bearer {access_token}",
        },
        timeout=(3, 10),
    )
    response.raise_for_status()
    rows = response.json()
    if not rows:
        return {"required_terms": "", "text_representation": "TF-IDF vectors"}
    return {
        "required_terms": str(rows[0].get("required_terms", "")),
        "text_representation": str(rows[0].get("text_representation", "TF-IDF vectors")),
    }


def save_preferences(
    config: SupabaseConfig,
    user_id: str,
    access_token: str,
    required_terms: str,
    text_representation: str,
) -> None:
    if text_representation not in {"TF-IDF vectors", "Sentence embeddings"}:
        raise ValueError("Unsupported text representation.")
    if len(required_terms) > 2_000:
        raise ValueError("Required terms must be 2,000 characters or fewer.")

    response = requests.post(
        f"{config.url.rstrip('/')}/rest/v1/user_preferences",
        params={"on_conflict": "user_id"},
        headers={
            "apikey": config.anon_key,
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json",
            "Prefer": "resolution=merge-duplicates,return=minimal",
        },
        json={
            "user_id": user_id,
            "required_terms": required_terms.strip(),
            "text_representation": text_representation,
        },
        timeout=(3, 10),
    )
    response.raise_for_status()


def delete_account(config: SupabaseConfig, access_token: str) -> None:
    response = requests.post(
        f"{config.url.rstrip('/')}/functions/v1/delete-account",
        headers={
            "apikey": config.anon_key,
            "Authorization": f"Bearer {access_token}",
        },
        timeout=(3, 15),
    )
    response.raise_for_status()


def clear_account_state(session_state: MutableMapping[str, Any]) -> None:
    for key in (
        "_supabase_config",
        "supabase_auth_client",
        "supabase_user_id",
        "supabase_preferences",
        "active_user_preferences",
        "auth_pending_email",
        "auth_pending_recovery_email",
        "auth_recovery_verified",
        "required_terms_text",
        "similarity_mode",
    ):
        session_state.pop(key, None)
