import unittest
from unittest.mock import Mock, patch

from account import (
    SupabaseConfig,
    build_auth_client,
    clear_account_state,
    delete_account,
    load_preferences,
    save_preferences,
)


class AccountServiceTests(unittest.TestCase):
    def setUp(self):
        self.config = SupabaseConfig("https://project.supabase.co", "public-key")

    def test_auth_client_is_scoped_to_streamlit_session(self):
        state = {}
        first = build_auth_client(state, self.config)
        second = build_auth_client(state, self.config)
        self.assertIs(first, second)
        self.assertEqual(first._url, "https://project.supabase.co/auth/v1")

    @patch("account.requests.get")
    def test_missing_preferences_return_safe_defaults(self, get):
        get.return_value = Mock(status_code=200, json=lambda: [])
        preferences = load_preferences(self.config, "user-123", "access-token")
        self.assertEqual(
            preferences,
            {"required_terms": "", "text_representation": "TF-IDF vectors"},
        )
        self.assertEqual(get.call_args.kwargs["headers"]["Authorization"], "Bearer access-token")

    @patch("account.requests.post")
    def test_save_preferences_is_user_scoped_and_upserted(self, post):
        post.return_value = Mock(status_code=204)
        save_preferences(
            self.config,
            "user-123",
            "access-token",
            "  Python, SQL  ",
            "Sentence embeddings",
        )
        self.assertEqual(post.call_args.kwargs["json"]["user_id"], "user-123")
        self.assertEqual(post.call_args.kwargs["json"]["required_terms"], "Python, SQL")
        self.assertEqual(post.call_args.kwargs["params"]["on_conflict"], "user_id")

    @patch("account.requests.post")
    def test_invalid_preference_is_rejected_without_request(self, post):
        with self.assertRaises(ValueError):
            save_preferences(self.config, "user-123", "token", "Python", "unsupported")
        post.assert_not_called()

    @patch("account.requests.post")
    def test_account_delete_uses_user_bearer_token(self, post):
        post.return_value = Mock(status_code=200)
        delete_account(self.config, "user-access-token")
        self.assertEqual(
            post.call_args.kwargs["headers"]["Authorization"],
            "Bearer user-access-token",
        )

    def test_clear_account_state_removes_identity_and_preferences(self):
        state = {
            "supabase_auth_client": object(),
            "supabase_user_id": "user-123",
            "supabase_preferences": {"required_terms": "Python"},
            "job_description": "Keep the current review session separate",
        }
        clear_account_state(state)
        self.assertNotIn("supabase_auth_client", state)
        self.assertNotIn("supabase_user_id", state)
        self.assertIn("job_description", state)


if __name__ == "__main__":
    unittest.main()
