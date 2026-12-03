import json
import unittest
from unittest.mock import patch

from rag import _answer, _generate, ask_docs


class CitationTests(unittest.TestCase):
    chunks = [
        ("gear", "Route description", "https://example.org/route", "The ridge has loose rocks."),
        ("health", "Safety guide", "https://example.org/health", "Original source text."),
    ]

    def generate(self, answer, citations, grounded=True):
        response = {"choices": [{"message": {"content": json.dumps({
            "answer": answer, "citations": citations,
        })}}]}
        with patch("rag._post", return_value=response), patch("rag._grounded", return_value=grounded):
            return _generate("http://127.0.0.1:1234/v1", "test", "Question?", self.chunks, [1, 0])

    def test_citation_id_selects_original_passage(self):
        result = self.generate("Answer in question language", [1])
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["sources"], [{
            "title": "Safety guide", "url": "https://example.org/health",
            "excerpt": "Original source text.",
        }])

    def test_no_supported_facts(self):
        self.assertEqual(self.generate("", [])["status"], "no_answer")

    def test_invalid_citation_is_protocol_error(self):
        for citation in (0, 3, True):
            with self.subTest(citation=citation), self.assertRaises(ValueError):
                self.generate("Answer", [citation])

    def test_unbacked_numeric_claim_is_not_displayed(self):
        self.assertEqual(self.generate("It costs 250", [1])["status"], "no_answer")

    def test_trailing_model_citation_marker_is_stripped(self):
        self.assertEqual(self.generate("Supported fact. ID: [1].", [1])["answer"], "Supported fact.")

    def test_semantic_rejection_is_a_refusal(self):
        result = self.generate("A claim about a different location.", [1], grounded=False)
        self.assertEqual(result["status"], "no_answer")
        self.assertEqual(result["sources"], [])

    def test_kyrgyz_requests_kyrgyz_and_localizes_refusals(self):
        response = {"choices": [{"message": {"content": '{"answer":"","citations":[]}'}}]}
        with patch("rag._post", return_value=response) as post:
            result = _generate("http://127.0.0.1:1234/v1", "test", "Жол кандай?",
                               self.chunks, [0], answer_language="ky")
        self.assertIn("кыргыз тилинде", post.call_args.args[2]["messages"][0]["content"])
        self.assertEqual(result["status"], "no_answer")
        self.assertIn("маалымат жетишсиз", result["answer"])

    def test_visa_eligibility_directs_user_to_official_lookup(self):
        with patch("rag._post") as post:
            result = ask_docs("Нужна ли виза гражданину Швеции?")
        post.assert_not_called()
        self.assertEqual(result["status"], "no_answer")
        self.assertIn("evisa.e-gov.kg", result["answer"])

    def test_repeat_reuses_only_answer_for_same_ranked_evidence(self):
        options = ("http://127.0.0.1:1234/v1", "cache-test", "Question?", self.chunks)
        with patch("rag._generate", return_value={"status": "ok", "answer": "Verified", "sources": []}) as gen:
            _answer(*options, [0], None, "ky")
            _answer(*options, [0], None, "ky")
            _answer(*options, [1], None, "ky")
        self.assertEqual(gen.call_count, 2)
