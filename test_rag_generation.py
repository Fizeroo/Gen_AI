import json
import unittest
from unittest.mock import patch

from rag import _generate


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
