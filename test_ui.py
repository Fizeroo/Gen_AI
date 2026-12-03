import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


class InterfaceTests(unittest.TestCase):
    def test_prediction_boundaries_and_validation(self):
        app = AppTest.from_file("app.py", default_timeout=60).run()
        self.assertFalse(app.exception)
        app.button[0].click().run()
        self.assertEqual(app.metric[0].value, "54.8%")
        for height, age in [(5407, 15), (8850, 80)]:
            app.number_input(key="height").set_value(height)
            app.number_input(key="age").set_value(age)
            app.button[0].click().run()
            self.assertFalse(app.error)
            self.assertTrue(app.metric)
        for height, age in [(8000, 81), (3800, 35)]:
            app.number_input(key="height").set_value(height)
            app.number_input(key="age").set_value(age)
            app.button[0].click().run()
            self.assertTrue(app.error)
            self.assertFalse(app.metric)

    def test_docs_only_and_server_error(self):
        result = {"status": "error", "answer": "Connection refused", "sources": []}
        with patch("rag.ask_docs", return_value=result) as ask:
            app = AppTest.from_file("app.py", default_timeout=60).run()
            app.chat_input[0].set_value("Что взять для похода на 3800 м?").run()
            self.assertTrue(app.warning)
            self.assertFalse(app.metric)
            ask.assert_called_once()

    def test_one_reply_contains_prediction_and_citation(self):
        source = {"title": "Example source", "url": "https://example.org/",
                  "excerpt": "Example source excerpt"}
        result = {"status": "ok", "answer": "Example grounded answer", "sources": [source]}
        with patch("rag.ask_docs", return_value=result) as ask:
            app = AppTest.from_file("app.py", default_timeout=60).run()
            app.button[0].click().run()
            app.button[1].click().run()
            reply = app.chat_message[1]
            self.assertIn("54.8%", reply.markdown[0].value)
            self.assertIn(result["answer"], [text.value for text in reply.text])
            self.assertIn(source["excerpt"], [text.value for text in reply.text])
            self.assertFalse(app.exception)
            ask.assert_called_once()


if __name__ == "__main__":
    unittest.main()
