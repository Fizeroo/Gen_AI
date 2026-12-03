import os
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

os.environ["TIAN_SHAN_NO_WARMUP"] = "1"


class InterfaceTests(unittest.TestCase):
    def make_app(self):
        return AppTest.from_file("app.py", default_timeout=90).run()

    def text(self, app):
        return " ".join(element.value for element in app.markdown)

    def test_hike_is_the_default_entry_point(self):
        app = self.make_app()
        self.assertFalse(app.exception)
        self.assertEqual(app.title[0].value, "Мой первый поход")
        self.assertTrue(app.chat_input)
        self.assertFalse(app.number_input)

    def test_first_hike_dialogue_renders_card_without_model_calls(self):
        with patch("rag.ask_docs") as backend:
            app = self.make_app()
            app.chat_input[0].set_value("Я хочу пойти в горы в ала арчу, но я новичок и ничего не знаю").run()
            self.assertFalse(app.exception)
            self.assertIn("Альплагеря", self.text(app))
            self.assertFalse(app.get("download_button"))
            app.chat_input[0].set_value("На три часа, в субботу").run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state.hike_dialogue["slots"]["experience"], "novice")
            self.assertEqual(len(app.get("download_button")), 2)
            self.assertTrue(any("Разбитое сердце" in s.value for s in [*app.subheader, *app.markdown]))
            self.assertTrue(app.warning)
            self.assertNotIn("%", " ".join(badge.proto.label for badge in app.get("badge")
                                           if hasattr(badge, "proto")))
            backend.assert_not_called()

    def test_direct_answer_shows_badge_and_sources(self):
        with patch("dialogue.classify", return_value={"topic": "permits", "confidence": .65}), \
             patch("rag.ask_docs", return_value={
                 "status": "ok", "answer": "Оплата безналичная: терминал, QR-код или карта.",
                 "sources": [{"title": "Ала-Арча — оплата входа", "url": "https://alaarchapark.com/visit",
                              "excerpt": "Оплата на КПП безналичная."}]}):
            app = self.make_app()
            app.chat_input[0].set_value("Как оплачивается вход?").run()
            self.assertFalse(app.exception)
            self.assertIn("безналичная", self.text(app))
            self.assertTrue(app.expander)
            self.assertNotIn("65%", self.text(app))

    def test_hike_can_start_over(self):
        app = self.make_app()
        app.chat_input[0].set_value("Хочу впервые в Ала-Арчу").run()
        next(button for button in app.button if button.label == "Начать заново").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.chat_message)
        self.assertNotIn("hike_dialogue", app.session_state)


if __name__ == "__main__":
    unittest.main()
