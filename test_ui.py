import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


class InterfaceTests(unittest.TestCase):
    def make_app(self):
        return AppTest.from_file("app.py", default_timeout=90).run()

    def test_hike_is_the_default_entry_point(self):
        app = self.make_app()
        self.assertFalse(app.exception)
        self.assertEqual(app.title[0].value, "Мой первый поход")
        self.assertTrue(app.chat_input)
        self.assertFalse(app.number_input)

    def test_chat_preserves_state_and_renders_download(self):
        saved = {"slots": {"location": "Ала-Арча", "experience": "novice"}}
        planned = {"slots": {**saved["slots"], "duration": "3h"}}
        with patch("dialogue.respond", side_effect=[
            {"answer": "Сколько времени у вас есть?", "state": saved, "sources": [],
             "status": "clarification", "topic": None, "confidence": .25},
            {"answer": "Вот план.", "state": planned, "sources": [],
             "status": "ok", "plan": "## Ала-Арча · 3 часа", "topic": "gear", "confidence": .65},
            {"answer": "Оплата через терминал.", "state": planned, "sources": [],
             "status": "ok", "topic": "permits", "confidence": .65},
            {"answer": "Сколько времени на другое место?", "state": {"slots": {"location": "Каракол"}},
             "sources": [], "status": "clarify"},
        ]) as respond:
            app = self.make_app()
            app.chat_input[0].set_value("Хочу впервые в Ала-Арчу").run()
            app.chat_input[0].set_value("Часа три").run()
            self.assertFalse(app.exception)
            self.assertEqual(respond.call_args.args, ("Часа три", saved))
            self.assertTrue(app.get("download_button"))
            self.assertNotIn("65%", " ".join(element.value for element in app.markdown))
            app.chat_input[0].set_value("А как оплатить вход?").run()
            self.assertTrue(app.get("download_button"))
            app.chat_input[0].set_value("Теперь в Каракол").run()
            self.assertFalse(app.get("download_button"))

    def test_hike_can_start_over(self):
        with patch("dialogue.respond", return_value={
            "answer": "Куда вы хотите пойти?", "state": {"hours": 3},
            "sources": [], "status": "clarification",
        }):
            app = self.make_app()
            app.chat_input[0].set_value("Помоги с первым походом").run()
            next(button for button in app.button if button.label == "Начать заново").click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.chat_message)
            self.assertNotIn("hike_dialogue", app.session_state)


if __name__ == "__main__":
    unittest.main()
