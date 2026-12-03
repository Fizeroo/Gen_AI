import unittest
from unittest.mock import Mock, patch

from dialogue import respond


class HikingDialogueTests(unittest.TestCase):
    def test_plan_correction_and_new_place(self):
        backend = Mock()
        first = respond("Хочу впервые пойти в Ала-Арчу", ask_docs=backend)
        self.assertEqual(first["status"], "clarify")
        self.assertIn("Альплагеря", first["answer"])
        self.assertLessEqual(first["answer"].count("?"), 2)
        followup = respond("Часа три, в субботу", first["state"], ask_docs=backend)
        self.assertEqual(followup["state"]["slots"]["experience"], "novice")
        self.assertIn("3 часа", followup["plan"])
        self.assertIn("Разбитое сердце", followup["plan"])
        self.assertNotIn("оплат", followup["plan"])
        correction = respond("Не в субботу, а в январе, со мной родители",
                             followup["state"], ask_docs=backend)
        self.assertIn("январь", correction["plan"])
        self.assertIn("с родителями", correction["plan"])
        changed = respond("Теперь хочу в Ала-Куль", correction["state"], ask_docs=backend)
        self.assertEqual(changed["state"]["slots"]["location"], "Ала-Куль")
        self.assertIsNone(changed["state"]["slots"]["duration"])
        self.assertIsNone(changed["state"]["slots"]["when"])
        self.assertFalse(changed["plan"])
        backend.assert_not_called()

    @patch("dialogue.classify", return_value={"topic": "gear", "confidence": 0.7})
    def test_narrow_questions_remain_direct(self, classify):
        backend = Mock(return_value={"status": "ok", "answer": "Ответ из документа.", "sources": []})
        reply = respond("Как зарегистрировать группу в МЧС перед походом?", ask_docs=backend)
        self.assertEqual(reply["status"], "ok")
        self.assertFalse(reply["plan"])
        backend.assert_called_once()
        classify.assert_called_once()
        reply = respond("Как оплачивается вход?", ask_docs=backend)
        self.assertEqual(reply["topic"], "permits")
        self.assertEqual(backend.call_args.kwargs["passages"][0]["url"], "https://alaarchapark.com/")

    def test_live_access_is_uncertain(self):
        backend = Mock()
        reply = respond("Тропа открыта сегодня?", ask_docs=backend)
        self.assertEqual(reply["status"], "no_answer")
        self.assertFalse(reply["sources"])
        backend.assert_not_called()


if __name__ == "__main__":
    unittest.main()
