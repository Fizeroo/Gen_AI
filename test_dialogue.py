import unittest
from datetime import date
from unittest.mock import Mock, patch

import dialogue
from dialogue import build_card, card_html, respond

THURSDAY = date(2026, 12, 3)


@patch("dialogue._today", return_value=THURSDAY)
class HikingDialogueTests(unittest.TestCase):
    def test_first_hike_orientation_then_card(self, _):
        backend = Mock()
        first = respond("Я хочу пойти в горы в ала арчу, но я новичок и ничего не знаю", ask_docs=backend)
        self.assertEqual(first["status"], "clarify")
        self.assertIn("Альплагеря", first["answer"])
        self.assertIn("40 км", first["answer"])
        self.assertNotIn("оплат", first["answer"].casefold())
        self.assertEqual(first["answer"].count("?"), 1)
        self.assertTrue(first["sources"])
        followup = respond("На три часа, в субботу", first["state"], ask_docs=backend)
        self.assertEqual(followup["status"], "plan")
        self.assertEqual(followup["state"]["slots"]["experience"], "novice")
        card = followup["card"]
        self.assertEqual(card["route"]["id"], "broken_heart")
        self.assertEqual(card["alternative"]["id"], "tepshi")
        self.assertIn("5 декабря", card["date"])
        self.assertIn("3 часа", followup["plan"])
        self.assertTrue(any("Входит ли дорога" in item for item in card["missing"]))
        self.assertTrue(any("звоните в пятницу" in item for item in card["checks"]))
        backend.assert_not_called()

    def test_split_answers_keep_context(self, _):
        state = respond("Я хочу пойти в горы в ала арчу, но я новичок и ничего не знаю")["state"]
        reply = respond("часа три", state)
        self.assertEqual(reply["status"], "clarify")
        reply = respond("в субботу", reply["state"])
        self.assertEqual(reply["status"], "plan")
        self.assertEqual(reply["state"]["slots"]["duration"], "3h")
        self.assertEqual(reply["state"]["slots"]["location"], "Ала-Арча")

    def test_corrections_season_and_place(self, _):
        backend = Mock()
        reply = respond("Хочу впервые в Ала-Арчу на три часа в июле", ask_docs=backend)
        self.assertTrue(any("клещ" in item for item in reply["card"]["pack"]))
        reply = respond("Не в июле, а в январе", reply["state"], ask_docs=backend)
        self.assertIn("январь", reply["plan"])
        self.assertFalse(any("клещ" in item for item in reply["card"]["pack"]))
        self.assertTrue(any("снег и лёд" in item for item in reply["card"]["checks"]))
        reply = respond("Со мной родители", reply["state"], ask_docs=backend)
        self.assertIn("с родителями", reply["plan"])
        alternative = respond("А если на Иссык-Куль?", reply["state"], ask_docs=backend)
        self.assertEqual(alternative["state"]["slots"]["location"], "Иссык-Куль")
        self.assertEqual(alternative["state"]["slots"]["duration"], "3h")
        self.assertIsNone(alternative["card"]["route"]["id"])
        self.assertFalse(alternative["card"]["sources"])
        self.assertNotIn("Альплагер", alternative["plan"])
        changed = respond("Теперь хочу в Ала-Куль", reply["state"], ask_docs=backend)
        self.assertEqual(changed["state"]["slots"]["location"], "Ала-Куль")
        self.assertIsNone(changed["state"]["slots"]["duration"])
        self.assertIsNone(changed["state"]["slots"]["when"])
        self.assertFalse(changed["plan"])
        backend.assert_not_called()

    def test_route_choice_follows_time(self, _):
        slots = {**dialogue.new_state()["slots"], "location": "Ала-Арча", "when": "july",
                 "experience": "novice"}
        self.assertEqual(build_card({**slots, "duration": "2h"})[0]["route"]["id"], "broken_heart")
        self.assertNotIn("alternative", build_card({**slots, "duration": "2h"})[0])
        self.assertEqual(build_card({**slots, "duration": "half_day"})[0]["route"]["id"], "tepshi")
        experienced = build_card({**slots, "duration": "1d", "experience": "experienced"})[0]
        self.assertEqual(experienced["alternative"]["id"], "ak_sai")
        page = card_html(build_card({**slots, "duration": "3h"})[0])
        self.assertTrue(page.startswith("<!DOCTYPE html>"))
        self.assertIn("alaarchapark.com/trails", page)

    @patch("dialogue.classify", return_value={"topic": "gear", "confidence": 0.7})
    def test_narrow_questions_remain_direct(self, classify, _):
        backend = Mock(return_value={"status": "ok", "answer": "Ответ из документа.", "sources": []})
        reply = respond("Как зарегистрировать группу в МЧС перед походом?", ask_docs=backend)
        self.assertEqual(reply["status"], "ok")
        self.assertFalse(reply["plan"])
        backend.assert_called_once()
        self.assertNotIn("passages", backend.call_args.kwargs)
        reply = respond("Как оплачивается вход?", ask_docs=backend)
        self.assertEqual(reply["topic"], "permits")
        passages = backend.call_args.kwargs["passages"]
        self.assertEqual(passages[0]["url"], "https://alaarchapark.com/visit")
        self.assertIn("QR", passages[0]["excerpt"])

    @patch("dialogue.classify", return_value={"topic": None, "confidence": 0.3})
    def test_curated_miss_falls_back_to_full_search(self, classify, _):
        backend = Mock(side_effect=[{"status": "no_answer", "answer": "", "sources": []},
                                    {"status": "ok", "answer": "Из корпуса.", "sources": []}])
        state = respond("Хочу в Ала-Арчу")["state"]
        reply = respond("Какие правила для маршрутов с собакой?", state, ask_docs=backend)
        self.assertEqual(reply["status"], "ok")
        self.assertEqual(backend.call_count, 2)
        self.assertNotIn("passages", backend.call_args.kwargs)

    def test_live_access_is_uncertain_and_keeps_plan(self, _):
        backend = Mock()
        reply = respond("Тропа открыта сегодня?", ask_docs=backend)
        self.assertEqual(reply["status"], "no_answer")
        self.assertIn("883 204", reply["answer"])
        planned = respond("Хочу в Ала-Арчу на три часа в субботу", ask_docs=backend)
        live = respond("Какая погода сегодня?", planned["state"], ask_docs=backend)
        self.assertEqual(live["status"], "no_answer")
        self.assertEqual(live["state"]["slots"]["when"], "saturday")
        backend.assert_not_called()

    def test_english_card(self, _):
        reply = respond("First hike in Ala-Archa, about 3 hours on Saturday")
        self.assertEqual(reply["status"], "plan")
        self.assertIn("Broken Heart", reply["plan"])
        self.assertIn("Saturday, December 5", reply["card"]["date"])


if __name__ == "__main__":
    unittest.main()
