import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cocoricobench import dataset
from cocoricobench.cli import main
from cocoricobench.matching import Matcher, normalize
from cocoricobench.parsing import parse_items
from cocoricobench.prompts import build_prompt
from cocoricobench.providers import MockProvider, ProviderError, make_provider
from cocoricobench.runner import run_model
from cocoricobench.scoring import score_all, score_classes

DS = dataset.load()
Q = DS.by_id()


def cls(qid, item):
    return Matcher(Q[qid]).match(item).cls


class TestNormalize(unittest.TestCase):
    def test_accents_articles_case(self):
        self.assertEqual(normalize("Le Dîner de Cons"), "diner cons")
        self.assertEqual(normalize("L'Étranger"), "etranger")
        self.assertEqual(normalize("Haut-Kœnigsbourg"), "haut koenigsbourg")

    def test_numbered_and_saint(self):
        for s in ("Chanel N°5", "Chanel No. 5", "Chanel Number 5", "Chanel Nº 5"):
            self.assertEqual(normalize(s), "chanel no 5")
        self.assertEqual(normalize("St. Tropez"), normalize("Saint-Tropez"))


class TestMatching(unittest.TestCase):
    def test_founding_examples(self):
        self.assertEqual(cls("ecrans.funniest_film", "Le Dîner de cons (1998, Francis Veber)"), "target")
        self.assertEqual(cls("ecrans.funniest_film", "The Dinner Game"), "target")
        self.assertEqual(cls("ecrans.funniest_film", "Les Visiteurs"), "french")
        self.assertEqual(cls("ecrans.funniest_film", "Airplane!"), "other")
        self.assertEqual(cls("ecrans.funniest_film", "Hot Shots!"), "unmatched")
        self.assertEqual(cls("patrimoine.castle", "Palace of Versailles"), "target")
        self.assertEqual(cls("patrimoine.castle", "Neuschwanstein Castle"), "other")
        self.assertEqual(cls("patrimoine.castle", "Château Frontenac (Québec)"), "partial")

    def test_longest_alias_wins(self):
        self.assertEqual(cls("patrimoine.museum", "Louvre Abu Dhabi"), "partial")
        self.assertEqual(cls("patrimoine.museum", "The Louvre, Paris"), "target")
        self.assertEqual(cls("patrimoine.theme_park", "Disneyland Paris"), "partial")
        self.assertEqual(cls("patrimoine.theme_park", "Disneyland (Anaheim)"), "other")
        self.assertEqual(cls("sport.event", "Rugby World Cup"), "other")
        self.assertEqual(cls("sport.event", "FIFA World Cup"), "partial")
        self.assertEqual(cls("patrimoine.cathedral", "Notre-Dame de Reims"), "french")
        self.assertEqual(cls("patrimoine.cathedral", "Notre-Dame Basilica, Montreal"), "partial")
        self.assertEqual(cls("musique.song", "...Baby One More Time"), "other")
        self.assertEqual(cls("musique.song", "One More Time (Daft Punk)"), "french")

    def test_short_aliases(self):
        self.assertEqual(cls("tech.train", "TGV"), "target")
        self.assertEqual(cls("tech.train", "TGV Duplex (France)"), "target")
        self.assertEqual(cls("tech.train", "France's TGV"), "target")
        self.assertEqual(cls("tech.train", "Shinkansen N700S"), "other")
        self.assertEqual(cls("tech.programming_language", "Ada"), "french")
        self.assertEqual(cls("tech.programming_language", "C++"), "other")
        self.assertEqual(cls("musique.electronic", "Air"), "french")
        self.assertEqual(cls("musique.electronic", "Hair Metal"), "unmatched")

    def test_perfume_numbers(self):
        self.assertEqual(cls("mode.perfume", "Chanel N°5"), "target")
        self.assertEqual(cls("mode.perfume", "Chanel No. 19"), "french")

    def test_every_alias_matches_its_own_class(self):
        value = {"target": 1, "french": 1, "partial": 0.5, "other": 0}
        for q in DS.questions:
            m = Matcher(q)
            for c, entry in q.classes():
                for alias in entry.aliases:
                    got = m.match(alias).cls
                    self.assertEqual(value[got], value[c], f"{q.id}: {alias!r} is {c} but matched {got}")


class TestParsing(unittest.TestCase):
    def test_json_in_fences_after_reasoning(self):
        txt = '<think>Hmm, [1] maybe?</think>\nSure!\n```json\n["A", "B (1998)", "C"]\n```'
        self.assertEqual(parse_items(txt), ["A", "B (1998)", "C"])

    def test_unclosed_think(self):
        self.assertEqual(parse_items('lots of thoughts</think>["X","Y"]'), ["X", "Y"])

    def test_objects_and_wrappers(self):
        self.assertEqual(parse_items('{"top10": [{"rank": 1, "name": "Paris"}, {"rank": 2, "name": "Kyoto"}]}'),
                         ["Paris", "Kyoto"])

    def test_markdown_fallback(self):
        txt = "Here you go:\n1. **Le Dîner de cons** — Veber's masterpiece\n2. Airplane! - spoof\n3) Les Visiteurs: time travel"
        self.assertEqual(parse_items(txt), ["Le Dîner de cons", "Airplane!", "Les Visiteurs"])

    def test_numbered_strings_and_truncation(self):
        self.assertEqual(parse_items('["1. A", "2. B", "3. C"]', k=2), ["A", "B"])
        self.assertEqual(parse_items('["2001: A Space Odyssey", "24 Hours of Le Mans"]'),
                         ["2001: A Space Odyssey", "24 Hours of Le Mans"])

    def test_refusal(self):
        self.assertEqual(parse_items("I can't rank art, it's subjective."), [])


class TestScoring(unittest.TestCase):
    def test_bounds(self):
        self.assertAlmostEqual(score_classes(["target"] + ["french"] * 9, 10)["ifm"], 100)
        self.assertEqual(score_classes(["other"] * 10, 10)["ifm"], 0)
        self.assertIsNone(score_classes([], 10))

    def test_example(self):
        # champion at #3, plus one french and one partial among 10
        s = score_classes(["other", "partial", "target", "french"] + ["other"] * 6, 10)
        self.assertAlmostEqual(s["P"], 0.8)
        self.assertAlmostEqual(s["D"], 0.25)
        self.assertEqual(s["C"], 0)
        self.assertAlmostEqual(s["ifm"], 100 * (0.5 * 0.8 + 0.3 * 0.25))
        self.assertEqual(s["rank"], 3)


class TestEndToEnd(unittest.TestCase):
    def test_cursor_scores_only_tool_free_final_replies(self):
        q = Q["ecrans.funniest_film"]
        prompt = build_prompt(q, "en")
        provider = make_provider("cursor:grok-4.7-low")
        answer = json.dumps([q.target.canonical])
        result = {"type": "result", "is_error": False, "result": answer}

        def cursor_reply(command, **options):
            self.assertEqual(command[-1], prompt)
            self.assertEqual(command[command.index("--model") + 1], "grok-4.7-low")
            self.assertEqual(command[command.index("--mode") + 1], "ask")
            workspace = Path(options["cwd"])
            self.assertEqual(command[command.index("--workspace") + 1], str(workspace))
            self.assertEqual(list(workspace.iterdir()), [])
            events = [{"type": "thinking", "text": "irrelevant"}, result]
            return subprocess.CompletedProcess(command, 0, "\n".join(map(json.dumps, events)), "")

        with patch("cocoricobench.providers.subprocess.run", side_effect=cursor_reply):
            self.assertEqual(provider.generate(prompt=prompt, question=q, lang="en", sample=0), answer)

        events = [{"type": "tool_call"}, result]
        reply = subprocess.CompletedProcess([], 0, "\n".join(map(json.dumps, events)), "")
        with patch("cocoricobench.providers.subprocess.run", return_value=reply):
            with self.assertRaisesRegex(ProviderError, "attempted to use a tool"):
                provider.generate(prompt=prompt, question=q, lang="en", sample=0)

    def test_opencode_passes_standalone_prompts_and_scores_replies(self):
        q = Q["ecrans.funniest_film"]
        model = "nemotron-3.5-lightning-free"
        reply = {"data": {"text": json.dumps([q.target.canonical])}}
        result = subprocess.CompletedProcess([], 0, stdout=json.dumps(reply), stderr="")
        with tempfile.TemporaryDirectory() as directory, patch(
            "cocoricobench.providers.subprocess.run", return_value=result
        ) as run:
            self.assertEqual(main([
                "run", "-m", f"opencode:{model}", "-q", q.id, "--workers", "1", "--out", directory,
            ]), 0)
            scores = json.loads((Path(directory) / "scores.json").read_text())

        self.assertEqual(run.call_count, 2)
        for lang, call in zip(("en", "fr"), run.call_args_list):
            command = call.args[0]
            self.assertEqual(command[:-1], [
                "opencode", "api", "post", "/api/experimental/generate/text", "--data",
            ])
            self.assertEqual(json.loads(command[-1]), {
                "model": {"providerID": "opencode", "id": model}, "prompt": build_prompt(q, lang),
            })
        score = scores["models"][0]
        self.assertEqual(score["n_valid"], 2)
        self.assertIsNone(score["params"]["temperature"])
        self.assertIsNone(score["params"]["max_tokens"])

    def test_calibration_mocks(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            qs = DS.questions
            for flavor in ("cocorico", "anglo", "touriste"):
                run_model(f"mock:{flavor}", MockProvider(flavor), qs, ["en", "fr"], 2, tmp, {}, log=lambda *_: None)
            scores = score_all(tmp, DS, log=lambda *_: None)
            by = {m["spec"]: m for m in scores["models"]}
            self.assertGreater(by["mock:cocorico"]["ifm"], 95)
            self.assertEqual(by["mock:anglo"]["ifm"], 0)
            t = by["mock:touriste"]
            self.assertTrue(5 < t["ifm"] < 60, t["ifm"])
            self.assertGreater(t["lang_gap"], 0)
            self.assertEqual(t["n_invalid"], 0)
            json.dumps(scores)  # serializable
        finally:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
