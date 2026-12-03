"""⑦ robustness(강건성): 패러프레이즈가 있을 때만 결론 일치를 판정, 실험 전체 일치율과 출시 기준"""

import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest import mock

from langfuse import Evaluation

from evaluation import judge, robustness
from evaluation.tests.fakes import FakeChat, no_tracing

CASE = {
    "question": "신고 기한은?",
    "answer": "30일 이내입니다.",
    "paraphrases": [{"question": f"패러프레이즈{i}", "answer": "30일 안에 하면 됩니다."} for i in (1, 2, 3)],
}


def judged(reply: str):
    model = FakeChat(reply=reply)
    with (
        mock.patch.object(judge, "judge_model", lambda: model),
        mock.patch.object(judge, "trace_config", no_tracing),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        return robustness.evaluate(CASE), model


class RobustnessTest(unittest.TestCase):
    def test_skipped_without_paraphrases(self):
        self.assertEqual(robustness.evaluate({"question": "q", "answer": "a"}), [])

    def test_one_judgement_with_all_paraphrases(self):
        evaluations, model = judged('{"reason": "[같음] 1~3", "score": 1}')
        self.assertEqual([(e.name, e.value) for e in evaluations], [("robustness", 1.0)])
        self.assertEqual(len(model.seen), 1)
        request = model.seen[0][-1].content
        self.assertTrue(all(f"패러프레이즈{i}" in request for i in (1, 2, 3)))

    def test_partial_agreement_counts_as_different(self):
        evaluations, _ = judged('{"reason": "[다름] 2", "score": 0.67}')
        self.assertEqual(evaluations[0].value, 0.0)

    def test_run_rate_against_release_threshold(self):
        results = [SimpleNamespace(evaluations=[Evaluation(name="robustness", value=v)]) for v in (1.0, 1.0, 1.0, 0.0)]
        (rate,) = robustness.summarize_run(item_results=results)
        self.assertEqual((rate.name, rate.value), ("robustness_rate", 0.75))
        self.assertIn("미달", rate.comment)
        self.assertEqual(robustness.summarize_run(item_results=[SimpleNamespace(evaluations=[])]), [])


if __name__ == "__main__":
    unittest.main()
