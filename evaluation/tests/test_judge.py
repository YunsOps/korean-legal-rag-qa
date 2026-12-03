"""LLM 판정: 지표별로 필요한 자료만 넣는지, 응답을 점수·채점 이유로 바꾸는지, 실패한 판정만 빠지는지"""

import contextlib
import io
import os
import unittest
from unittest import mock

from evaluation import judge
from evaluation.tests.fakes import FakeChat, no_tracing

CASE = {
    "question": "Q-질문",
    "answer": "A-답변",
    "context": "C-지문",
    "expected_answer": "E-정답",
    "reference_context": "R-원문",
}


def judged(reply: str):
    model = FakeChat(reply=reply)
    with (
        mock.patch.object(judge, "judge_model", lambda: model),
        mock.patch.object(judge, "trace_config", no_tracing),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        return judge.evaluate(CASE), model


class JudgeTest(unittest.TestCase):
    def test_score_and_reason_per_criterion(self):
        evaluations, model = judged('채점 결과 {"reason": "[일치] 30일", "score": 0.75}')
        self.assertEqual([e.name for e in evaluations], list(judge.CRITERIA))
        self.assertTrue(all((e.value, e.comment) == (0.75, "[일치] 30일") for e in evaluations))
        self.assertEqual(len(model.seen), len(judge.CRITERIA))  # 지표마다 한 번씩

    def test_each_criterion_gets_only_its_material(self):
        def text(name):
            fields, rubric = judge.CRITERIA[name]
            return judge.messages(CASE, fields, rubric)[1][1]

        self.assertTrue(all(v in text("answer_correctness") for v in ("Q-질문", "E-정답", "R-원문", "A-답변")))
        self.assertNotIn("C-지문", text("answer_correctness"))
        self.assertIn("C-지문", text("faithfulness"))
        self.assertNotIn("E-정답", text("faithfulness"))
        self.assertNotIn("A-답변", text("context_recall"))
        relevance = text("answer_relevance")
        self.assertTrue("Q-질문" in relevance and "A-답변" in relevance)
        self.assertFalse(any(v in relevance for v in ("C-지문", "E-정답", "R-원문")))

    def test_unreadable_reply_is_skipped(self):
        evaluations, _ = judged("JSON이 아닌 응답")
        self.assertEqual(evaluations, [])

    def test_judge_model_settings(self):
        """JUDGE_MODEL: 기본은 추론을 끄고(none) temperature 0, 추론을 켜면 temperature를 보내지 않음(빈 주소는 OpenAI API).
        서비스 엔드포인트 판정은 0"""
        env = {"JUDGE_MODEL": "gpt-6-luna", "JUDGE_BASE_URL": "", "JUDGE_API_KEY": "test-key", "JUDGE_REASONING_EFFORT": "",
               "SERVICE_MODEL": "qwen3-14b-base", "HF_ENDPOINT_URL": "https://hf.invalid", "HF_TOKEN": "test-token"}
        self.addCleanup(judge.judge_model.cache_clear)

        def built(**overrides):
            judge.judge_model.cache_clear()
            with mock.patch.dict(os.environ, {**env, **overrides}):
                for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE"):
                    os.environ.pop(name, None)
                model = judge.judge_model()
            return model, model._get_request_payload([("human", "q")])

        model, sent = built()  # 기본: 추론 끔
        self.assertEqual((sent["model"], str(model.root_client.base_url)), ("gpt-6-luna", "https://api.openai.com/v1/"))
        self.assertEqual((sent["reasoning_effort"], sent["temperature"]), ("none", 0))
        self.assertEqual(judge.model_name(), "gpt-6-luna (reasoning none)")  # 실험 metadata에 추론 설정이 남음
        model, sent = built(JUDGE_REASONING_EFFORT="medium")  # 추론을 켜면 temperature는 보내지 않음
        self.assertEqual(sent["reasoning_effort"], "medium")
        self.assertNotIn("temperature", sent)
        model, sent = built(JUDGE_MODEL="")
        self.assertEqual((sent["model"], sent["temperature"]), ("qwen3-14b-base", 0))

    def test_score_is_clipped_to_range(self):
        self.assertEqual(judge.parse('{"reason": "x", "score": 4}'), (1.0, "x"))
        self.assertEqual(judge.parse('```json\n{"score": -1, "reason": "y"}\n```'), (0.0, "y"))


if __name__ == "__main__":
    unittest.main()
