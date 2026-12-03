"""대표 실행 파일: 답변 생성 결과, 평가 함수 연결 순서, CSV, .env의 모델로 실행"""

import contextlib
import csv
import io
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from langfuse import Evaluation

import app.rag_chain as rag_chain
from app.rag_chain import build_answer_chain
from evaluation import experiment, judge, operations, retrieval, robustness
from evaluation.tests.fakes import FakeChat, FakeRetriever, no_tracing


NOISED = ["기한이 언제까지인가요?", "며칠 안에 신고하나요?", "신고 기간은?"]


def dataset_item(korag_id="000492", noised=NOISED):
    """Langfuse Dataset 문항 모양: 패러프레이즈 질문은 input의 noised_questions (noised=None이면 키 없음)"""
    question = {"question": "신고 기한은?"}
    if noised is not None:
        question["noised_questions"] = noised
    return SimpleNamespace(
        input=question,
        expected_output="신고 기한은 30일입니다.",
        metadata={"source": "법.pdf", "pages": [3], "korag_id": korag_id, "reference_context": "신고는 30일 이내에 하여야 한다."},
    )


class GenerateTest(unittest.TestCase):
    def setUp(self):
        self.retriever, self.trace_names = FakeRetriever(), []

        def recording_trace_config(name):
            self.trace_names.append(name)
            return no_tracing(name)

        for patch in (
            mock.patch.object(rag_chain, "_retriever", self.retriever),
            mock.patch.object(experiment, "trace_config", recording_trace_config),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def test_answer_evidence_timing_tokens(self):
        output = experiment.generate("신고 기한은?", build_answer_chain(FakeChat()), "base")
        self.assertEqual(output["answer"], "30일 이내에 신고해야 합니다.")
        # 모델에 준 근거 원문과 순위·출처
        self.assertIn("[법.pdf · 3쪽]\n신고는 30일 이내에 하여야 한다.", output["context"])
        self.assertEqual(output["sources"][1], {"rank": 2, "source": "법.pdf", "page": 3, "chunk_index": 0})
        timing = output["timing"]
        self.assertLessEqual(timing["retrieval_s"], timing["ttft_s"])
        self.assertLessEqual(timing["ttft_s"], timing["latency_s"])
        self.assertEqual(output["tokens"], {"input": 120, "output": 9})
        # 검색 API 1회, 검색·생성 호출이 각각 추적됨
        self.assertEqual(self.retriever.queries, ["신고 기한은?"])
        self.assertEqual(self.trace_names, ["base:context_chain", "base:answer_chain"])

    def test_missing_usage_is_none(self):
        output = experiment.generate("신고 기한은?", build_answer_chain(FakeChat(usage=None)), "base")
        self.assertEqual(output["tokens"], {"input": None, "output": None})

    def test_task_answers_each_dataset_paraphrase_once(self):
        """패러프레이즈 질문은 Langfuse Dataset 문항의 noised_questions에서 읽어 한 번씩 답함"""
        output = experiment.make_task(FakeChat(), "base", with_paraphrases=True)(item=dataset_item())
        self.assertEqual([p["question"] for p in output["paraphrases"]], NOISED)
        self.assertEqual(self.retriever.queries, ["신고 기한은?", *NOISED])  # 원 질문 1 + 패러프레이즈 3

    def test_task_without_robustness_ignores_paraphrases(self):
        output = experiment.make_task(FakeChat(), "base")(item=dataset_item(noised=None))
        self.assertNotIn("paraphrases", output)
        self.assertEqual(len(self.retriever.queries), 1)


class GradeAnswerTest(unittest.TestCase):
    def test_four_evaluation_modules_in_order(self):
        self.assertEqual(
            experiment.EVALUATORS,
            (retrieval.evaluate, judge.evaluate, robustness.evaluate, operations.evaluate),
        )

    def test_passes_same_case_to_each_function(self):
        calls = []

        def fake(name):
            def evaluate(case):
                calls.append(case)
                return [Evaluation(name=name, value=1.0)]
            return evaluate

        item = dataset_item()
        output = {"answer": "30일", "context": "지문", "sources": [], "timing": {}, "tokens": {}}
        with mock.patch.object(experiment, "EVALUATORS", tuple(fake(n) for n in ("a", "b", "c", "d"))):
            evaluations = experiment.grade_answer(
                input=item.input, output=output, expected_output=item.expected_output, metadata=item.metadata
            )
        self.assertEqual([e.name for e in evaluations], ["a", "b", "c", "d"])
        case = calls[0]
        self.assertTrue(all(c is case for c in calls))
        self.assertEqual(
            (case["question"], case["answer"], case["context"], case["expected_answer"], case["source"], case["pages"]),
            ("신고 기한은?", "30일", "지문", "신고 기한은 30일입니다.", "법.pdf", [3]),
        )
        self.assertEqual(case["reference_context"], "신고는 30일 이내에 하여야 한다.")


class CsvTest(unittest.TestCase):
    def test_row_per_item_with_scores_and_reasons(self):
        result = SimpleNamespace(item_results=[SimpleNamespace(
            item=dataset_item(),
            output={"answer": "30일", "sources": [{"rank": 1, "source": "법.pdf", "page": 3, "chunk_index": 0}]},
            evaluations=[
                Evaluation(name="page_hit@1", value=1.0),
                Evaluation(name="faithfulness", value=0.5, comment="[뒷받침] 30일"),
            ],
        )])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "base.csv"
            experiment.write_csv(result, path)
            with path.open(encoding="utf-8-sig") as file:
                row = next(csv.DictReader(file))
        self.assertEqual((row["korag_id"], row["sources"]), ("000492", "1. 법.pdf 3쪽"))
        self.assertEqual((row["page_hit@1"], row["faithfulness"], row["faithfulness_reason"]), ("1.0", "0.5", "[뒷받침] 30일"))


class MainTest(unittest.TestCase):
    def test_runs_service_model_from_env_without_model_argument(self):
        """--model 없이 .env의 SERVICE_MODEL·HF_ENDPOINT_URL로 Experiment 하나를 돌리고, 이름·CSV도 모델 이름으로"""
        runs = []
        dataset = SimpleNamespace(items=[dataset_item("000492"), dataset_item("000605")])
        dataset.run_experiment = lambda **kwargs: runs.append(kwargs) or SimpleNamespace(item_results=[], format=str)
        env = {"SERVICE_MODEL": "team01-sft", "HF_ENDPOINT_URL": "https://hf.invalid", "HF_TOKEN": "test-token",
               "LANGFUSE_PUBLIC_KEY": "pk", "LANGFUSE_SECRET_KEY": "sk", "LANGFUSE_BASE_URL": "http://langfuse.invalid",
               "RAG_SEARCH_URL": "http://search.invalid"}
        with (
            mock.patch.dict(os.environ, env),
            mock.patch("sys.argv", ["experiment", "--limit", "1"]),
            mock.patch.object(experiment, "load_env"),
            mock.patch.object(experiment, "get_client", return_value=SimpleNamespace(get_dataset=lambda name: dataset)),
            mock.patch.object(experiment, "write_csv") as write_csv,
            mock.patch.object(experiment, "flush_traces"),
            mock.patch.object(judge, "model_name", return_value="judge-model"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            experiment.main()

        (run,) = runs
        self.assertEqual(run["name"], "team01-sft")
        self.assertTrue(run["run_name"].startswith("team01-sft-"))
        self.assertEqual((run["metadata"]["model"], run["metadata"]["endpoint"]), ("team01-sft", "hf.invalid"))
        self.assertEqual(len(dataset.items), 1)  # --limit 1
        self.assertEqual(write_csv.call_args.args[1].name, f"{run['run_name']}.csv")
        self.assertEqual(run["metadata"]["robustness"], "true")  # 강건성 기본 켬

    def test_stops_before_generation_when_an_item_lacks_noised_questions(self):
        """robustness 실행 전 점검: noised_questions가 없는 문항이 있으면 Experiment를 시작하지 않고 그 문항을 알림"""
        runs = []
        dataset = SimpleNamespace(items=[dataset_item("000492"), dataset_item("000605", noised=None)])
        dataset.run_experiment = lambda **kwargs: runs.append(kwargs)
        env = {"SERVICE_MODEL": "team01-sft", "HF_ENDPOINT_URL": "https://hf.invalid", "HF_TOKEN": "test-token",
               "LANGFUSE_PUBLIC_KEY": "pk", "LANGFUSE_SECRET_KEY": "sk", "LANGFUSE_BASE_URL": "http://langfuse.invalid",
               "RAG_SEARCH_URL": "http://search.invalid"}
        with (
            mock.patch.dict(os.environ, env),
            mock.patch("sys.argv", ["experiment"]),
            mock.patch.object(experiment, "load_env"),
            mock.patch.object(experiment, "get_client", return_value=SimpleNamespace(get_dataset=lambda name: dataset)),
            self.assertRaisesRegex(RuntimeError, "000605.*noised_questions"),
        ):
            experiment.main()
        self.assertEqual(runs, [])


if __name__ == "__main__":
    unittest.main()
