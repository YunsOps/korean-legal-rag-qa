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

    def test_model_gets_all_seven_retrieved_chunks_like_service(self):
        """검색된 7개 전체의 모델 전달 및 서비스·평가 지문 일치 확인."""
        model = FakeChat()
        output = experiment.generate("신고 기한은?", build_answer_chain(model), "base")
        self.assertEqual([s["rank"] for s in output["sources"]], [1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(output["sources"][4], {"rank": 5, "source": "법.pdf", "page": 3, "chunk_index": 1})
        self.assertIn("부칙", model.seen[0][0].content)
        self.assertIn("신고서 서식", model.seen[0][0].content)
        self.assertIn("추가 신고 조건", model.seen[0][0].content)
        self.assertIn("신고 예외 사유", model.seen[0][0].content)
        self.assertEqual(output["context"], rag_chain.context_chain.invoke("신고 기한은?")["context"])

    def test_stops_when_search_api_returns_other_than_seven(self):
        """검색 서버가 요청보다 적게 반환할 때 모델 호출 전 중단 확인."""
        for count in (3, 5):
            self.retriever.returned = count
            model = FakeChat()
            with self.subTest(count=count), self.assertRaisesRegex(RuntimeError, rf"{count}개를 돌려줬습니다 \(평가 기준 7개\)"):
                experiment.generate("신고 기한은?", build_answer_chain(model), "base")
            self.assertEqual(model.seen, [])

    def test_missing_usage_is_none(self):
        output = experiment.generate("신고 기한은?", build_answer_chain(FakeChat(usage=None)), "base")
        self.assertEqual(output["tokens"], {"input": None, "output": None})
        self.assertEqual(output["memory"], {"gpu_memory_peak_mib": None, "torch_extra_peak_mib": None})

    def test_vram_from_serving_server_reaches_scores(self):
        """서빙 서버가 마지막 조각에 준 VRAM 지표가 답변 체인을 거쳐 generate 결과와 운영 점수(CSV 열)까지 옴"""
        model = FakeChat(metrics={"gpu_memory_peak_mib": 30512, "torch_extra_peak_mib": 412, "other": 7})
        output = experiment.generate("신고 기한은?", build_answer_chain(model), "base")
        self.assertEqual(output["memory"], {"gpu_memory_peak_mib": 30512.0, "torch_extra_peak_mib": 412.0})
        scores = {e.name: e.value for e in operations.evaluate(output)}
        self.assertEqual((scores["gpu_memory_peak_mib"], scores["torch_extra_peak_mib"]), (30512.0, 412.0))

    def test_paraphrase_answers_keep_vram(self):
        model = FakeChat(metrics={"gpu_memory_peak_mib": 30000, "torch_extra_peak_mib": 300})
        output = experiment.make_task(model, "base", with_paraphrases=True)(item=dataset_item())
        self.assertEqual([p["memory"]["gpu_memory_peak_mib"] for p in output["paraphrases"]], [30000.0] * 3)

    def test_build_model_keeps_endpoint_metrics(self):
        with mock.patch.dict(os.environ, {"HF_TOKEN": "test-token"}):
            model = experiment.build_model("team01-sft", "https://hf.invalid/")
        self.assertIsInstance(model, operations.EndpointChatOpenAI)
        self.assertEqual((model.max_tokens, model.temperature, model.openai_api_base), (1024, 0, "https://hf.invalid/v1"))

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
        self.assertEqual((row["retrieval_method"], row["retrieval_k"], row["chunk_size"]), ("hybrid", "7", "384"))
        self.assertEqual(row["collection"], "korean_legal_chunks_hybrid_384")
        self.assertEqual(row["reranker_model"], "BAAI/bge-reranker-v2-m3")
        self.assertEqual(row["rerank_candidate_limit"], "20")


ENV = {"SERVICE_MODEL": "team01-sft", "HF_ENDPOINT_URL": "https://hf.invalid", "HF_TOKEN": "test-token",
       "LANGFUSE_PUBLIC_KEY": "pk", "LANGFUSE_SECRET_KEY": "sk", "LANGFUSE_BASE_URL": "http://langfuse.invalid",
       "RAG_SEARCH_URL": "http://search.invalid"}


class MainTest(unittest.TestCase):
    def run_main(self, argv, items=None, retriever=None, model=None):
        """main()을 가짜 Langfuse·검색기·모델로 실행: (run_experiment 인자 목록, 요청한 Dataset 이름, 검색기, write_csv mock)"""
        runs, asked = [], []
        self.runs = runs  # main()이 오류로 멈춰도 실험이 시작됐는지 볼 수 있게
        dataset = SimpleNamespace(items=items if items is not None else [dataset_item("000492"), dataset_item("000605")])
        # 실험이 시작될 때까지 모델이 받은 요청 수를 함께 기록 (워밍업이 실험보다 먼저인지 확인용)
        self.model = model if model is not None else FakeChat()
        dataset.run_experiment = lambda **kwargs: runs.append({**kwargs, "calls_before": len(self.model.seen)}) or SimpleNamespace(
            item_results=[], format=str)
        retriever = retriever or FakeRetriever()
        self.retriever = retriever
        with (
            mock.patch.dict(os.environ, ENV),
            mock.patch("sys.argv", ["experiment", *argv]),
            mock.patch.object(experiment, "load_env"),
            mock.patch.object(experiment, "get_client",
                              return_value=SimpleNamespace(get_dataset=lambda name: asked.append(name) or dataset)),
            mock.patch.object(rag_chain, "_retriever", retriever),
            mock.patch.object(experiment, "build_model", return_value=self.model),
            mock.patch.object(experiment, "write_csv") as write_csv,
            mock.patch.object(experiment, "flush_traces"),
            mock.patch.object(judge, "model_name", return_value="judge-model"),
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            self.printed = out  # 오류로 멈춰도 출력을 볼 수 있게
            experiment.main()
        return runs, asked, dataset, write_csv

    def test_runs_service_model_from_env_without_model_argument(self):
        """--model 없이 .env의 SERVICE_MODEL·HF_ENDPOINT_URL로 Experiment 하나를 돌리고, 이름·CSV도 모델·Dataset 이름으로"""
        runs, _, dataset, write_csv = self.run_main(["--dataset", "final-noised", "--limit", "1"])
        (run,) = runs
        self.assertEqual(run["name"], "team01-sft")
        self.assertTrue(run["run_name"].startswith("team01-sft-final-noised-hybrid-rerank-c384-k7-"))
        self.assertEqual((run["metadata"]["model"], run["metadata"]["endpoint"]), ("team01-sft", "hf.invalid"))
        expected_rag = {
            "retrieval_method": "hybrid", "fusion": "rrf",
            "collection": "korean_legal_chunks_hybrid_384", "chunk_size": "384",
            "chunk_overlap": "40", "candidate_limit_per_method": "20", "retrieval_k": "7",
            "reranker_model": "BAAI/bge-reranker-v2-m3", "rerank_candidate_limit": "20",
        }
        self.assertEqual({key: run["metadata"][key] for key in expected_rag}, expected_rag)
        self.assertEqual(len(dataset.items), 1)  # --limit 1
        self.assertEqual(write_csv.call_args.args[1].name, f"{run['run_name']}.csv")

    def test_dataset_fixes_robustness(self):
        """final-eval은 강건성 채점 안 함, final-noised·dev-noised는 채점 (Dataset마다 고정)"""
        expected = {"final-eval": ("korag-law-final-eval", "false"),
                    "final-noised": ("korag-law-final-eval-noised", "true"),
                    "dev-noised": ("korag-law-dev-noised", "true")}
        for choice, (name, robust) in expected.items():
            with self.subTest(choice=choice):
                runs, asked, _, _ = self.run_main(["--dataset", choice])
                self.assertEqual(asked, [name])
                self.assertEqual((runs[0]["metadata"]["dataset"], runs[0]["metadata"]["robustness"]), (name, robust))

    def test_final_eval_does_not_need_noised_questions(self):
        runs, _, _, _ = self.run_main(["--dataset", "final-eval"], items=[dataset_item(noised=None)])
        self.assertEqual(len(runs), 1)

    def test_dataset_is_required_and_robustness_flag_is_gone(self):
        for argv in ([], ["--dataset", "korag-law-final-eval"], ["--dataset", "final-eval", "--no-robustness"]):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.run_main(argv)

    def test_stops_before_generation_when_an_item_lacks_noised_questions(self):
        """강건성 Dataset 실행 전 점검: noised_questions가 없는 문항이 있으면 Experiment를 시작하지 않고 그 문항을 알림"""
        with self.assertRaisesRegex(RuntimeError, "000605.*noised_questions"):
            self.run_main(["--dataset", "dev-noised"],
                          items=[dataset_item("000492"), dataset_item("000605", noised=None)])

    def test_stops_before_generation_when_search_api_returns_three(self):
        """검색 서버가 재배포 전이라 3개만 주면 Experiment를 시작하지 않고 멈춤"""
        retriever = FakeRetriever(returned=3)
        with self.assertRaisesRegex(RuntimeError, "app/search_api.py"):
            self.run_main(["--dataset", "final-eval"], retriever=retriever)
        self.assertEqual(len(retriever.queries), 1)  # 점검용 검색 1회뿐
        self.assertEqual(self.model.seen, [])  # 워밍업 생성도 하지 않음

    def test_warms_up_with_test_question_before_experiment(self):
        """실험 전에 Dataset에 없는 시험 질문을 검색·생성해 GPU를 데우고, 걸린 시간을 메타데이터에 남김"""
        (run,), _, dataset, _ = self.run_main(["--dataset", "final-eval"])
        self.assertEqual(self.retriever.queries, [dataset.items[0].input["question"], experiment.WARMUP_QUESTION])
        self.assertEqual(run["calls_before"], 1)  # 실험 시작 전 모델 요청은 워밍업 1회
        self.assertIn(experiment.WARMUP_QUESTION, self.model.seen[0][0].content)
        self.assertNotIn(experiment.WARMUP_QUESTION, [item.input["question"] for item in dataset.items])
        self.assertGreaterEqual(float(run["metadata"]["warmup_s"]), 0)

    def test_warmup_limits_output_tokens(self):
        """워밍업은 짧은 답이면 충분해 max_tokens를 WARMUP_MAX_TOKENS로 줄여 보냄 (평가 생성은 그대로)"""
        sent = []
        original = FakeChat._stream

        def record(model, messages, stop=None, run_manager=None, **kwargs):
            sent.append(kwargs.get("max_tokens"))
            return original(model, messages, stop=stop, run_manager=run_manager, **kwargs)

        with mock.patch.object(FakeChat, "_stream", record):
            self.run_main(["--dataset", "final-eval"])
        self.assertEqual(sent, [experiment.WARMUP_MAX_TOKENS])

    def test_warmup_records_vram_baseline(self):
        """워밍업 응답의 VRAM 지표를 실행 메타데이터에 남기고, 지표가 있으면 경고하지 않음"""
        model = FakeChat(metrics={"gpu_memory_peak_mib": 30512.4, "torch_extra_peak_mib": 96})
        (run,), _, _, _ = self.run_main(["--dataset", "final-eval"], model=model)
        self.assertEqual((run["metadata"]["warmup_gpu_memory_peak_mib"], run["metadata"]["warmup_torch_extra_peak_mib"]),
                         ("30512", "96"))
        self.assertNotIn("VRAM 지표", self.printed.getvalue())

    def test_warns_but_runs_when_endpoint_sends_no_vram(self):
        """엔드포인트가 metrics를 주지 않으면 실험은 하되, 시작할 때 VRAM을 기록하지 못한다고 알림"""
        (run,), _, _, _ = self.run_main(["--dataset", "final-eval"])
        self.assertIn("VRAM 지표(metrics)가 없어", self.printed.getvalue())
        self.assertEqual(run["metadata"]["warmup_gpu_memory_peak_mib"], "")

    def test_stops_before_experiment_when_warmup_fails(self):
        """워밍업 생성이 실패하거나 빈 답이면 Experiment를 시작하지 않고 오류 하나로 멈춤"""

        class BrokenChat(FakeChat):
            def _stream(self, messages, stop=None, run_manager=None, **kwargs):
                raise ConnectionError("503")

        for model, message in ((BrokenChat(), "워밍업 질문 생성에 실패.*ConnectionError"), (FakeChat(reply=""), "빈 답변")):
            with self.subTest(message=message):
                with self.assertRaisesRegex(RuntimeError, message):
                    self.run_main(["--dataset", "final-eval"], model=model)
                self.assertEqual(self.runs, [])  # Experiment를 시작하지 않음


if __name__ == "__main__":
    unittest.main()
