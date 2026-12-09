"""검색 평가의 기존 @3·@5 보존 및 신규 @7 지표 확인."""

import inspect
import unittest

from evaluation import retrieval

# 2위만 정답 쪽, 3위는 다른 PDF의 같은 쪽 번호, 5위가 두 번째 정답 쪽 청크
SOURCES = [
    {"rank": 1, "source": "법.pdf", "page": 1, "chunk_index": 0},
    {"rank": 2, "source": "법.pdf", "page": 3, "chunk_index": 0},
    {"rank": 3, "source": "다른.pdf", "page": 3, "chunk_index": 1},
    {"rank": 4, "source": "법.pdf", "page": 9, "chunk_index": 0},
    {"rank": 5, "source": "법.pdf", "page": 3, "chunk_index": 1},
]


def evaluate(sources):
    return retrieval.evaluate({"sources": sources, "source": "법.pdf", "pages": [3]})


class RetrievalTest(unittest.TestCase):
    def test_existing_scores_and_precision_at_7(self):
        scores = {e.name: e.value for e in evaluate(SOURCES)}
        self.assertEqual(
            scores,
            {
                "page_hit@1": 0.0,
                "page_hit@2": 1.0,
                "page_hit@3": 1.0,
                "page_hit@4": 1.0,
                "page_hit@5": 1.0,
                "page_hit@6": 1.0,
                "page_hit@7": 1.0,
                "context_precision@3": 1 / 3,
                "context_precision_ranked@3": 0.5,
                "context_precision@5": 2 / 5,
                "context_precision_ranked@5": (1 / 2 + 2 / 5) / 2,
                "context_precision@7": 2 / 7,
                "context_precision_ranked@7": (1 / 2 + 2 / 5) / 2,
            },
        )

    def test_hit_only_in_ranks_4_5_counts_for_hit5_not_hit3(self):
        late = [dict(s, page=1) for s in SOURCES[:3]] + SOURCES[3:]
        scores = {e.name: e.value for e in evaluate(late)}
        self.assertEqual((scores["page_hit@3"], scores["page_hit@4"], scores["page_hit@5"]), (0.0, 0.0, 1.0))
        self.assertEqual(scores["context_precision@3"], 0.0)

    def test_relevant_evidence_only_at_rank_6_or_7(self):
        """추가 전달 구간에서 처음 발견된 근거의 Hit·Precision 반영 확인."""
        for rank in (6, 7):
            sources = [{"rank": i, "source": "법.pdf", "page": 3 if i == rank else 1} for i in range(1, 8)]
            scores = {e.name: e.value for e in evaluate(sources)}
            with self.subTest(rank=rank):
                self.assertEqual(scores["page_hit@5"], 0.0)
                self.assertEqual(scores["page_hit@6"], float(rank == 6))
                self.assertEqual(scores["page_hit@7"], 1.0)
                self.assertEqual(scores["context_precision@7"], 1 / 7)
                self.assertEqual(scores["context_precision_ranked@7"], 1 / rank)

    def test_other_pdf_same_page_is_not_hit(self):
        self.assertEqual({e.name: e.value for e in evaluate(SOURCES[2:])}["page_hit@1"], 0.0)

    def test_empty_result_scores_zero(self):
        self.assertTrue(all(e.value == 0.0 for e in evaluate([])))

    def test_reason_marks_each_rank_once(self):
        evaluations = evaluate(SOURCES)
        comments = [e.comment for e in evaluations if e.comment]
        self.assertEqual(len(comments), 1)
        self.assertEqual(
            comments[0],
            "정답: 법.pdf · 3쪽\n1. △ 법.pdf · 1쪽\n2. ✓ 법.pdf · 3쪽\n3. ✗ 다른.pdf · 3쪽\n4. △ 법.pdf · 9쪽\n5. ✓ 법.pdf · 3쪽",
        )

    def test_module_does_not_query_qdrant_directly(self):
        source = inspect.getsource(retrieval)
        self.assertNotIn("qdrant_client", source)
        self.assertNotIn("SentenceTransformer", source)


if __name__ == "__main__":
    unittest.main()
