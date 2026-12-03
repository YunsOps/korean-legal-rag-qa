"""robustness(강건성)용 패러프레이즈 질문: Langfuse Dataset 문항의 noised_questions 읽기와 실행 전 점검"""

import unittest
from types import SimpleNamespace

from evaluation.data import check_noised_questions, noised_questions

NOISED = ["기한이 언제까지인가요?", "며칠 안에 신고하나요?", "신고 기간은?"]


def item(input_extra=None, metadata_extra=None, korag_id="000492"):
    return SimpleNamespace(
        id="item-1",
        input={"question": "신고 기한은?", **(input_extra or {})},
        metadata={"korag_id": korag_id, **(metadata_extra or {})},
    )


class NoisedQuestionsTest(unittest.TestCase):
    def test_reads_from_input(self):
        self.assertEqual(noised_questions(item({"noised_questions": NOISED})), NOISED)

    def test_reads_from_metadata(self):
        self.assertEqual(noised_questions(item(metadata_extra={"noised_questions": NOISED})), NOISED)

    def test_same_value_in_both_places_is_fine(self):
        both = item({"noised_questions": NOISED}, {"noised_questions": list(NOISED)})
        self.assertEqual(noised_questions(both), NOISED)

    def test_strips_surrounding_spaces(self):
        self.assertEqual(noised_questions(item({"noised_questions": [f" {q}\n" for q in NOISED]})), NOISED)

    def test_missing_key_names_the_item(self):
        with self.assertRaisesRegex(RuntimeError, "000492.*noised_questions가 없습니다"):
            noised_questions(item())

    def test_different_values_in_input_and_metadata(self):
        with self.assertRaisesRegex(RuntimeError, "서로 다릅니다"):
            noised_questions(item({"noised_questions": NOISED}, {"noised_questions": NOISED[:2] + ["다른 질문"]}))

    def test_rejects_wrong_count_or_non_list(self):
        for bad, shape in ((NOISED[:2], "2개 목록"), ([*NOISED, "넷째"], "4개 목록"),
                           ("질문 하나", "str"), (None, "NoneType")):
            with self.subTest(bad=bad), self.assertRaisesRegex(RuntimeError, f"질문 3개 목록이어야 합니다 \\(지금: {shape}\\)"):
                noised_questions(item({"noised_questions": bad}))

    def test_names_blank_or_non_string_questions(self):
        with self.assertRaisesRegex(RuntimeError, "1, 3번째 질문이 비었거나 문자열이 아닙니다"):
            noised_questions(item({"noised_questions": ["  ", NOISED[1], None]}))


class CheckNoisedQuestionsTest(unittest.TestCase):
    def test_passes_when_every_item_has_three(self):
        check_noised_questions([item({"noised_questions": NOISED}, korag_id=k) for k in ("000492", "000605")])

    def test_stops_at_first_bad_item(self):
        items = [item({"noised_questions": NOISED}, korag_id="000492"), item(korag_id="000605"), item(korag_id="000037")]
        with self.assertRaisesRegex(RuntimeError, "^문항 000605:"):
            check_noised_questions(items)


if __name__ == "__main__":
    unittest.main()
