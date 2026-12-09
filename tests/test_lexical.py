"""한국어 BM25 전처리의 조문 식별·부정 표현·단어 빈도 보존 검사."""

import unittest

from app.lexical import bm25_text


class LexicalTest(unittest.TestCase):
    def test_particle_variants_share_terms(self):
        """조사가 다른 동일 검색 대상의 검색어 일치 확인."""
        self.assertEqual(bm25_text("허가신청을"), bm25_text("허가신청은"))
        self.assertEqual(bm25_text("허가신청을"), bm25_text("허가신청"))

    def test_law_name_survives_particles(self):
        """법령명에 붙은 조사의 제거 확인."""
        self.assertEqual(bm25_text("해운법 시행령에"), bm25_text("해운법 시행령"))

    def test_article_identifiers_preserve_numbers(self):
        """공백 표기 통일 및 조·항·호 식별자 구분 확인."""
        terms = bm25_text("제 29 조 의 2 제29조 제18조 제81조 제1항 제2호").split()
        self.assertEqual(terms, ["제29조의2", "제29조", "제18조", "제81조", "제1항", "제2호"])

    def test_negation_is_not_removed(self):
        """긍정·부정 문장의 구별에 필요한 부정 표현 보존 확인."""
        positive = bm25_text("허가를 받는다.")
        negative = bm25_text("허가를 받지 않는다.")
        self.assertNotEqual(positive, negative)
        self.assertIn("않", negative.split())
        self.assertIn("없", bm25_text("허가를 받을 수 없다.").split())

    def test_numbers_and_term_frequency_are_preserved(self):
        """기간·금액의 숫자 및 BM25 단어 빈도 보존 확인."""
        terms = bm25_text("3년 이내 3000만원 이하 벌금 벌금").split()
        self.assertIn("3", terms)
        self.assertIn("3000", terms)
        self.assertEqual(terms.count("벌금"), 2)

    def test_empty_and_punctuation_only_text(self):
        """검색어가 없는 입력의 빈 문자열 반환 확인."""
        for text in ("", " \n\t", "!?.,"):
            with self.subTest(text=text):
                self.assertEqual(bm25_text(text), "")


if __name__ == "__main__":
    unittest.main()
