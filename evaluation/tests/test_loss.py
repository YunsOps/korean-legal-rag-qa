"""작은 무작위 GPT-2로 답변 토큰 전용 Loss 계산 시험 (모델 다운로드 없음)"""

import unittest

import torch
import torch.nn.functional as F
from transformers import GPT2Config, GPT2LMHeadModel

from evaluation.loss import answer_only_loss


class CharTokenizer:
    """글자 하나를 토큰 하나로 바꾸는 시험용 토크나이저"""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) % 100 for c in text]}


class AnswerOnlyLossTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = GPT2LMHeadModel(GPT2Config(vocab_size=100, n_layer=1, n_embd=16, n_head=2))
        self.tok = CharTokenizer()

    def manual(self, prompt, answer):
        """Hugging Face labels(-100 마스킹) 방식으로 계산한 기준값"""
        p, a = self.tok(prompt)["input_ids"], self.tok(answer)["input_ids"]
        ids = torch.tensor([p + a])
        labels = torch.tensor([[-100] * len(p) + a])
        with torch.no_grad():
            logits = self.model(input_ids=ids).logits
        return F.cross_entropy(
            logits[0, :-1], labels[0, 1:], ignore_index=-100, reduction="sum"
        ).item(), len(a)

    def test_matches_label_masking(self):
        pairs = [("질문: 기한은?", "30일"), ("근거 지문과 질문", "신고해야 합니다")]
        result = answer_only_loss(self.model, self.tok, pairs)
        sums = [self.manual(*pair) for pair in pairs]
        expected = sum(s for s, _ in sums) / sum(n for _, n in sums)
        self.assertAlmostEqual(result["loss"], expected, places=5)
        self.assertEqual(result["answer_tokens"], 3 + 8)
        self.assertEqual(result["examples"], 2)

    def test_prompt_tokens_do_not_change_count(self):
        result = answer_only_loss(self.model, self.tok, [("아주 긴 프롬프트" * 5, "답")])
        self.assertEqual(result["answer_tokens"], 1)

    def test_empty_answers_raise(self):
        with self.assertRaises(ValueError):
            answer_only_loss(self.model, self.tok, [("질문", "")])


if __name__ == "__main__":
    unittest.main()
