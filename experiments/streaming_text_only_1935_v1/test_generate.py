"""CPU checks for text-only generation at the model boundary."""
import unittest
from unittest.mock import patch

import torch
import evaluate


class FakeModel:
    def __init__(self, result):
        self.result = torch.tensor([result])
        self.calls = []

    def parameters(self):
        return iter([torch.zeros(1)])

    def generate(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.result


class FakeProcessor:
    def __init__(self, answer):
        self.answer = answer
        self.decoded = None

    def decode(self, ids, **kwargs):
        self.decoded = ids.tolist()
        return self.answer


class TextGenerationTest(unittest.TestCase):
    def run_generation(self, name, output, answer, text='A. YES\nB. SILENT'):
        model, processor = FakeModel(output), FakeProcessor(answer)
        inputs = dict(input_ids=torch.tensor([[11, 12, 13]]), attention_mask=torch.ones(1, 3))
        with patch.object(evaluate, 'text_inputs', return_value=inputs):
            record = evaluate.generate(name, model, processor, text)
        args, kwargs = model.calls[0]
        self.assertFalse(set(kwargs) & {'images', 'videos', 'pixel_values', 'past_key_values', 'modalities'})
        self.assertEqual(record['visual_frames'], 0)
        self.assertEqual(record['input_keys'], ['attention_mask', 'input_ids'])
        return record, processor.decoded

    def test_streamforest_completion_is_not_truncated(self):
        record, decoded = self.run_generation('streamforest-8b', [42], 'A')
        self.assertEqual(decoded, [42])
        self.assertEqual(record['raw_response'], 'A')

    def test_onestreamer_removes_prompt_and_response_prefix(self):
        record, decoded = self.run_generation('onestreamer-4b', [11, 12, 13, 42], '</Response>A')
        self.assertEqual(decoded, [42])
        self.assertEqual(record['raw_response'], 'A')
        self.assertEqual(record['native_raw_response'], '</Response>A')

    def test_silence_requires_public_option(self):
        record, _ = self.run_generation('onestreamer-4b', [11, 12, 13, 42], '</Silence>')
        self.assertEqual(record['raw_response'], 'B')
        record, _ = self.run_generation('onestreamer-4b', [11, 12, 13, 42], '</Silence>', 'A. YES\nB. NO')
        self.assertEqual(record['raw_response'], '</Silence>')


if __name__ == '__main__':
    unittest.main()
