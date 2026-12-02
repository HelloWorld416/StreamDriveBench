"""PIE processor setup, using the existing v3 local-model adapters."""
from types import MethodType


def configure(adapter, model):
    if model == 'molmo2-8b':
        def molmo_inputs(self, messages, processor_kwargs=None):
            inputs = self.processor.apply_chat_template(messages, add_generation_prompt=True,
                tokenize=True, return_dict=True, return_tensors='pt', **dict(processor_kwargs or {}))
            return inputs.to(self.device)
        adapter._prepare_inputs = MethodType(molmo_inputs, adapter)
    if hasattr(adapter, '_prepare_inputs') and model != 'penguin-vl-8b':
        original = adapter._prepare_inputs
        def measured(self, *args, **kwargs):
            inputs = original(*args, **kwargs)
            self.window_input_stats = dict(input_tokens=int(inputs['input_ids'].shape[-1]),
                tensor_shapes={k:list(v.shape) for k,v in inputs.items() if hasattr(v,'shape')})
            return inputs
        adapter._prepare_inputs = MethodType(measured, adapter)
    adapter.window_decode_policy = 'checkpoint_default'


class SmokeAdapter:
    """Open actual images and exercise the API; never a model benchmark result."""
    def start_episode(self, eid):
        self.frames = []

    def observe_frame(self, images, local):
        image = self.build_surround_mosaic(images, frame_index=local)
        self.frames.append((local, image.size))
        image.close()

    def answer_streaming_video(self, text):
        import re
        silent = re.search(r'^([A-E])\. SILENT$', text, re.MULTILINE)
        return (silent[1] if silent else 'A'), 0., dict(history_frames=len(self.frames), synthetic_smoke_only=True)

    def answer_video_batch(self, requests):
        import re
        result = []
        for frames, text in requests:
            silent = re.search(r'^([A-E])\. SILENT$', text, re.MULTILINE)
            result.append(((silent[1] if silent else 'A'), 0.,
                           dict(history_frames=len(frames), synthetic_smoke_only=True)))
        return result

    def end_episode(self):
        self.frames = []
