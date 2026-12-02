"""Bounded decoded-frame cache and model-specific, independent-request batching.

No model state or KV cache is shared between questions or successive ETP polls.
"""
from collections import OrderedDict
import time
from types import MethodType


class FrameCache:
    """LRU of RGB timestamped images, bounded by decoded pixel bytes.

    Callers own copies: adapter.end_episode() may close them without corrupting
    the cache. Keys include source path AND timestamp header. Dataset identity is
    frozen by preflight; source files must remain immutable during evaluation.
    """
    def __init__(self, max_bytes=512 * 1024**2):
        self.max_bytes = max_bytes
        self.items = OrderedDict()
        self.bytes = self.hits = self.misses = 0

    def get(self, images, second):
        from .runner import front_frame
        key = (str(images['CAM_FRONT']), second)
        if key in self.items:
            self.hits += 1
            self.items.move_to_end(key)
            return self.items[key].copy()
        self.misses += 1
        im = front_frame(images, second)
        size = im.width * im.height * len(im.getbands())
        if size > self.max_bytes:
            return im
        while self.items and self.bytes + size > self.max_bytes:
            _, old = self.items.popitem(last=False)
            self.bytes -= old.width * old.height * len(old.getbands())
            old.close()
        self.items[key] = im
        self.bytes += size
        return im.copy()

    def stats(self):
        return dict(hits=self.hits, misses=self.misses, decoded_bytes=self.bytes,
                    limit_bytes=self.max_bytes)

    def close(self):
        for im in self.items.values():
            im.close()
        self.items.clear()
        self.bytes = 0


def flash_policy(model, mode):
    """Select FA2 before loading weights; explicit requests fail if unavailable."""
    if mode == 'off':
        return False, 'disabled by request'
    try:
        import torch
        import flash_attn
        if not torch.cuda.is_available():
            reason = 'CUDA unavailable on this host'
        elif torch.cuda.get_device_capability()[0] < 8:
            reason = 'FA2 requires Ampere or newer GPU for this configuration'
        else:
            return True, 'flash_attention_2; installed ' + flash_attn.__version__
    except (ImportError, OSError, RuntimeError) as exc:
        reason = f'flash_attn runtime unavailable: {type(exc).__name__}: {exc}'
    if mode == 'on':
        raise RuntimeError(reason)
    return False, reason


def validated_adapter_metadata(adapter, require_flash=False):
    """Check the shared metadata API, not model-specific attribute names.

    MiniCPM stores its verified backend as ``attn_implementation``; native HF
    adapters use ``attention_implementation``. Both expose the same metadata.
    Keep a requested FA2 backend mandatory instead of hiding a loader fallback.
    """
    metadata = adapter.run_metadata()
    actual = metadata.get('attention_implementation')
    if require_flash and actual != 'flash_attention_2':
        raise RuntimeError(
            f'Requested FlashAttention-2 was not activated; adapter reports {actual!r}')
    return metadata


def enable_penguin_flash_compat(model_class):
    """Translate its legacy FA2 capability flag for Transformers 5.

    The deployed vision forward already uses flash_attn_varlen_func. This changes
    the loader's capability declaration only, not the forward implementation.
    """
    import sys
    module = sys.modules[model_class.__module__]
    vision = getattr(module, 'PenguinVLVisionEncoderModel', None)
    if vision is None or not getattr(vision, '_supports_flash_attn_2', False):
        raise RuntimeError('Penguin vision class has no verified legacy FA2 support')
    vision._supports_flash_attn = True


def prepare_attention_compat(model, model_path):
    if model == 'penguin-vl-8b':
        from transformers import AutoConfig
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        config = AutoConfig.from_pretrained(str(model_path), trust_remote_code=True, local_files_only=True)
        cls = get_class_from_dynamic_module(config.auto_map['AutoModelForCausalLM'],
                                           str(model_path), local_files_only=True)
        enable_penguin_flash_compat(cls)


def _stats(frames, fps, backend):
    return dict(history_frames=len(frames), processor_input_frames=len(frames),
                temporal_padding_frames=0, history_duration_sec=(len(frames)-1)/fps,
                current_frame_index=len(frames)-1, model_video_input=backend)


def _internvl_inputs(adapter, requests):
    # InternVL's video processor stacks (videos, frames, C, H, W), so it
    # cannot process unequal frame counts together. Its MODEL consumes a flat
    # pixel_values patch stream; prepare each video then concatenate that stream
    # while padding only text. No temporal padding or frame loss is introduced.
    items = []
    for frames, prompt in requests:
        messages, kwargs = adapter.build_streaming_messages(frames, prompt)
        items.append(adapter._prepare_inputs(messages, processor_kwargs=kwargs))
    keys = set(items[0])
    text_keys = {'input_ids', 'attention_mask', 'token_type_ids', 'mm_token_type_ids'}
    if any(set(item)!=keys for item in items) or keys - text_keys - {'pixel_values'}:
        raise ValueError('Unsupported InternVL processor keys: '+str(keys))
    width = max(item['input_ids'].shape[-1] for item in items)
    result = {}
    for key in keys:
        if key == 'pixel_values':
            result[key] = adapter.torch.cat([item[key] for item in items], dim=0)
        else:
            value = adapter.processor.tokenizer.pad_token_id if key=='input_ids' else 0
            result[key] = adapter.torch.cat([adapter.torch.nn.functional.pad(
                item[key], (width-item[key].shape[-1],0), value=value) for item in items], dim=0)
    return result


def _native_batch(self, requests):
    """Use the native processor's conversation batch, including per-video metadata."""
    conversations, kwargs = [], None
    for frames, prompt in requests:
        messages, current = self.build_streaming_messages(frames, prompt)
        conversations.append(messages)
        if kwargs is None:
            kwargs = dict(current)
            if 'video_metadata' in kwargs:
                kwargs['video_metadata'] = list(kwargs['video_metadata'])
        else:
            if {k:v for k,v in current.items() if k!='video_metadata'} != {k:v for k,v in kwargs.items() if k!='video_metadata'}:
                raise ValueError('Incompatible processor settings in batch')
            if 'video_metadata' in current:
                kwargs['video_metadata'].extend(current['video_metadata'])
    kwargs.update(padding=True, padding_side='left')
    start = time.perf_counter()
    with self.torch.inference_mode():
        inputs = (_internvl_inputs(self, requests) if self.model_family in {'internvl3-2b','internvl3.5-8b'}
                  else self._prepare_inputs(conversations, processor_kwargs=kwargs))
        self.window_input_stats = dict(input_tokens=int(inputs['input_ids'].shape[-1]),
            valid_input_tokens=[int(row.sum()) for row in inputs.get('attention_mask', [])],
            tensor_shapes={k:list(v.shape) for k,v in inputs.items() if hasattr(v,'shape')})
        if inputs['input_ids'].shape[0] != len(requests):
            raise ValueError('Processor did not preserve request batch dimension')
        generated = self.model.generate(**inputs, do_sample=False, max_new_tokens=self.max_new_tokens)
        width = int(inputs['input_ids'].shape[-1])
        texts = self.processor.batch_decode(generated[:, width:], skip_special_tokens=True,
                                            clean_up_tokenization_spaces=False)
    elapsed = (time.perf_counter()-start)*1000
    return [(text.strip(), elapsed, _stats(frames, self.video_fps, 'native_video'))
            for text, (frames, _) in zip(texts, requests)]


def _minicpm_batch(self, requests):
    messages, temporal = [], []
    for frames, prompt in requests:
        if not frames or len(frames) > self.MAX_FRAMES_WITHOUT_PACKING:
            raise ValueError('MiniCPM batch must preserve unpacked input frames')
        messages.append([dict(role='user', content=[*frames, self.streaming_prompt_override+'\n\n'+prompt])])
        temporal.append(self._temporal_ids(len(frames)))
    start = time.perf_counter()
    with self.torch.inference_mode():
        # Match the existing single-request generation configuration exactly.
        responses = self.model.chat(msgs=messages, tokenizer=self.tokenizer,
            use_image_id=False, max_slice_nums=1, temporal_ids=temporal,
            enable_thinking=False, do_sample=False, stream=False,
            max_new_tokens=self.max_new_tokens)
    if not isinstance(responses, list) or len(responses) != len(requests):
        raise ValueError('MiniCPM returned an invalid response batch')
    elapsed = (time.perf_counter()-start)*1000
    return [(str(text).strip(), elapsed, dict(_stats(frames, self.video_fps, 'native_video_chat_temporal_ids'),
             temporal_id_scale_sec=self.TEMPORAL_ID_SCALE_SEC, video_frame_packing=1))
            for text, (frames, _) in zip(responses, requests)]


def collate_penguin(items, tokenizer, torch):
    """Penguin processor accepts one conversation; concatenate its visual streams
    in row order and left-pad text with an attention mask, as its model expects.
    Fail on unknown tensors instead of guessing how to concatenate them.
    """
    keys = set(items[0])
    if any(set(x) != keys for x in items):
        raise ValueError('Penguin processor batch keys differ')
    allowed = {'input_ids', 'attention_mask', 'pixel_values', 'grid_sizes', 'merge_sizes', 'modals'}
    if keys - allowed:
        raise ValueError('Unsupported Penguin processor keys: '+str(keys-allowed))
    width = max(x['input_ids'].shape[-1] for x in items)
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id
    if pad is None:
        raise ValueError('Tokenizer has no pad or EOS token')
    result = {}
    for key in keys | {'attention_mask'}:
        if key in ('input_ids', 'attention_mask'):
            rows = []
            for item in items:
                row = item.get(key, torch.ones_like(item['input_ids']))
                rows.append(torch.nn.functional.pad(row, (width-row.shape[-1], 0),
                            value=pad if key=='input_ids' else 0))
            result[key] = torch.cat(rows, dim=0)
        elif key == 'modals':
            result[key] = [value for item in items for value in item[key]]
        else:
            result[key] = torch.cat([item[key] for item in items], dim=0)
    return result


def _penguin_batch(self, requests):
    start = time.perf_counter()
    items = []
    for frames, prompt in requests:
        conversation = [dict(role='system', content='You are a helpful assistant.'),
            dict(role='user', content=[dict(type='video', video=list(frames), num_frames=len(frames),
                timestamps=[i/self.video_fps for i in range(len(frames))]),
                dict(type='text', text=self.streaming_prompt_override+'\n\n'+prompt)])]
        items.append(self.processor(conversation=conversation, return_tensors='pt',
            images_kwargs={'merge_size':[int(self.processor.video_merge_size)]},
            text_kwargs={'padding':False, 'padding_side':'left'}))
    inputs = collate_penguin(items, self.processor.tokenizer, self.torch)
    inputs = {k:(v.to(self.device, dtype=self.model_dtype) if k=='pixel_values' else
                   v.to(self.device) if isinstance(v, self.torch.Tensor) else v) for k,v in inputs.items()}
    self.window_input_stats = dict(input_tokens=int(inputs['input_ids'].shape[-1]),
        tensor_shapes={k:list(v.shape) for k,v in inputs.items() if hasattr(v,'shape')})
    with self.torch.inference_mode():
        output = self.model.generate(**inputs, do_sample=False, max_new_tokens=self.max_new_tokens)
    if output.shape[0] != len(requests):
        raise ValueError('Penguin returned an invalid response batch')
    texts = []
    for row, prefix in zip(output, inputs['input_ids']):
        if len(row)>len(prefix) and self.torch.equal(row[:len(prefix)], prefix):
            row = row[len(prefix):]
        text = self.processor.decode(row, skip_special_tokens=True).strip()
        if not text:
            raise RuntimeError('Penguin generated an empty response')
        texts.append(text)
    elapsed = (time.perf_counter()-start)*1000
    return [(text, elapsed, _stats(frames, self.video_fps, 'native_video_in_memory'))
            for text, (frames, _) in zip(texts, requests)]


def configure_batch(adapter, model):
    if model == 'minicpm-v-4.5':
        method = _minicpm_batch
    elif model == 'penguin-vl-8b':
        method = _penguin_batch
    else:
        method = _native_batch
        tokenizer = adapter.processor.tokenizer
        tokenizer.padding_side = 'left'
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        if tokenizer.pad_token_id is None:
            raise ValueError('Batch generation requires a pad token')
    adapter.answer_video_batch = MethodType(method, adapter)
