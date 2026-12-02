"""Official streaming loaders behind SDB's independent-window adapter API.

No imports of torch/model repositories at module import: CPU preflight is safe.
"""
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = Path('/data/L202500514/models')
SPECS = {
    'streamforest-8b': ('StreamForest', 'StreamForest', 'StreamForest-Qwen2-7B'),
    'videochat-online-4b': ('VideoChatOnline', 'VideoChat-Online', 'VideoChatOnline-4B'),
    'onestreamer-4b': ('OneStreamer', 'OneStreamer', 'OneStreamer-4B'),
}
SETTINGS = dict(protocol='independent_causal_window15_streaming_v1', batch_size=1,
                videochat_bank_capacities=[2, 2, 12], onestreamer_pixels=[3136, 100352],
                onestreamer_control_mapping='strict_prefix_v1', cross_window_memory=False)


def checkpoint_identity(root):
    from sdb_release.common import load_json, file_hash
    root = Path(root).resolve()
    config = root/'config.json'
    if not config.is_file():
        raise FileNotFoundError(config)
    index = root/'model.safetensors.index.json'
    weights = set(load_json(index)['weight_map'].values()) if index.exists() else {'model.safetensors'}
    if not weights:
        raise ValueError('Empty checkpoint index: '+str(root))
    state = {}
    for name in sorted(weights):
        if Path(name).name != name:
            raise ValueError('Unsafe checkpoint shard name: '+name)
        p = root/name
        if not p.is_file() or p.stat().st_size <= 0 or p.with_name(p.name+'.aria2').exists():
            raise FileNotFoundError('Missing/incomplete checkpoint: '+str(p))
        state[name] = dict(size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns)
    # Include tokenizer, processors and custom checkpoint code, not just config.
    configs = {p.name:file_hash(p) for p in sorted(root.iterdir()) if p.is_file()
               and p.suffix in ('.json', '.py', '.txt', '.model')}
    return dict(path=str(root), files=configs, weights=state)


def local_assets(name):
    from sdb_release.common import file_hash
    _, repo_name, model_name = SPECS[name]
    repo = ROOT/'third_party'/repo_name
    if not repo.is_dir():
        raise FileNotFoundError(repo)
    source = {str(p.relative_to(repo)):file_hash(p) for p in sorted(repo.rglob('*.py'))
              if '.git' not in p.parts and '__pycache__' not in p.parts}
    if not source:
        raise ValueError('No official model source: '+str(repo))
    result = dict(checkpoint=checkpoint_identity(MODEL_ROOT/model_name),
                  official_source_root=str(repo), official_source_hashes=source)
    if name == 'streamforest-8b':
        result['vision_tower'] = checkpoint_identity(MODEL_ROOT/'siglip-so400m-patch14-384')
    return result


def visible_times(prompt, count):
    match = re.search(r'Only absolute times \[(\d+), (\d+)\] seconds are supplied\.', prompt)
    if not match:
        raise ValueError('Missing public window bounds')
    start, end = map(int, match.groups())
    times = list(range(start, end+1))
    if not 1 <= len(times) <= 16 or len(times) != count:
        raise ValueError('Frame count does not match causal window bounds')
    return times


def normalize_control(raw, prompt):
    """Map native controls using PUBLIC options only; keep malformed text invalid."""
    value = str(raw).strip()
    if value in ('</Silence>', '</Standby>'):
        silent = re.findall(r'^([A-E])\. SILENT$', prompt, re.MULTILINE)
        return silent[0] if len(silent) == 1 else value
    if value.startswith('</Response>'):
        return value[len('</Response>'):].strip()
    return value


class StreamingAdapter:
    def __init__(self, name, use_flash=True, max_new_tokens=16):
        import torch
        self.torch, self.name, self.max_new_tokens = torch, name, max_new_tokens
        self.frames = []
        self.window_input_stats = {}
        self.backend = 'flash_attention_2' if use_flash else 'eager'
        # Must precede media decoding on this cluster.
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats()
        _, repo_name, checkpoint = SPECS[name]
        repo = ROOT/'third_party'/repo_name
        sys.path.insert(0, str(repo))
        path = MODEL_ROOT/checkpoint
        started = time.monotonic()
        if name == 'streamforest-8b':
            from llava.model.builder import load_pretrained_model
            self.tokenizer, self.model, self.processor, _ = load_pretrained_model(
                str(path), None, 'streamforest-qwen2', multimodal=True, device_map='cuda:0',
                attn_implementation=self.backend,
                overwrite_config={'mm_vision_tower':str(MODEL_ROOT/'siglip-so400m-patch14-384')})
        elif name == 'videochat-online-4b':
            from internvl.model.videochat_online import VideoChatOnline_Stream, InternVLChatConfig
            from transformers import AutoTokenizer
            from torchvision import transforms
            from torchvision.transforms.functional import InterpolationMode
            config = InternVLChatConfig.from_pretrained(path, local_files_only=True)
            # Outer multimodal config alone does not select the nested Phi-3 kernel.
            config.llm_config._attn_implementation = self.backend
            config.vision_config.use_flash_attn = use_flash
            self.model = VideoChatOnline_Stream.from_pretrained(
                path, config=config, torch_dtype=torch.bfloat16,
                attn_implementation=self.backend, local_files_only=True).eval().cuda()
            self.model.long_bank, self.model.mid_bank, self.model.short_bank = SETTINGS['videochat_bank_capacities']
            self.tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True,
                                                           use_fast=False, local_files_only=True)
            size = config.force_image_size or config.vision_config.image_size
            self.transform = transforms.Compose([
                transforms.Resize((size, size), interpolation=InterpolationMode.BICUBIC),
                transforms.ToTensor(), transforms.Normalize((.485,.456,.406),(.229,.224,.225))])
            self.retained_indices = []
            original = self.model.extract_feature
            def measured(*args, **kwargs):
                features, sizes, indices = original(*args, **kwargs)
                self.retained_indices = [int(i) for i in indices]
                return features, sizes, indices
            self.model.extract_feature = measured
        else:
            sys.path.insert(0, str(repo/'Eval/Proactive_Eval'))
            from shared.inference_fast import Qwen3VLStreamEngine
            low, high = SETTINGS['onestreamer_pixels']
            self.engine = Qwen3VLStreamEngine(str(path), device='cuda:0', dtype='bfloat16',
                attn_implementation=self.backend, min_pixels=low, max_pixels=high)
            self.model = self.engine.model
        self.model.eval()
        if any(p.is_meta for p in self.model.parameters()):
            raise RuntimeError('Checkpoint load left unmaterialized model parameters')
        self.load_seconds = time.monotonic()-started

    def run_metadata(self):
        model = self.model.language_model if self.name == 'videochat-online-4b' else self.model
        actual = getattr(model.config, '_attn_implementation', None)
        metadata = dict(attention_implementation=actual, requested_backend=self.backend,
                        dtype=str(next(self.model.parameters()).dtype), load_seconds=self.load_seconds,
                        model_parameters=sum(p.numel() for p in self.model.parameters()), **SETTINGS)
        if self.name == 'videochat-online-4b':
            cls = type(model.model.layers[0].self_attn).__name__
            metadata['language_attention_class'] = cls
            if self.backend == 'flash_attention_2' and cls != 'Phi3FlashAttention2':
                raise RuntimeError('VideoChat Phi-3 did not enable Flash Attention 2: '+cls)
        return metadata

    def start_episode(self, eid):
        self.end_episode()
        self.episode_id = eid

    def observe_frame(self, images, local):
        if local != len(self.frames):
            raise ValueError('Frames must be chronological and contiguous')
        self.frames.append(self.build_surround_mosaic(images, frame_index=local))

    def end_episode(self):
        for frame in self.frames:
            frame.close()
        self.frames = []
        if self.name == 'videochat-online-4b':
            self.model.memorybank = None
            self.retained_indices = []

    def answer_streaming_video(self, prompt):
        torch = self.torch
        times = visible_times(prompt, len(self.frames))
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            if self.name == 'streamforest-8b':
                from llava.conversation import conv_templates
                from llava.mm_utils import tokenizer_image_token
                from llava.constants import IMAGE_TOKEN_INDEX
                conv = conv_templates['qwen_2'].copy()
                conv.append_message(conv.roles[0], '<image>\n'+prompt)
                conv.append_message(conv.roles[1], None)
                ids = tokenizer_image_token(conv.get_prompt(), self.tokenizer, IMAGE_TOKEN_INDEX,
                                            return_tensors='pt').unsqueeze(0).cuda()
                pixels = self.processor.preprocess(self.frames, return_tensors='pt')['pixel_values'].half().cuda()
                output = self.model.generate(ids, attention_mask=torch.ones_like(ids), images=[pixels],
                    modalities=['video'], max_new_tokens=self.max_new_tokens, do_sample=False, use_cache=True)
                raw = self.tokenizer.batch_decode(output, skip_special_tokens=True)[0].strip()
                self.window_input_stats = dict(input_tokens=int(ids.shape[-1]), pixel_values=list(pixels.shape))
            elif self.name == 'videochat-online-4b':
                pixels = torch.stack([self.transform(im) for im in self.frames]).to('cuda', dtype=torch.bfloat16)
                raw = self.model.chat(self.tokenizer, pixels, prompt,
                    dict(max_new_tokens=self.max_new_tokens, do_sample=False), history=None,
                    num_patches_list=[1]*len(times),
                    timestamps=[f'Frame{i+1} at {t}s: <image>' for i,t in enumerate(times)])
                if self.retained_indices != list(range(len(times))):
                    raise ValueError('VideoChat memory bank dropped/reordered input frames')
                self.window_input_stats = dict(pixel_values=list(pixels.shape), retained_indices=self.retained_indices[:])
            else:
                text = '\n'.join(f'Frame at {t} seconds: <image>' for t in times)+'\n'+prompt
                raw = self.engine.infer({'images':self.frames, 'messages':[{'role':'user','content':text}]},
                                         max_tokens=self.max_new_tokens, temperature=0.0)
        torch.cuda.synchronize()
        latency = (time.perf_counter()-started)*1000
        normalized = normalize_control(raw, prompt) if self.name == 'onestreamer-4b' else str(raw).strip()
        stats = dict(history_frames=len(times), processor_input_frames=len(times), temporal_padding_frames=0,
                     history_duration_sec=times[-1]-times[0], model_video_input=self.name,
                     state_reset_per_window=True, native_raw_response=str(raw),
                     control_normalized=normalized != str(raw).strip(),
                     peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3)
        return normalized, latency, stats
