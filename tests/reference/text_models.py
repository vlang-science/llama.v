"""Generate compact F32 decoder fixtures and capture pinned llama.cpp logits."""

import argparse
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile

from generate import HERE, REFERENCE, build_probe, digest, verify_checkout


ARCHITECTURES = (
    "apertus", "arcee", "baichuan", "bloom", "chatglm", "codeshell", "ernie4_5",
    "exaone", "glm4", "gptneox", "internlm2", "maincoder", "olmo", "orion",
    "phi2", "plamo", "qwen", "qwen35moe", "seed_oss", "smollm3", "starcoder", "starcoder2", "xverse",
)
AFFINE_NORM = {"bloom", "codeshell", "gptneox", "orion", "phi2", "starcoder", "starcoder2"}
GELU = AFFINE_NORM - {"orion"}
FUSED_QKV = {"bloom", "gptneox", "internlm2", "qwen", "starcoder"}
BPE = {
    "bloom": "bloom", "codeshell": "codeshell", "gptneox": "olmo", "olmo": "olmo",
    "phi2": "phi-2", "starcoder": "starcoder", "starcoder2": "starcoder",
}
CONTEXT = 32
PROMPT = "ab cab"
DIM = 8
HEADS = 2
HIDDEN = 16
LAYERS = 2
TOKENS = ["<unk>", "<s>", "</s>", "▁", *"abcdefghijklmnopqrstuvwxyz"]


def write_tokenizer(writer, architecture):
    pre = BPE.get(architecture)
    if pre:
        kept = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
        extra = iter(range(256, 512))
        alphabet = [chr(byte if byte in kept else next(extra)) for byte in range(256)]
        merges = ["a b", "c a", "ca b", "1 2"]
        tokens = TOKENS[:3] + alphabet + [merge.replace(" ", "") for merge in merges]
        writer.add_tokenizer_model("gpt2")
        writer.add_tokenizer_pre(pre)
        writer.add_token_merges(merges)
    else:
        tokens = TOKENS
        writer.add_tokenizer_model("llama")
        writer.add_token_scores([0.0] * len(tokens))
    writer.add_token_list(tokens)
    writer.add_token_types([2, 3, 3] + [1] * (len(tokens) - 3))
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(2)
    writer.add_unk_token_id(0)
    writer.add_add_bos_token(True)
    return len(tokens)


def make_qwen35moe(gguf, np, path):
    """Three recurrent blocks, one full-attention block, top-2 and a shared expert."""
    writer = gguf.GGUFWriter(path, "qwen35moe")
    writer.add_name("llama.v Qwen3.5 MoE decoder fixture")
    writer.add_context_length(CONTEXT)
    writer.add_embedding_length(16)
    writer.add_block_count(4)
    writer.add_head_count(2)
    writer.add_head_count_kv(1)
    writer.add_layer_norm_rms_eps(1e-6)
    writer.add_rope_dimension_count(8)
    writer.add_rope_freq_base(10000000.0)
    writer.add_array("qwen35moe.rope.dimension_sections", [2, 1, 1, 0])
    for key, value in {
        "expert_count": 4, "expert_used_count": 2, "expert_feed_forward_length": 16,
        "expert_shared_feed_forward_length": 24, "attention.key_length": 16,
        "attention.value_length": 16, "full_attention_interval": 4,
        "ssm.conv_kernel": 4, "ssm.group_count": 1, "ssm.time_step_rank": 2,
        "ssm.inner_size": 32, "ssm.state_size": 16,
    }.items():
        writer.add_uint32("qwen35moe." + key, value)
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("qwen35")
    writer.add_token_list([*"abcdefghijklmnopqrstuvwxyz", "Ġ", "ab", "<|endoftext|>", "<|im_end|>", "0", "1"])
    writer.add_token_types([1] * 28 + [3, 3, 1, 1])
    writer.add_eos_token_id(29)
    writer.add_token_merges(["a b"])

    rng = random.Random(355)

    def tensor(name, *shape, bias=0.0):
        values = [bias + rng.uniform(-0.22, 0.22) for _ in range(int(np.prod(shape)))]
        writer.add_tensor(name, np.asarray(values, dtype=np.float32).reshape(shape))

    tensor("token_embd.weight", 32, 16)
    tensor("output.weight", 32, 16)
    tensor("output_norm.weight", 16, bias=1.0)
    for layer in range(4):
        prefix = f"blk.{layer}."
        tensor(prefix + "attn_norm.weight", 16, bias=1.0)
        tensor(prefix + "post_attention_norm.weight", 16, bias=1.0)
        for name in ("down", "gate", "up"):
            tensor(prefix + f"ffn_{name}_exps.weight", 4, 16, 16)
        tensor(prefix + "ffn_gate_inp.weight", 4, 16)
        tensor(prefix + "ffn_gate_inp_shexp.weight", 16)
        tensor(prefix + "ffn_up_shexp.weight", 24, 16)
        tensor(prefix + "ffn_gate_shexp.weight", 24, 16)
        tensor(prefix + "ffn_down_shexp.weight", 16, 24)
        if layer < 3:
            tensor(prefix + "attn_gate.weight", 32, 16)
            tensor(prefix + "attn_qkv.weight", 64, 16)
            tensor(prefix + "ssm_a", 2, bias=-1.0)
            tensor(prefix + "ssm_alpha.weight", 2, 16)
            tensor(prefix + "ssm_beta.weight", 2, 16)
            tensor(prefix + "ssm_conv1d.weight", 64, 4)
            tensor(prefix + "ssm_dt.bias", 2)
            tensor(prefix + "ssm_norm.weight", 16, bias=1.0)
            tensor(prefix + "ssm_out.weight", 16, 32)
        else:
            tensor(prefix + "attn_k.weight", 16, 16)
            tensor(prefix + "attn_k_norm.weight", 16, bias=1.0)
            tensor(prefix + "attn_q.weight", 64, 16)
            tensor(prefix + "attn_q_norm.weight", 16, bias=1.0)
            tensor(prefix + "attn_output.weight", 16, 32)
            tensor(prefix + "attn_v.weight", 16, 16)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def make_model(gguf, np, architecture, path):
    if architecture == "qwen35moe":
        return make_qwen35moe(gguf, np, path)
    rng = random.Random(2026)
    writer = gguf.GGUFWriter(path, architecture)
    writer.add_name(f"llama.v {architecture} decoder fixture")
    writer.add_context_length(CONTEXT)
    writer.add_embedding_length(DIM)
    writer.add_feed_forward_length(HIDDEN * 2 if architecture == "qwen" else HIDDEN)
    layers = {"baichuan": 40, "smollm3": 4}.get(architecture, LAYERS)
    writer.add_block_count(layers)
    writer.add_head_count(HEADS)
    kv_heads = HEADS if architecture in ("bloom", "gptneox", "qwen", "phi2") else 1
    writer.add_head_count_kv(kv_heads)
    rope_width = DIM // HEADS
    partial_rope = architecture in ("chatglm", "glm4", "gptneox", "phi2")
    writer.add_rope_dimension_count(rope_width // 2 if partial_rope else rope_width)
    writer.add_rope_freq_base(10000.0)
    if architecture in AFFINE_NORM or architecture == "olmo":
        writer.add_layer_norm_eps(1e-5)
    else:
        writer.add_layer_norm_rms_eps(1e-5)
    vocab = write_tokenizer(writer, architecture)
    if architecture == "apertus":
        writer.add_array("xielu.alpha_n", [0.8, 0.7])
        writer.add_float32("xielu.alpha_p", 0.5)
        writer.add_float32("xielu.beta", 0.5)
        writer.add_float32("xielu.eps", -1e-6)
    if architecture == "smollm3":
        writer.add_float32("smollm3.attention.scale", 0.4)
    if architecture == "gptneox":
        writer.add_bool("gptneox.use_parallel_residual", True)
    if architecture == "olmo":
        writer.add_float32("olmo.attention.clamp_kqv", 0.35)

    def tensor(name, *shape, bias=0.0):
        values = [bias + rng.randrange(-64, 65) / 256 for _ in range(int(np.prod(shape)))]
        writer.add_tensor(name, np.asarray(values, dtype=np.float32).reshape(shape))

    if architecture != "codeshell":
        tensor("token_embd.weight", vocab, DIM)
    if architecture == "bloom":
        tensor("token_embd_norm.weight", DIM, bias=1.0)
        tensor("token_embd_norm.bias", DIM)
    if architecture == "starcoder":
        tensor("position_embd.weight", CONTEXT, DIM)
    if architecture != "olmo":
        tensor("output_norm.weight", DIM, bias=1.0)
    if architecture in AFFINE_NORM:
        tensor("output_norm.bias", DIM)
    if architecture not in ("exaone", "seed_oss"):
        tensor("output.weight", vocab, DIM)
    if architecture == "phi2":
        tensor("output.bias", vocab)
    if architecture == "exaone":
        writer.add_tensor("rope_freqs.weight", np.asarray([1.0, 1.5], dtype=np.float32))
    for layer in range(layers):
        prefix = f"blk.{layer}."
        if architecture != "olmo":
            tensor(prefix + "attn_norm.weight", DIM, bias=1.0)
        if architecture in AFFINE_NORM:
            tensor(prefix + "attn_norm.bias", DIM)
        kv_dim = kv_heads * DIM // HEADS
        if architecture in FUSED_QKV:
            tensor(prefix + "attn_qkv.weight", DIM + 2 * kv_dim, DIM)
            if architecture != "internlm2":
                tensor(prefix + "attn_qkv.bias", DIM + 2 * kv_dim)
        else:
            tensor(prefix + "attn_q.weight", DIM, DIM)
            tensor(prefix + "attn_k.weight", kv_dim, DIM)
            tensor(prefix + "attn_v.weight", kv_dim, DIM)
            if architecture == "xverse":
                tensor(prefix + "attn_k.bias", kv_dim)
        tensor(prefix + "attn_output.weight", DIM, DIM)
        if architecture == "apertus" or architecture in GELU:
            tensor(prefix + "attn_output.bias", DIM)
        if architecture == "apertus":
            tensor(prefix + "attn_q_norm.bias", DIM // HEADS)
        if architecture in ("apertus", "maincoder"):
            tensor(prefix + "attn_q_norm.weight", DIM // HEADS, bias=1.0)
            tensor(prefix + "attn_k_norm.weight", DIM // HEADS, bias=1.0)
        norm = "post_attention_norm" if architecture == "seed_oss" else "ffn_norm"
        if architecture not in ("olmo", "phi2", "plamo"):
            tensor(prefix + norm + ".weight", DIM, bias=1.0)
            if architecture in AFFINE_NORM:
                tensor(prefix + norm + ".bias", DIM)
        if architecture == "glm4":
            tensor(prefix + "post_attention_norm.weight", DIM, bias=1.0)
            tensor(prefix + "post_ffw_norm.weight", DIM, bias=1.0)
        fused_ffn = architecture in ("chatglm", "glm4")
        if not fused_ffn and architecture not in GELU and architecture not in ("apertus", "arcee"):
            tensor(prefix + "ffn_gate.weight", HIDDEN, DIM)
        tensor(prefix + "ffn_up.weight", HIDDEN * (2 if fused_ffn else 1), DIM)
        tensor(prefix + "ffn_down.weight", DIM, HIDDEN)
        if architecture in GELU:
            tensor(prefix + "ffn_up.bias", HIDDEN)
            tensor(prefix + "ffn_down.bias", DIM)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument("--architecture", choices=ARCHITECTURES, action="append")
    args = parser.parse_args()
    verify_checkout(args.checkout, parser)
    sys.path.insert(0, str(args.checkout / "gguf-py"))
    import gguf
    import numpy as np

    models = HERE / "text-models"
    models.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        probe = Path(directory) / "probe"
        build_probe(args.checkout, (args.build / "bin").resolve(), "probe.c", probe)
        for architecture in args.architecture or ARCHITECTURES:
            model = models / f"{architecture}.gguf"
            make_model(gguf, np, architecture, model)
            prompt = PROMPT + ", 12! 日本語。" if architecture in BPE else PROMPT
            result = json.loads(subprocess.check_output(
                [probe, model, prompt, str(CONTEXT), "5", "portable"]
            ))
            payload = dict(reference=REFERENCE, file=model.name, sha256=digest(model),
                           prompt=prompt, context=CONTEXT, **result)
            (models / f"{architecture}.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )


if __name__ == "__main__":
    main()
