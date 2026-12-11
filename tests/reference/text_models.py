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
    "apertus", "arcee", "chatglm", "ernie4_5", "exaone", "glm4", "internlm2",
    "maincoder", "plamo", "qwen", "seed_oss", "smollm3", "xverse",
)
CONTEXT = 32
PROMPT = "ab cab"
DIM = 8
HEADS = 2
HIDDEN = 16
LAYERS = 2
TOKENS = ["<unk>", "<s>", "</s>", "▁", *"abcdefghijklmnopqrstuvwxyz"]


def make_model(gguf, np, architecture, path):
    rng = random.Random(2026)
    writer = gguf.GGUFWriter(path, architecture)
    writer.add_name(f"llama.v {architecture} decoder fixture")
    writer.add_context_length(CONTEXT)
    writer.add_embedding_length(DIM)
    writer.add_feed_forward_length(HIDDEN * 2 if architecture == "qwen" else HIDDEN)
    layers = 4 if architecture == "smollm3" else LAYERS
    writer.add_block_count(layers)
    writer.add_head_count(HEADS)
    kv_heads = HEADS if architecture == "qwen" else 1
    writer.add_head_count_kv(kv_heads)
    rope_width = DIM // HEADS
    writer.add_rope_dimension_count(rope_width // 2 if architecture in ("chatglm", "glm4") else rope_width)
    writer.add_rope_freq_base(10000.0)
    writer.add_layer_norm_rms_eps(1e-5)
    writer.add_tokenizer_model("llama")
    writer.add_token_list(TOKENS)
    writer.add_token_types([2, 3, 3] + [1] * (len(TOKENS) - 3))
    writer.add_token_scores([0.0] * len(TOKENS))
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(2)
    writer.add_unk_token_id(0)
    writer.add_add_bos_token(True)
    if architecture == "apertus":
        writer.add_array("xielu.alpha_n", [0.8, 0.7])
        writer.add_float32("xielu.alpha_p", 0.5)
        writer.add_float32("xielu.beta", 0.5)
        writer.add_float32("xielu.eps", -1e-6)
    if architecture == "smollm3":
        writer.add_float32("smollm3.attention.scale", 0.4)

    def tensor(name, *shape, bias=0.0):
        values = [bias + rng.randrange(-64, 65) / 256 for _ in range(int(np.prod(shape)))]
        writer.add_tensor(name, np.asarray(values, dtype=np.float32).reshape(shape))

    tensor("token_embd.weight", len(TOKENS), DIM)
    tensor("output_norm.weight", DIM, bias=1.0)
    if architecture not in ("exaone", "seed_oss"):
        tensor("output.weight", len(TOKENS), DIM)
    if architecture == "exaone":
        writer.add_tensor("rope_freqs.weight", np.asarray([1.0, 1.5], dtype=np.float32))
    for layer in range(layers):
        prefix = f"blk.{layer}."
        tensor(prefix + "attn_norm.weight", DIM, bias=1.0)
        kv_dim = kv_heads * DIM // HEADS
        if architecture in ("internlm2", "qwen"):
            tensor(prefix + "attn_qkv.weight", DIM + 2 * kv_dim, DIM)
            if architecture == "qwen":
                tensor(prefix + "attn_qkv.bias", DIM + 2 * kv_dim)
        else:
            tensor(prefix + "attn_q.weight", DIM, DIM)
            tensor(prefix + "attn_k.weight", kv_dim, DIM)
            tensor(prefix + "attn_v.weight", kv_dim, DIM)
            if architecture == "xverse":
                tensor(prefix + "attn_k.bias", kv_dim)
        tensor(prefix + "attn_output.weight", DIM, DIM)
        if architecture == "apertus":
            tensor(prefix + "attn_output.bias", DIM)
            tensor(prefix + "attn_q_norm.bias", DIM // HEADS)
        if architecture in ("apertus", "maincoder"):
            tensor(prefix + "attn_q_norm.weight", DIM // HEADS, bias=1.0)
            tensor(prefix + "attn_k_norm.weight", DIM // HEADS, bias=1.0)
        norm = "post_attention_norm" if architecture == "seed_oss" else "ffn_norm"
        if architecture != "plamo":
            tensor(prefix + norm + ".weight", DIM, bias=1.0)
        if architecture == "glm4":
            tensor(prefix + "post_attention_norm.weight", DIM, bias=1.0)
            tensor(prefix + "post_ffw_norm.weight", DIM, bias=1.0)
        fused_ffn = architecture in ("chatglm", "glm4")
        if not fused_ffn and architecture not in ("apertus", "arcee"):
            tensor(prefix + "ffn_gate.weight", HIDDEN, DIM)
        tensor(prefix + "ffn_up.weight", HIDDEN * (2 if fused_ffn else 1), DIM)
        tensor(prefix + "ffn_down.weight", DIM, HIDDEN)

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
            result = json.loads(subprocess.check_output(
                [probe, model, PROMPT, str(CONTEXT), "5", "portable"]
            ))
            payload = dict(reference=REFERENCE, file=model.name, sha256=digest(model),
                           prompt=PROMPT, context=CONTEXT, **result)
            (HERE / f"text-{architecture}.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )


if __name__ == "__main__":
    main()
