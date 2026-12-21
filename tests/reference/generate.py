"""Regenerate checked-in reference observations from a pinned CPU build."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import wave
from control_vector_fixture import write_control_vector_fixtures
from flac_fixtures import flac_decoder_cases
from lora_fixture import write_lora_fixtures
from mp3_fixtures import mp3_decoder_cases
from mpeg_layer12_fixtures import mpeg_layer12_decoder_cases
from wav_fixtures import wav_decoder_cases, write_jfk_48k

REFERENCE = "1579b02545274244eb159d204218d8dfab37baf0"
HERE = Path(__file__).resolve().parent
GEMMA3 = (
    "gemma-3-270m-it-Q8_0.gguf", "0ef57d2c838458a1952664260dcba38e5bdda37494f3af732f06e4add24068e3",
)
GEMMA2 = (
    "gemma-2-2b-it-Q4_0.gguf", "2c1a93b3dfaaff7345ef184956f3adc78e37e6a3a4fd7bddb25bff01607ef12c",
)
GEMMA4_E2B = (
    "gemma-4-E2B-it-Q4_0.gguf", "8e30dff3ac4c8434c49a7036fa15564bdbb6044e42bf04550bf1a096ad7e6a52",
)
GEMMA4_MOE_TINY = (
    "tiny-random-gemma-4-moe-BF16.gguf", "b31f4b6f670440d4384f0bfbacf4d0e9b62a9a5a5c553e0c9e40dd9807b291d7",
)
GEMMA4_MOE_26B = (
    "gemma-4-26B-A4B-it.i1-IQ1_S.gguf", "71c9fcc2921592423de219b095fb131e915016a06aece2a4766ca11543c05631",
)
GEMMA_CHAT_PROMPT = "<start_of_turn>user\nWhat is the capital of France? Answer in one word.<end_of_turn>\n<start_of_turn>model\n"
GEMMA4_E2B_SUFFIX = "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
GEMMA4_E2B_PROMPT = "<|turn>user\nWhat is 2 + 2?  答えだけ。" + GEMMA4_E2B_SUFFIX
GEMMA4_MOE_PROMPT = "<|turn>user\n2+2=? 答えだけ。" + GEMMA4_E2B_SUFFIX
EMBEDDING_GEMMA = (
    "embeddinggemma-300M-Q8_0.gguf", "b5ce9d77a3fc4b3b39ccb5643c36777911cc4eb46a66962eadfa3f5f60490d63",
)
EMBEDDING_GEMMA_SWA4 = (
    "embeddinggemma-300M-swa4-Q8_0.gguf", "5ebcafe570e1b0401aed39e7a5a0127512fc1a8717f33d07709a7ecc8c7f064b",
)
EMBEDDING_GEMMA2 = (
    "embeddinggemma-2-Q8_0.gguf", "2188ac1deca4b77dffefd603c2776a9d76d9d74ec01841392982ebb840b09135",
)
EMBEDDING_GEMMA2_SWA4 = (
    "embeddinggemma-2-swa4-Q8_0.gguf", "5ff2fbcd9372656251a9c27cf8388dcb2c936ed880651fecf2e0922c444737f7",
)
EMBEDDING_GEMMA2_PROMPT = "東京の電車\n\n  café 42 🦊"
PHI3_128K = (
    "Phi-3-mini-128k-instruct.Q4_K_M.gguf", "3b27c1a245243b3eadf6db453ddefd419a31e388820824beeba1c60eee17d05e",
)
PHI3_PROMPT = "<|user|>\nWhat is the capital of France? Answer briefly.<|end|>\n<|assistant|>\n"
GPT2_PROMPT = "In 2024, we're writing 123456 in English.\nThe number is"
MOE_PROMPT = "<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
BITNET_PROMPT = "Once upon a time, there was a"
SMOLLM_QUANT_PROMPT = "<|im_start|>user\nWhat is 2 + 2? Answer with one digit.<|im_end|>\n<|im_start|>assistant\n"
SMOLLM_SEQUENCE_PROMPT = "The following is a sequence of increasing positive integers: 1, 2, 3, 4,"
VISION_FILES = {
    "tinygemma3-Q8_0.gguf": "7566ae7219c93ea2ecc692a931ee122d30c55261d0e2c3347acb8b939d2e9abd",
    "mmproj-tinygemma3.gguf": "93c2ba8c34574dd8f2dfda64931fc20943de2f941bfe03e6e9eca68951b80604",
    "91_cat.png": "0114454ebe3620fd130e727997d9ad9b21a441d242b60e0f756f9623cbc54148",
    "11_truck.png": "2935c6e3f3d4d78284e8ab4fb89f271c057b77956f6fc3c43daf3d6374296108",
}
QWEN3VL_FILES = {
    "Qwen3VL-2B-Instruct-Q4_K_M.gguf": "089d75c52f4b7ffc56ba998ffc50aae89fcafc755f9e7208aacca281dca6c2ae",
    "mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf": "f9a68fabba69c3b81e153367b2c7521030b0fa8bb0de400c9599c8e6725f9c82",
    "91_cat.png": VISION_FILES["91_cat.png"],
}
EMBEDDING_GEMMA2_VISION_FILES = {
    EMBEDDING_GEMMA2[0]: EMBEDDING_GEMMA2[1],
    "mmproj-embeddinggemma-2-Q8_0.gguf": "0531309472a6bc6f4b146c3736eee7795ec9db1903c25490d3c937490cef6dd8",
    "91_cat.png": VISION_FILES["91_cat.png"],
}
AUDIO_FILES = {
    "Qwen3-ASR-0.6B-Q8_0.gguf": "05c9e10cecb37f6fc0cac0e786195dba82f12c15021f0b8a09473dbf3b6f090d",
    "mmproj-Qwen3-ASR-0.6B-Q8_0.gguf": "3b5e371a03e7d14bc1b5a66f38ff3c5eec3a99b3f96deb72b3814da9adafb16d",
    "jfk.wav": "59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e",
}
EMBEDDING_GEMMA2_AUDIO_FILES = {
    EMBEDDING_GEMMA2[0]: EMBEDDING_GEMMA2[1],
    "mmproj-embeddinggemma-2-Q8_0.gguf": EMBEDDING_GEMMA2_VISION_FILES["mmproj-embeddinggemma-2-Q8_0.gguf"],
    "jfk.wav": AUDIO_FILES["jfk.wav"],
}
EMBEDDING_GEMMA2_MIXED_FILES = EMBEDDING_GEMMA2_VISION_FILES | EMBEDDING_GEMMA2_AUDIO_FILES
GEMMA4_MEDIA_FILES = {
    GEMMA4_E2B[0]: GEMMA4_E2B[1],
    "mmproj-gemma-4-E2B-it-Q8_0.gguf": "9406f99c16d68cda4f1f0552192dcc99021ea1fc6d2fd50b1dc3ccf30d04b292",
    "91_cat.png": VISION_FILES["91_cat.png"],
    "jfk.wav": AUDIO_FILES["jfk.wav"],
}
ADPCM_AUDIO_FILES = {
    "jfk-adpcm_ima_wav.wav": "d41e88236b103cc55b3915936bfcb82f16f06366cf7bdc8a7074d47eb730170f",
    "jfk-adpcm_ms.wav": "3d4748fae65e9deb118525af2e1d12456212e8d392843474abed8046412f566e",
}
MP3_AUDIO_FILES = {
    "jfk-16k.mp3": "826644cfd276a4066ceb5cefd2a31453d502fba967ed568d6054c1efc17eb1f9",
    "jfk-48k.mp3": "f7ff8002f1df6e9d169e5a4303f9dc123ee07b2556585d3cb6dd0318524fb077",
}
MPEG_AUDIO_FILES = {
    "jfk-48k.mp1": "dce701a3e808fc520bfaee2beb3b5c1d88a20e716c0535b99febe773add911f4",
    "jfk-48k.mp2": "712429242cd1e9f37f385360f9a843b23aee41175285185a2ff380c628900233",
}
CASES = [
    ("pythia-14m", "pythia-14m-Q3_K_M.gguf",
     "0886e173800414d94e5be58d727d27351ad82dc83085de8f6c68b41771deeb7b",
     "Once upon a time, an artist", 64),
    ("ernie4_5-0.3b", "ERNIE-4.5-0.3B-Base-PT.Q8_0.gguf",
     "137fed74116b1770ba70e7204a445d6dbf1ab75f7792d0fe56a142ef2f7b47e8",
     "The capital of France is", 64),
    ("stories", "stories260K.gguf", "270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d",
     "Once upon a time", 32),
    ("stories-q4-1", "stories260K-Q4_1.gguf", "e8e90a16935a7d056dcd8ff26696566d1a5d2ed9f6b37ae899d8e9a0e7c9ac69",
     "Once upon a time", 32),
    ("stories-q5-1", "stories260K-Q5_1.gguf", "da5ac956498eb73d8460660d5a5cf51aaadf88024cd6a261e618e1560da4c81d",
     "Once upon a time", 32),
    ("qwen35", "Qwen3.5-0.8B-Q4_0.gguf", "444406ddd926550c724ec18d5120a9d40ded44908a063b0e66e9a7e5464c652c",
     "<|im_start|>user\nこんにちは<|im_end|>\n<|im_start|>assistant\n<think>\n", 256),
    ("qwen35moe-35b", "Qwen3.5-35B-A3B-UD-Q2_K_XL.gguf", "855b8d11f4b52e7ea4b9eeea2fbe3555c4d96d5b7b74702b6144810db3e77270",
     "<|im_start|>user\n2+2=?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", 2048),
    ("moe", "loggenix-moe-0.12B-A0.08B-v2.Q8_0.gguf", "3da69512d5b11ac8842a1393ef1db7e9172e2e5b6b8a0cb1eb5e977f9f44c1b4",
     MOE_PROMPT, 256),
    ("moe-tq1-0", "loggenix-moe-tq1_0.gguf", "2082ee6f0181a3ef469da7bcf173649a5e47d1860db8e01d89cb43b4b2b1e000",
     MOE_PROMPT, 256),
    ("moe-tq2-0", "loggenix-moe-tq2_0.gguf", "ba4759205b65a8c805c836e3bd73eae29411fe60025986777b68066b9343ce0d",
     MOE_PROMPT, 256),
    ("llama32", "Llama-3.2-1B-Instruct-Q4_0.gguf", "fa0390e7c043f89ae1847bd6682d748041a99d4ef3de0e0b27d33b6af97a8be8",
     "Write 123456 in English. 日本語は？\n", 64),
    ("lfm2", "LFM2-350M-Q4_0.gguf", "8e3ebc1c608dc8683adf8c3b3e6a40e2f4eab22aa33b908bff2ac03a1c16d796",
     "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n", 128),
    ("gpt2", "distilgpt2.Q4_K_S.gguf", "ee814e32dc211e5327e7294980a9f42893b03e06c50ee3e3d7c1f70590b183cb",
     GPT2_PROMPT, 64),
    ("phi3-mini", "Phi-3-mini-4k-instruct-q4.gguf", "8a83c7fb9049a9b2e92266fa7ad04933bb53aa1e85136b7b30f1b8000ff2edef",
     PHI3_PROMPT, 64),
    ("phi3-mini-128k-short", *PHI3_128K, PHI3_PROMPT, 64),
    ("phi3-mini-128k-long", *PHI3_128K, PHI3_PROMPT, 4097),
    ("gpt2-q2-k", "distilgpt2.Q2_K.gguf", "2814697719664bb69a7e6081d2d23fe0caab81afe8b7982b4220a17532579cbb",
     GPT2_PROMPT, 64),
    ("gpt2-q3-k", "distilgpt2.Q3_K_S.gguf", "14b1f437231bac38adaf689f34b9a790befb3bfcef31945d7de4acaab9ce7350",
     GPT2_PROMPT, 64),
    ("gpt2-tq1-0", "distilgpt2.TQ1_0.gguf", "6d240b17a84350032b0d59fb3ab1d4e2c9fc1591805d75ca40923ee4bf0662b2",
     GPT2_PROMPT, 64),
    ("gpt2-tq2-0", "distilgpt2.TQ2_0.gguf", "66636f9b584ccb0f5bdaaff7c3ffd28c07f22667d5055d46bb0a5fbdfe46b14c",
     GPT2_PROMPT, 64),
    ("bitnet-large-q2-k", "bitnet_b1_58-large.Q2_K.gguf", "a0bc8a80e894655b03d14684b029a39ebb7327e3c78be24001205abd3efc0fd3",
     BITNET_PROMPT, 64),
    ("bitnet-large-tq2-0", "bitnet_b1_58-large.TQ2_0.gguf", "1c13ca2976b54182755f4b0c83f42c779ccef3df3c6f431bfd1ea247a42c4d90",
     BITNET_PROMPT, 64),
    ("smollm-iq4-xs", "SmolLM2-135M-Instruct-IQ4_XS.gguf", "d766661c2e39c3da78d8eddf15287af263dce1eedc1c9c8093ed8e54eb067dbc",
     "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n", 64),
    ("smollm-iq1-s", "SmolLM2-135M-Instruct.i1-IQ1_S.gguf", "937f3056e014e4ba022d4218c783ac88501b68542cde8145663eeb6c8dc96098",
     SMOLLM_SEQUENCE_PROMPT, 64),
    ("smollm-iq1-m", "SmolLM2-135M-Instruct.i1-IQ1_M.gguf", "2a1aedf1a3dcc2e241bded6937782e9a2d899d5cda7ee9764992244b8c362e10",
     SMOLLM_SEQUENCE_PROMPT, 64),
    ("smollm-iq2-xxs", "SmolLM2-135M-Instruct.i1-IQ2_XXS.gguf", "20e0c2085bff32c813b6903f680af4775a3e4ac564c40c8ab8743d9e3987f95d",
     SMOLLM_QUANT_PROMPT, 64),
    ("smollm-iq2-xs", "SmolLM2-135M-Instruct.i1-IQ2_XS.gguf", "9fb765a5cdc7f757fb8a645a233c8697ddb1370f323fb83d72b99c93bf93bd84",
     SMOLLM_QUANT_PROMPT, 64),
    ("smollm-iq2-s", "SmolLM2-135M-Instruct.i1-IQ2_S.gguf", "1f1a359ec21cd0f81377a1daafda4fe4e9d79b6bf2a1923825b2215977d9f07e",
     SMOLLM_SEQUENCE_PROMPT, 64),
    ("smollm-iq3-xxs", "SmolLM2-135M-Instruct.i1-IQ3_XXS.gguf", "8c0b4b48b196f57e99b61c418d900cab2858644e20311c96950809ef378ad92c",
     SMOLLM_SEQUENCE_PROMPT, 64),
    ("smollm-iq3-s", "SmolLM2-135M-Instruct.i1-IQ3_S.gguf", "938f46476f25b0652341a50e833b779d1f6ea5b50f238f76842384d1e9442142",
     SMOLLM_SEQUENCE_PROMPT, 64),
    ("gemma-2b-it", "gemma-2b-it-Q4_0.gguf", "4bd85c44737a479629143258eb4db6b69e9f514170fa005aae84ca23f258a94b",
     GEMMA_CHAT_PROMPT, 64),
    ("gemma2-2b", *GEMMA2, GEMMA_CHAT_PROMPT, 64),
    ("gemma2-2b-swa8", "gemma-2-2b-it-swa8-Q4_0.gguf", "ba0bf7971b5fcd8a943734f09c97cea601b4af2c8cb6509d3ea8c2b614a57a0a",
     GEMMA_CHAT_PROMPT, 64),
    ("gemma3-270m", *GEMMA3,
     "<start_of_turn>user\nWhat is 2 + 2?  答えだけ。\n\n<end_of_turn>\n<start_of_turn>model\n", 64),
    ("gemma4-e2b", *GEMMA4_E2B, GEMMA4_E2B_PROMPT, 64),
    ("gemma4-moe-tiny", *GEMMA4_MOE_TINY, GEMMA4_MOE_PROMPT, 64),
    ("gemma4-moe-26b", *GEMMA4_MOE_26B, GEMMA4_MOE_PROMPT, 64),
    ("gemma4-e2b-swa", *GEMMA4_E2B,
     "<|turn>user\nRemember the word apricot." + " blue sky" * 258
     + "\nWhat word should you remember?" + GEMMA4_E2B_SUFFIX, 576),
    ("gemma3-270m-swa", *GEMMA3, "<start_of_turn>user\nRemember the word apricot."
     + " Rain snow wind sun." * 101
     + "\nWhat word should you remember?<end_of_turn>\n<start_of_turn>model\n", 640),
    ("qwen3-asr-text", "Qwen3-ASR-0.6B-Q8_0.gguf", "05c9e10cecb37f6fc0cac0e786195dba82f12c15021f0b8a09473dbf3b6f090d",
     "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n日本語と English 123.<|im_end|>\n"
     "<|im_start|>assistant\nlanguage Japanese<asr_text>", 64),
]
INFILL_CODER = (
    "Qwen2.5-Coder-0.5B-Q4_0.gguf", "04ec983399a8d71f858d0fbe1f125aabacfe0b240dadd80bef5c11c5f3d79a42",
    "<|fim_prefix|>def add(a, b):\n    <|fim_suffix|>\n\nprint(add(2, 3))\n<|fim_middle|>",
)
CACHE_OPERATIONS = [
    ("prefill", 0, 0, 0, 0), ("prefill", 1, 0, 0, 0),
    ("remove", 0, 3, 5, 0), ("decode", 0, 0, 0, 42),
    ("shift", 0, 5, -1, -2), ("decode", 1, 0, 0, 100), ("decode", 0, 0, 0, 100),
    ("divide", 0, 3, -1, 2), ("shift", 0, -1, 2, -1), ("decode", 0, 0, 0, 276),
    ("keep", 0, 0, 0, 0), ("decode", 1, 0, 0, 1),
    ("remove", 0, -1, -1, 0), ("decode", 0, 0, 0, 1),
]
CACHE_SWA_OPERATIONS = [
    ("prefill", 0, 0, 0, 0), ("shift", 0, 4, 6, 5), ("decode", 0, 0, 0, 100),
    ("shift", 0, -1, 3, 512), ("remove", 0, 512, 513, 0), ("decode", 0, 0, 0, 42),
]
CACHE_SHARED_OPERATIONS = [
    ("prefill-shared", 0, 1, 0, 0), ("decode-shared", 0, 1, 0, 13),
    ("decode", 0, 0, 0, 42), ("decode", 1, 0, 0, 100),
    ("share", 0, 7, -1, 1), ("share", 0, 7, -1, 1), ("remove", 0, 1, 3, 0),
    ("shift", 0, 3, 5, 2), ("divide", 1, 5, 7, 2),
    ("decode", 1, 0, 0, 100), ("shift", 0, -1, 1, -1), ("decode", 0, 0, 0, 276),
    ("keep", 1, 0, 0, 0), ("decode", 0, 0, 0, 1), ("remove", 1, -1, -1, 0),
    ("decode", 0, 0, 0, 42),
]
CACHE_ROLLBACK_OPERATIONS = [
    ("prefill", 0, 0, 0, 0), ("prefill", 1, 0, 0, 0), ("reject-rewind", 0, 1, 0, 0),
    ("chunk", 0, 0, 4, 0), ("rewind", 0, 2, 0, 0), ("reject-rewind", 0, 1, 0, 0),
    ("decode", 1, 0, 0, 107), ("decode", 0, 0, 0, 107),
    ("chunk", 0, 4, 8, 0), ("rewind", 0, 3, 0, 0), ("decode", 0, 0, 0, 42),
    ("chunk", 1, 5, 10, 0), ("reject-rewind", 1, 1, 0, 0),
    ("remove", 0, 1, 3, 0), ("decode", 0, 0, 0, 100),
]
CACHE_CASES = {
    "cache": ("stories", CACHE_OPERATIONS),
    "cache-shared": ("stories", CACHE_SHARED_OPERATIONS),
    "cache-swa": ("gemma3-270m", CACHE_SWA_OPERATIONS),
    "cache-gemma4": ("gemma4-e2b", [
        ("prefill", 0, 0, 0, 0), ("shift", 0, 0, 3, 3), ("remove", 0, 7, 9, 0),
        ("decode", 0, 0, 0, 236743), ("decode", 0, 0, 0, 106),
    ]),
    "cache-longrope": ("phi3-mini-128k-long", [op for op in CACHE_OPERATIONS if op[1] == 0]),
    "cache-rollback-qwen35": ("qwen35", CACHE_ROLLBACK_OPERATIONS),
    "cache-rollback-lfm2": ("lfm2", CACHE_ROLLBACK_OPERATIONS),
}
GRAMMARS = [
    ("recursive", 'root ::= "[" entry ("," entry){0,2} "]"\nentry ::= root | [0-9]\n',
     "root", ["[", "[", "2", "]", ",", "3", "]"]),
    ("unicode", r'word ::= [\u3041-\u3096] [^x-z]?', "word", [b"\xe3", b"\x81", b"\x82", "!"]),
    ("mixed", 'root ::= "a" <s> | <[100]> "b"\n', "root", ["a", "b"]),
    ("token-after-character", 'root ::= "a" <s>\n', "root", ["a", "<s>"]),
]
LAZY_GRAMMARS = [
    ("lazy-token", 'root ::= <s> "X"', "root", "token", 1, ["!", "<s>", "X"]),
    ("lazy-word", 'root ::= "he!" [0-9]', "root", "word", "he!", ["a", " the", "!", "5"]),
]
JSON_SCHEMAS = [
    ("ordered-object", {
        "properties": {"optional": {"type": "null"}, "id": {"type": "integer", "minimum": -12, "maximum": 21},
                       "ok": {"const": True}},
        "required": ["ok", "id"],
    }, '{"id":-12,"ok":true,"optional":null}'),
    ("optional-and-additional", {
        "properties": {"kind": {"enum": ["a", "b"]}, "tag": {"type": "string", "maxLength": 2}},
        "additionalProperties": {"type": "boolean"},
    }, '{"tag":"J","other":false,"more":true}'),
    ("recursive-reference", {
        "$ref": "#/$defs/node", "$defs": {
            "node": {"anyOf": [{"type": "null"}, {"type": "array", "items": {"$ref": "#/$defs/node"},
                                                "minItems": 1, "maxItems": 2}]},
        },
    }, '[[null],null]'),
    ("tuple-and-union", {
        "prefixItems": [{"type": ["number", "null"]}, {"type": "string", "pattern": r"^(?:a|b)[0-9]{2}\.$"},
                        {"type": "string", "format": "date"}],
    }, '[1.2e-3,"a12.","2026-12-11"]'),
    ("object-intersection", {
        "allOf": [{"properties": {"x": {"const": 9007199254740993}}},
                  {"anyOf": [{"properties": {"y": {"const": False}}}, {"properties": {"z": {"type": "boolean"}}}]}],
    }, '{"x":9007199254740993,"z":true}'),
    ("enum-intersection", {"allOf": [{"enum": ["a", "b", None]}, {"enum": ["b", "c", None]}]}, 'null'),
    ("numeric-intersection", {"allOf": [{"type": "integer", "exclusiveMinimum": 9.8},
                                       {"type": "integer", "exclusiveMaximum": 12}]}, '10'),
    ("compound-constant", {"const": {"z": 1.0, "a": [None, False, '"']}}, '{"z":1.0,"a":[null,false,"\\""]}'),
    ("unanchored-pattern", {"type": "string", "pattern": "123"}, '"abc"'),
]


def digest(path):
    with path.open("rb") as stream:
        sha = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
        return sha.hexdigest()

def write_sliding_window_fixture(source, sha256, output, architecture, old, new, parser):
    if digest(source) != sha256:
        parser.error(f"unexpected SHA-256 for {source}")
    key = f"{architecture}.attention.sliding_window".encode()
    entry = struct.pack("<Q", len(key)) + key + struct.pack("<II", 4, old)
    with source.open("rb") as original:
        prefix = original.read(1024 * 1024)
        if prefix.count(entry) != 1:
            parser.error(f"missing {architecture} sliding-window metadata in {source}")
        stream = tempfile.NamedTemporaryFile(dir=output.parent, delete=False)
        staged = Path(stream.name)
        try:
            with stream:
                stream.write(prefix.replace(entry, entry[:-4] + struct.pack("<I", new)))
                shutil.copyfileobj(original, stream, 1024 * 1024)
            staged.replace(output)
        finally:
            staged.unlink(missing_ok=True)


def build_probe(checkout, libraries, source, output, link=()):
    common = source.endswith(".cpp")
    compiler = ["c++", "-std=c++17"] if common else ["cc"]
    extras = ["-I", checkout / "common", "-l", "llama-common"] if common else []
    subprocess.run([*compiler, "-O2", "-Wno-deprecated-declarations", "-I", checkout / "include",
                    "-I", checkout / "ggml/include", HERE / source, "-L", libraries,
                    f"-Wl,-rpath,{libraries}", "-l", "llama", *extras, *link, "-o", output], check=True)


def verify_checkout(checkout, parser):
    sha = subprocess.check_output(["git", "-C", checkout, "rev-parse", "HEAD"], text=True).strip()
    if sha != REFERENCE:
        parser.error(f"expected upstream revision {REFERENCE}, got {sha}")
    if subprocess.check_output(["git", "-C", checkout, "status", "--porcelain"], text=True):
        parser.error("the upstream checkout must be clean")


def vision_test_image(width=19, height=13):
    return f"P6\n{width} {height}\n255\n".encode() + bytes(
        (x * 23 + y * 41 + channel * 71) % 256
        for y in range(height) for x in range(width) for channel in range(3)
    )


def save_projected_rows(result, stem, recorded=None):
    if recorded is None:
        recorded = {}
    for index, chunk in enumerate(result["chunks"]):
        if "embedding" in chunk:
            values = chunk.pop("embedding")
            data = struct.pack(f"<{len(values)}f", *values)
            checksum = hashlib.sha256(data).hexdigest()
            if checksum not in recorded:
                file = f"{stem}-{index}.f32"
                (HERE / file).write_bytes(data)
                recorded[checksum] = file
            chunk["embedding_file"] = recorded[checksum]
            chunk["sha256"] = checksum


def write_vision_reference(probe, models, directory, parser):
    for name, expected in VISION_FILES.items():
        if digest(models / name) != expected:
            parser.error(f"unexpected SHA-256 for {models / name}")
    pattern = Path(directory) / "pattern.ppm"
    pattern.write_bytes(vision_test_image())
    cases = []
    for name, body, images, context in [
        ("cat", "<__media__>What is in the picture?", [models / "91_cat.png"], 400),
        ("two-images", "What is this: <__media__>\nAnd this: <__media__>",
         [models / "11_truck.png", pattern], 640),
    ]:
        prompt = f"<start_of_turn>user\n{body}<end_of_turn>\n<start_of_turn>model\n"
        arguments = [probe, models / "tinygemma3-Q8_0.gguf", models / "mmproj-tinygemma3.gguf",
                     prompt, str(context), "4", *images]
        result = json.loads(subprocess.check_output(arguments))
        save_projected_rows(result, f"vision-{name}")
        cases.append(dict(name=name, prompt=prompt, context=context, images=[image.name for image in images], **result))
    payload = dict(reference=REFERENCE, sha256=VISION_FILES, cases=cases)
    (HERE / "vision.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_embeddinggemma2_vision_reference(probe, models, directory, parser):
    for name, expected in EMBEDDING_GEMMA2_VISION_FILES.items():
        if digest(models / name) != expected:
            parser.error(f"unexpected SHA-256 for {models / name}")
    model, projector, cat = EMBEDDING_GEMMA2_VISION_FILES
    pattern = Path(directory) / "gemma4-pattern.ppm"
    pattern.write_bytes(vision_test_image(53, 31))
    cases = []
    recorded = {}
    for name, prompt, images in [
        ("cat", "<__media__>", [models / cat]),
        ("interleaved", "比較 <__media__> then <__media__> 終わり。", [pattern, models / cat]),
    ]:
        context = 256
        result = json.loads(subprocess.check_output([probe, models / model, models / projector,
                                                     prompt, str(context), "0", *images]))
        save_projected_rows(result, f"embeddinggemma2-vision-{name}", recorded)
        cases.append(dict(name=name, prompt=prompt, context=context, images=[image.name for image in images], **result))
    payload = dict(reference=REFERENCE, sha256=EMBEDDING_GEMMA2_VISION_FILES, cases=cases)
    (HERE / "embeddinggemma2-vision.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                                        encoding="utf-8")


def write_embeddinggemma2_audio_reference(probe, models, directory, parser):
    for name, expected in EMBEDDING_GEMMA2_AUDIO_FILES.items():
        if digest(models / name) != expected:
            parser.error(f"unexpected SHA-256 for {models / name}")
    model, projector, speech = EMBEDDING_GEMMA2_AUDIO_FILES
    pattern = Path(directory) / "gemma4-pattern.wav"
    with wave.open(str(pattern), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        pcm = [((i * 293) % 16001 - 8000) + ((i * 859) % 12001 - 6000) for i in range(11921)]
        wav.writeframes(struct.pack(f"<{len(pcm)}h", *pcm))
    cases = []
    recorded = {}
    for name, prompt, inputs in [
        ("speech", "<__media__>", [models / speech]),
        ("interleaved", "音声 <__media__> and speech <__media__> 終わり。", [pattern, models / speech]),
    ]:
        context = 512
        result = json.loads(subprocess.check_output([probe, models / model, models / projector,
                                                     prompt, str(context), "0", *inputs]))
        save_projected_rows(result, f"embeddinggemma2-audio-{name}", recorded)
        cases.append(dict(name=name, prompt=prompt, context=context, clips=[file.name for file in inputs], **result))
    payload = dict(reference=REFERENCE, sha256=EMBEDDING_GEMMA2_AUDIO_FILES, cases=cases)
    (HERE / "embeddinggemma2-audio.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                                        encoding="utf-8")


def write_gemma4_audio_stream_reference(probe, models, directory, parser, name, files, inputs):
    for file, expected in files.items():
        if digest(models / file) != expected:
            parser.error(f"unexpected SHA-256 for {models / file}")
    model, projector, speech = files
    with wave.open(str(models / speech)) as wav:
        count = wav.getnframes()
        samples = struct.unpack(f"<{count}h", wav.readframes(count))
    pcm = Path(directory) / "stream-pcm.f32"
    cases = []
    for case, sample_count, packet, pause, step_ms, first_row in inputs:
        if sample_count is None:
            sample_count = count
        pcm.write_bytes(struct.pack(f"={sample_count}f", *(samples[i % count] / 32768 for i in range(sample_count))))
        result = subprocess.run([probe, models / model, models / projector, pcm, str(packet),
                                 str(pause), str(step_ms)], check=True, capture_output=True)
        metadata = re.search(rb"^stream-metadata (\d+) (\d+) (\d+)$", result.stderr, re.M)
        width, begin, end = map(int, metadata.groups())
        steps = [dict(rows=int(rows), encoded=int(encoded), flushed=int(flushed))
                 for rows, encoded, flushed in re.findall(rb"^stream-observation (-?\d+) (\d+) (\d+)$",
                                                          result.stderr, re.M)]
        assert len(steps) == (sample_count + packet - 1) // packet + 2
        assert len(result.stdout) == sum(max(step["rows"], 0) for step in steps) * width * 4
        data = result.stdout[first_row * width * 4:]
        rows_file = HERE / f"{name}-{case}.f32"
        rows_file.write_bytes(data)
        cases.append(dict(name=case, samples=sample_count, packet=packet, pause=pause, step_ms=step_ms,
                          width=width, begin=begin, end=end, first_row=first_row, rows_file=rows_file.name,
                          rows_sha256=digest(rows_file), steps=steps))
    payload = dict(reference=REFERENCE, sha256=files, cases=cases)
    (HERE / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def write_embeddinggemma2_mixed_reference(probe, models, parser):
    for name, expected in EMBEDDING_GEMMA2_MIXED_FILES.items():
        if digest(models / name) != expected:
            parser.error(f"unexpected SHA-256 for {models / name}")
    model, projector, image, audio = EMBEDDING_GEMMA2_MIXED_FILES
    projections = ["embeddinggemma2-vision-cat-1.f32", "embeddinggemma2-audio-speech-1.f32"]
    recorded = {digest(HERE / file): file for file in projections}
    cases = []
    for name, prompt, inputs in [
        ("image-audio", "比較 <__media__> and <__media__> 終わり。", [image, audio]),
        ("audio-image", "<__media__><__media__>風景と音声", [audio, image]),
    ]:
        context = 512
        result = json.loads(subprocess.check_output([probe, models / model, models / projector,
                                                     prompt, str(context), "0", *(models / file for file in inputs)]))
        save_projected_rows(result, f"embeddinggemma2-mixed-{name}", recorded)
        cases.append(dict(name=name, prompt=prompt, context=context, media=inputs, **result))
    payload = dict(reference=REFERENCE, sha256=EMBEDDING_GEMMA2_MIXED_FILES, cases=cases)
    (HERE / "embeddinggemma2-mixed.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                                        encoding="utf-8")


def video_test_data():
    width, height = 64, 48
    data = bytearray(b"YUV4MPEG2 W64 H48 F4:1 Ip A1:1 C444\n")
    for frame in range(4):
        data.extend(b"FRAME\n")
        data.extend((x * 3 + y * 5 + frame * 37 + plane * 43) % 196 + 30
                    for plane in range(3) for y in range(height) for x in range(width))
    return data


def write_gemma4_media_reference(probe, models, directory, parser):
    for name, expected in GEMMA4_MEDIA_FILES.items():
        if digest(models / name) != expected:
            parser.error(f"unexpected SHA-256 for {models / name}")
    model, projector, cat, audio = GEMMA4_MEDIA_FILES
    speech = Path(directory) / "gemma4-speech.wav"
    with wave.open(str(models / audio)) as source, wave.open(str(speech), "wb") as target:
        target.setparams(source.getparams())
        target.writeframes(source.readframes(32001))
    video = Path(directory) / "gemma4-pattern.y4m"
    video.write_bytes(video_test_data())
    cases = []
    recorded = {}
    for name, text, files in [
        ("image", "<__media__>What animal is in this photo? Answer in one word.", [models / cat]),
        ("audio", "<__media__>Transcribe what you hear.", [speech]),
        ("mixed", "Listen to <__media__> and look at <__media__>. What animal is shown?", [speech, models / cat]),
        ("video", "<__media__>Describe this short video in one sentence.", [video]),
    ]:
        prompt = "<|turn>user\n" + text + GEMMA4_E2B_SUFFIX
        context = 512
        result = json.loads(subprocess.check_output([probe, models / model, models / projector,
                                                     prompt, str(context), "4", *files]))
        save_projected_rows(result, f"gemma4-e2b-media-{name}", recorded)
        cases.append(dict(name=name, prompt=prompt, context=context, media=[file.name for file in files], **result))
    payload = dict(reference=REFERENCE, sha256=GEMMA4_MEDIA_FILES, video_sha256=digest(video), cases=cases)
    (HERE / "gemma4-e2b-media.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_embeddinggemma2_video_reference(probe, models, directory, parser):
    model = EMBEDDING_GEMMA2[0]
    projector = "mmproj-embeddinggemma-2-Q8_0.gguf"
    names = {name: EMBEDDING_GEMMA2_VISION_FILES[name] for name in (model, projector)}
    for name, expected in names.items():
        if digest(models / name) != expected:
            parser.error(f"unexpected SHA-256 for {models / name}")
    video = Path(directory) / "gemma4-pattern.y4m"
    video.write_bytes(video_test_data())
    cases = []
    recorded = {}
    for name, prompt, fps, timestamp_ms in [
        ("default", "動画 <__media__> 終わり。", 4, 5000),
        ("sampled", "<__media__>風景", 2, 250),
    ]:
        context = 512
        env = dict(os.environ, LLAMA_V_REFERENCE_VIDEO_FPS=str(fps),
                   LLAMA_V_REFERENCE_VIDEO_TIMESTAMP_MS=str(timestamp_ms))
        result = json.loads(subprocess.check_output([probe, models / model, models / projector,
                                                     prompt, str(context), "0", video], env=env))
        save_projected_rows(result, f"embeddinggemma2-video-{name}", recorded)
        cases.append(dict(name=name, prompt=prompt, context=context, video_fps=fps,
                          video_timestamp_ms=timestamp_ms, **result))
    payload = dict(reference=REFERENCE, sha256=names, video_sha256=digest(video), cases=cases)
    (HERE / "embeddinggemma2-video.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                                        encoding="utf-8")


def write_audio_reference(probe, models, directory, parser, variant):
    checksums = dict(AUDIO_FILES)
    converted = {"audio-adpcm": ADPCM_AUDIO_FILES, "audio-mp3": MP3_AUDIO_FILES,
                 "audio-mpeg": MPEG_AUDIO_FILES}.get(variant, {})
    checksums.update(converted)
    for name, expected in checksums.items():
        if digest(models / name) != expected:
            parser.error(f"unexpected SHA-256 for {models / name}")
    model, projector, wav = AUDIO_FILES
    prompt = ("<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<__media__><|im_end|>\n"
              "<|im_start|>assistant\n")
    context = 256
    tracks = [models / wav]
    if variant == "audio-resampled":
        wav_path = Path(directory) / "jfk-48k.wav"
        write_jfk_48k(models / wav, wav_path)
        checksums[wav_path.name] = digest(wav_path)
        tracks = [wav_path]
    elif converted:
        tracks = [models / name for name in converted]
    cases = []
    for audio_path in tracks:
        result = json.loads(subprocess.check_output([probe, models / model, models / projector,
                                                     prompt, str(context), "64", audio_path]))
        name = audio_path.stem if audio_path.suffix == ".wav" else f"{audio_path.stem}-{audio_path.suffix[1:]}"
        save_projected_rows(result, f"audio-{name}")
        cases.append(dict(name=name, prompt=prompt, context=context, audio=audio_path.name, **result))
    payload = dict(reference=REFERENCE, sha256=checksums, cases=cases)
    (HERE / f"{variant}.json").write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")


def write_audio_decoder_references(checkout, directory, formats):
    probe = Path(directory) / "audio_decode_probe"
    include = checkout / "vendor" / "miniaudio"
    subprocess.run(["cc", "-O2", "-I", include, HERE / "audio_decode_probe.c", "-lm", "-o", probe], check=True)
    inputs = {"wav": wav_decoder_cases(), "flac": flac_decoder_cases(),
              "mp3": mp3_decoder_cases(directory), "mpeg": mpeg_layer12_decoder_cases(directory)}
    for format_name in formats:
        cases = []
        for name, data in inputs[format_name]:
            source = Path(directory) / f"{name}.{format_name}"
            source.write_bytes(data)
            samples = json.loads(subprocess.check_output([probe, source]))
            cases.append(dict(name=name, **{format_name: data.hex()}, samples=samples))
        payload = dict(reference=REFERENCE, cases=cases)
        (HERE / f"{format_name}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def write_qwen3vl_reference(probe, models, directory, parser):
    for name, expected in QWEN3VL_FILES.items():
        if digest(models / name) != expected:
            parser.error(f"unexpected SHA-256 for {models / name}")
    model, projector, cat = QWEN3VL_FILES
    pattern = Path(directory) / "pattern.ppm"
    pattern.write_bytes(vision_test_image(192, 128))
    cases = []
    recorded = {}
    for name, body, images, steps in [
        ("cat", "<__media__>What animal is this?", [models / cat], 12),
        ("two-images", "First: <__media__>\nSecond: <__media__>\nDescribe these two images.",
         [models / cat, pattern], 8),
    ]:
        prompt = f"<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n"
        context = 256
        result = json.loads(subprocess.check_output([probe, models / model, models / projector,
                                                     prompt, str(context), str(steps), *images]))
        save_projected_rows(result, f"qwen3vl-{name}", recorded)
        cases.append(dict(name=name, prompt=prompt, context=context, images=[image.name for image in images], **result))
    payload = dict(reference=REFERENCE, sha256=QWEN3VL_FILES, cases=cases)
    (HERE / "qwen3vl-vision.json").write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument("--models", type=Path, default=HERE.parent.parent / "models")
    parser.add_argument("--vision-models", type=Path, help="directory with the two TinyGemma3 GGUFs and test PNGs")
    parser.add_argument("--qwen3vl-models", type=Path, help="directory with the two Qwen3VL GGUFs and 91_cat.png")
    parser.add_argument("--audio-models", type=Path, help="directory with the Qwen3-ASR GGUFs and WAV fixtures")
    parser.add_argument("--compact-models", type=Path, default=HERE.parent.parent / ".build/port-reference/compact-quants",
                        help="output directory for the generated DistilGPT2 mixed-precision fixture")
    parser.add_argument("--iq1-models", type=Path, default=HERE.parent.parent / ".build/port-reference/iq1-models",
                        help="output directory for the generated DistilGPT2 IQ1 fixture")
    parser.add_argument("--iq2-models", type=Path, default=HERE.parent.parent / ".build/port-reference/iq2-models",
                        help="output directory for the generated DistilGPT2 IQ2 fixture")
    parser.add_argument("--iq3-models", type=Path, default=HERE.parent.parent / ".build/port-reference/iq3-models",
                        help="output directory for the generated DistilGPT2 IQ3 fixture")
    parser.add_argument("--case", choices=[case[0] for case in CASES] + ["samplers", "grammar", "embeddings",
                                                                      "embeddinggemma", "embeddinggemma-swa4", "embeddinggemma-long",
                                                                      "embeddinggemma2", "embeddinggemma2-swa4",
                                                                      "embeddinggemma2-long", "embeddinggemma2-swa4-long",
                                                                      "lora", "lora-moe", "control-vector", "draft-rejection",
                                                                      "ngram-simple", "ngram-map", "ngram-mod",
                                                                      "ngram-cache", "dry", "dry-bpe", "adaptive",
                                                                      "infill", "infill-bpe", "infill-coder", "k-quants",
                                                                      "iq1", "iq2", "iq3", "iq4", "compact-quants", "compact-model",
                                                                      "ternary-quants", "iq1-model", "iq2-model", "iq3-model",
                                                                      "auxiliary-tensors", "affine-quants",
                                                                      "json-schema", "vision", "qwen3vl-vision", "embeddinggemma2-vision",
                                                                      "embeddinggemma2-audio", "embeddinggemma2-mixed",
                                                                      "embeddinggemma2-video", "embeddinggemma2-audio-stream",
                                                                      "gemma4-e2b-media", "gemma4-e2b-audio-stream", "audio",
                                                                      "audio-resampled", "audio-adpcm", "audio-mp3",
                                                                      "audio-mpeg", "wav", "flac", "mp3", "mpeg"]
                        + list(CACHE_CASES),
                        action="append")
    args = parser.parse_args()
    verify_checkout(args.checkout, parser)
    libraries = (args.build / "bin").resolve()
    with tempfile.TemporaryDirectory() as directory:
        if not args.case or "auxiliary-tensors" in args.case:
            probe = Path(directory) / "auxiliary_tensors_probe"
            model = Path(directory) / "auxiliary-tensors.gguf"
            build_probe(args.checkout, libraries, "auxiliary_tensors_probe.c", probe,
                        link=("-l", "ggml-cpu", "-l", "ggml-base"))
            tensors = json.loads(subprocess.check_output([probe, model]))
            payload = dict(reference=REFERENCE, gguf=model.read_bytes().hex(), tensors=tensors)
            (HERE / "auxiliary-tensors.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        audio_formats = [name for name in ("wav", "flac", "mp3", "mpeg") if not args.case or name in args.case]
        if audio_formats:
            write_audio_decoder_references(args.checkout, directory, audio_formats)
        audio_cases = [name for name in ("audio", "audio-resampled", "audio-adpcm", "audio-mp3", "audio-mpeg")
                       if not args.case or name in args.case]
        stream_cases = {"embeddinggemma2-audio-stream", "gemma4-e2b-audio-stream"}.intersection(args.case or [])
        if stream_cases:
            stream_probe = Path(directory) / "audio_stream_probe"
            build_probe(args.checkout, libraries, "audio_stream_probe.c", stream_probe,
                        link=("-I", args.checkout / "tools/mtmd", "-l", "mtmd"))
            if "embeddinggemma2-audio-stream" in stream_cases:
                write_gemma4_audio_stream_reference(stream_probe, args.models, directory, parser,
                    "embeddinggemma2-audio-stream", EMBEDDING_GEMMA2_AUDIO_FILES, [
                        ("speech", None, 2171, 3, 320, 0),
                        ("segment-reset", 482571, 160003, -1, 640, 749),
                        ("empty", 0, 2171, -1, 320, 0),
                    ])
            if "gemma4-e2b-audio-stream" in stream_cases:
                files = {name: digest for name, digest in GEMMA4_MEDIA_FILES.items() if name != "91_cat.png"}
                write_gemma4_audio_stream_reference(stream_probe, args.models, directory, parser,
                    "gemma4-e2b-audio-stream", files, [("speech", 32001, 2171, 3, 320, 0)])
        media_cases = {"vision", "qwen3vl-vision", "embeddinggemma2-vision", "embeddinggemma2-audio",
                       "embeddinggemma2-mixed", "gemma4-e2b-media"}
        if audio_cases or not args.case or media_cases.intersection(args.case) or "embeddinggemma2-video" in args.case:
            media_probe = Path(directory) / "media_probe"
            build_probe(args.checkout, libraries, "media_probe.c", media_probe,
                        link=("-I", args.checkout / "tools/mtmd", "-l", "mtmd"))
            if not args.case or "vision" in args.case:
                write_vision_reference(media_probe, args.vision_models or args.models, directory, parser)
            if not args.case or "qwen3vl-vision" in args.case:
                write_qwen3vl_reference(media_probe, args.qwen3vl_models or args.models, directory, parser)
            if not args.case or "embeddinggemma2-vision" in args.case:
                write_embeddinggemma2_vision_reference(media_probe, args.models, directory, parser)
            if not args.case or "embeddinggemma2-audio" in args.case:
                write_embeddinggemma2_audio_reference(media_probe, args.models, directory, parser)
            if not args.case or "embeddinggemma2-mixed" in args.case:
                write_embeddinggemma2_mixed_reference(media_probe, args.models, parser)
            if "embeddinggemma2-video" in args.case:
                write_embeddinggemma2_video_reference(media_probe, args.models, directory, parser)
            if "gemma4-e2b-media" in (args.case or []):
                write_gemma4_media_reference(media_probe, args.models, directory, parser)
            for variant in audio_cases:
                write_audio_reference(media_probe, args.audio_models or args.models, directory, parser, variant)
        quant_cases = [name for name in ["k-quants", "iq1", "iq2", "iq3", "iq4", "compact-quants",
                                         "ternary-quants", "affine-quants"]
                       if not args.case or name in args.case]
        if quant_cases:
            quant_probe = Path(directory) / "k_quant_probe"
            build_probe(args.checkout, libraries, "k_quant_probe.c", quant_probe,
                        link=("-l", "ggml-cpu", "-l", "ggml-base"))
            for name in quant_cases:
                command = [quant_probe] if name == "k-quants" else [quant_probe, name]
                payload = dict(reference=REFERENCE, **json.loads(subprocess.check_output(command)))
                (HERE / f"{name}.json").write_text(json.dumps(payload, separators=(",", ":")) + "\n",
                                                   encoding="utf-8")
        if not args.case or "samplers" in args.case:
            sampler_probe = Path(directory) / "sampler_probe"
            build_probe(args.checkout, libraries, "sampler_probe.c", sampler_probe)
            payload = dict(reference=REFERENCE, **json.loads(subprocess.check_output([sampler_probe])))
            (HERE / "samplers.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        if not args.case or {"grammar", "json-schema"}.intersection(args.case):
            grammar_probe = Path(directory) / "grammar_probe"
            build_probe(args.checkout, libraries, "grammar_probe.c", grammar_probe)
            _, file, sha256, _, _ = CASES[0]
            model = args.models / file
            if digest(model) != sha256:
                parser.error(f"unexpected SHA-256 for {model}")
        if not args.case or "json-schema" in args.case:
            schema_probe = Path(directory) / "json_schema_probe"
            build_probe(args.checkout, libraries, "json_schema_probe.cpp", schema_probe)
            schema_cases = []
            for name, source, replay in JSON_SCHEMAS:
                schema = json.dumps(source, ensure_ascii=False, separators=(",", ":"))
                grammar = subprocess.check_output([schema_probe, schema], text=True)
                command = [grammar_probe, model, grammar, "root", "eager", "", *replay]
                frames = json.loads(subprocess.check_output(command))
                schema_cases.append(dict(name=name, schema=schema, replay=replay, frames=frames))
            payload = dict(reference=REFERENCE, file=file, sha256=sha256, cases=schema_cases)
            (HERE / "json-schema.json").write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n",
                                                   encoding="utf-8")
        if not args.case or "grammar" in args.case:
            grammar_cases = []
            for name, grammar, root, pieces in GRAMMARS:
                frames = json.loads(subprocess.check_output([grammar_probe, model, grammar, root, "eager", "", *pieces]))
                grammar_cases.append(dict(name=name, grammar=grammar, root=root, frames=frames))
            for name, grammar, root, kind, trigger, pieces in LAZY_GRAMMARS:
                pattern = re.escape(trigger) if kind == "word" else str(trigger)
                command = [grammar_probe, model, grammar, root, kind, pattern, *pieces]
                frames = json.loads(subprocess.check_output(command))
                grammar_cases.append(dict(name=name, grammar=grammar, root=root,
                                          trigger_kind=kind, trigger=str(trigger), frames=frames))
            payload = dict(reference=REFERENCE, file=file, sha256=sha256, cases=grammar_cases)
            (HERE / "grammar.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8")
        _, file, sha256, prompt, _ = CASES[0]
        embedding_cases = [
            ("embeddings", file, sha256, prompt),
            ("embeddinggemma", *EMBEDDING_GEMMA, "東京の電車"),
            ("embeddinggemma-swa4", *EMBEDDING_GEMMA_SWA4, "東京の電車"),
            ("embeddinggemma2", *EMBEDDING_GEMMA2, EMBEDDING_GEMMA2_PROMPT),
            ("embeddinggemma2-swa4", *EMBEDDING_GEMMA2_SWA4, EMBEDDING_GEMMA2_PROMPT),
        ]
        if args.case and "embeddinggemma-long" in args.case:
            embedding_cases.append(("embeddinggemma-long", *EMBEDDING_GEMMA, " blue sky" * 300 + " over 東京。"))
        if args.case and "embeddinggemma2-long" in args.case:
            embedding_cases.append(("embeddinggemma2-long", *EMBEDDING_GEMMA2, " blue sky" * 300 + " over 東京。"))
        if args.case and "embeddinggemma2-swa4-long" in args.case:
            embedding_cases.append(("embeddinggemma2-swa4-long", *EMBEDDING_GEMMA2_SWA4, " blue sky" * 300 + " over 東京。"))
        selected_embeddings = [case for case in embedding_cases if not args.case or case[0] in args.case]
        if selected_embeddings:
            embedding_probe = Path(directory) / "embedding_probe"
            build_probe(args.checkout, libraries, "embedding_probe.c", embedding_probe)
            for name, file, sha256, prompt in selected_embeddings:
                model = args.models / file
                if name == "embeddinggemma-swa4" and not model.exists():
                    write_sliding_window_fixture(args.models / EMBEDDING_GEMMA[0], EMBEDDING_GEMMA[1],
                                                 model, "gemma-embedding", 512, 4, parser)
                if name.startswith("embeddinggemma2-swa4") and not model.exists():
                    write_sliding_window_fixture(args.models / EMBEDDING_GEMMA2[0], EMBEDDING_GEMMA2[1],
                                                 model, "gemma-embedding2", 1024, 4, parser)
                if digest(model) != sha256:
                    parser.error(f"unexpected SHA-256 for {model}")
                command = [embedding_probe, model, prompt]
                if name != "embeddings":
                    command.append("portable")
                if name.endswith("-long"):
                    command.append("mean")
                result = json.loads(subprocess.check_output(command))
                payload = dict(reference=REFERENCE, file=file, sha256=sha256, prompt=prompt, **result)
                (HERE / f"{name}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                                    encoding="utf-8")
        cache_cases = [name for name in CACHE_CASES if not args.case or name in args.case]
        if cache_cases:
            cache_probe = Path(directory) / "cache_probe"
            build_probe(args.checkout, libraries, "cache_probe.c", cache_probe)
            for name in cache_cases:
                case, operations = CACHE_CASES[name]
                _, file, sha256, prompt, context = next(case_data for case_data in CASES if case_data[0] == case)
                if case == "stories":
                    prompt = "Once upon a time there was a little girl"
                model = args.models / file
                if digest(model) != sha256:
                    parser.error(f"unexpected SHA-256 for {model}")
                actions = [":".join(map(str, fields)) for fields in operations]
                slots = 3 if name.startswith("cache-rollback-") else 0
                command = [cache_probe, model, prompt, str(context), str(slots), *actions]
                result = json.loads(subprocess.check_output(command))
                payload = dict(reference=REFERENCE, file=file, sha256=sha256, prompt=prompt, context=context,
                               operations=[dict(zip(("name", "id", "start", "end", "argument"), fields))
                                           for fields in operations], **result)
                if slots:
                    payload["rollback_slots"] = slots
                (HERE / f"{name}.json").write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
                                                   + "\n", encoding="utf-8")
        lora_cases = [name for name in ["lora", "lora-moe"] if not args.case or name in args.case]
        if lora_cases:
            lora_probe = Path(directory) / "lora_probe"
            build_probe(args.checkout, libraries, "lora_probe.c", lora_probe)
            for name in lora_cases:
                moe = name == "lora-moe"
                base_case, file, sha256, prompt, context = CASES[2 if moe else 0]
                model = args.models / file
                if digest(model) != sha256:
                    parser.error(f"unexpected SHA-256 for {model}")
                adapters = write_lora_fixtures(HERE / "adapters", moe)
                baseline = json.loads((HERE / f"{base_case}.json").read_text(encoding="utf-8"))
                replay = [frame["next"] for frame in baseline["frames"][:2]]
                command = [lora_probe, model, prompt, str(context), adapters[0], adapters[1] if len(adapters) == 2 else "",
                           *map(str, replay)]
                result = json.loads(subprocess.check_output(command))
                payload = dict(reference=REFERENCE, file=file, sha256=sha256, prompt=prompt,
                               replay=replay, adapters=[dict(file=p.name, sha256=digest(p)) for p in adapters],
                               **result)
                (HERE / f"{name}.json").write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n",
                                                   encoding="utf-8")
        if not args.case or "control-vector" in args.case:
            control_probe = Path(directory) / "control_vector_probe"
            build_probe(args.checkout, libraries, "control_vector_probe.cpp", control_probe)
            base_case, file, sha256, prompt, context = CASES[0]
            model = args.models / file
            if digest(model) != sha256:
                parser.error(f"unexpected SHA-256 for {model}")
            vectors = write_control_vector_fixtures(HERE / "adapters")
            baseline = json.loads((HERE / f"{base_case}.json").read_text(encoding="utf-8"))
            replay = [frame["next"] for frame in baseline["frames"][:2]]
            result = json.loads(subprocess.check_output([control_probe, model, prompt, str(context), *vectors,
                                                         *map(str, replay)]))
            payload = dict(reference=REFERENCE, file=file, sha256=sha256, prompt=prompt, replay=replay,
                           vectors=[dict(file=p.name, sha256=digest(p)) for p in vectors], **result)
            (HERE / "control-vector.json").write_text(json.dumps(payload, separators=(",", ":")) + "\n",
                                                      encoding="utf-8")
        if not args.case or "draft-rejection" in args.case:
            rejection_probe = Path(directory) / "draft_rejection_probe"
            build_probe(args.checkout, libraries, "draft_rejection_probe.cpp", rejection_probe)
            _, file, sha256, prompt, _ = CASES[0]
            model = args.models / file
            if digest(model) != sha256:
                parser.error(f"unexpected SHA-256 for {model}")
            result = json.loads(subprocess.check_output([rejection_probe, model, prompt]))
            payload = dict(reference=REFERENCE, file=file, sha256=sha256, prompt=prompt, **result)
            (HERE / "draft-rejection.json").write_text(json.dumps(payload, indent=2) + "\n",
                                                       encoding="utf-8")
        if not args.case or "ngram-simple" in args.case:
            ngram_probe = Path(directory) / "ngram_probe"
            build_probe(args.checkout, libraries, "ngram_probe.cpp", ngram_probe)
            payload = dict(reference=REFERENCE, **json.loads(subprocess.check_output([ngram_probe])))
            (HERE / "ngram-simple.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        if not args.case or "ngram-map" in args.case:
            map_probe = Path(directory) / "ngram_map_probe"
            build_probe(args.checkout, libraries, "ngram_map_probe.cpp", map_probe)
            payload = dict(reference=REFERENCE, **json.loads(subprocess.check_output([map_probe])))
            (HERE / "ngram-map.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        if not args.case or "ngram-mod" in args.case:
            mod_probe = Path(directory) / "ngram_mod_probe"
            build_probe(args.checkout, libraries, "ngram_mod_probe.cpp", mod_probe)
            payload = dict(reference=REFERENCE, **json.loads(subprocess.check_output([mod_probe])))
            (HERE / "ngram-mod.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        if not args.case or "ngram-cache" in args.case:
            cache_probe = Path(directory) / "ngram_cache_probe"
            build_probe(args.checkout, libraries, "ngram_cache_probe.cpp", cache_probe)
            payload = dict(reference=REFERENCE, **json.loads(subprocess.check_output([cache_probe, directory])))
            (HERE / "ngram-cache.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        for probe_name, names in (("dry_probe", ("dry", "dry-bpe")),
                                  ("infill_probe", ("infill", "infill-bpe"))):
            selected = [(index, name) for index, name in enumerate(names)
                        if not args.case or name in args.case]
            coder = probe_name == "infill_probe" and (not args.case or "infill-coder" in args.case)
            if not selected and not coder:
                continue
            probe = Path(directory) / probe_name
            build_probe(args.checkout, libraries, probe_name + ".c", probe)
            for index, name in selected:
                _, file, sha256, _, _ = CASES[index]
                model = args.models / file
                if digest(model) != sha256:
                    parser.error(f"unexpected SHA-256 for {model}")
                payload = dict(reference=REFERENCE, file=file, sha256=sha256,
                               **json.loads(subprocess.check_output([probe, model])))
                (HERE / (name + ".json")).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            if coder:
                file, sha256, prompt = INFILL_CODER
                model = args.models / file
                if digest(model) != sha256:
                    parser.error(f"unexpected SHA-256 for {model}")
                payload = dict(reference=REFERENCE, file=file, sha256=sha256, prompt=prompt,
                               **json.loads(subprocess.check_output([probe, model, prompt])))
                (HERE / "infill-coder.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        if not args.case or "adaptive" in args.case:
            adaptive_probe = Path(directory) / "adaptive_probe"
            build_probe(args.checkout, libraries, "adaptive_probe.c", adaptive_probe)
            payload = dict(reference=REFERENCE, **json.loads(subprocess.check_output([adaptive_probe])))
            (HERE / "adaptive.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        model_cases = [case for case in CASES if not args.case or case[0] in args.case]
        mixed_models = [("compact-model", "distilgpt2-compact.gguf", args.compact_models, []),
                        ("iq1-model", "distilgpt2-iq1.gguf", args.iq1_models, ["iq1-model"]),
                        ("iq2-model", "distilgpt2-iq2.gguf", args.iq2_models, ["iq2-model"]),
                        ("iq3-model", "distilgpt2-iq3.gguf", args.iq3_models, ["iq3-model"])]
        mixed_cases = [case for case in mixed_models if not args.case or case[0] in args.case]
        if not model_cases and not mixed_cases:
            return
        probe = Path(directory) / "probe"
        build_probe(args.checkout, libraries, "probe.c", probe)
        if mixed_cases:
            _, file, sha256, prompt, context = next(case for case in CASES if case[0] == "gpt2")
            source = args.models / file
            if digest(source) != sha256:
                parser.error(f"unexpected SHA-256 for {source}")
            builder = Path(directory) / "compact_model_fixture"
            build_probe(args.checkout, libraries, "compact_model_fixture.c", builder, link=("-l", "ggml-base"))
            for name, filename, output_dir, flags in mixed_cases:
                output_dir.mkdir(parents=True, exist_ok=True)
                model = output_dir / filename
                subprocess.run([builder, source, model, *flags], check=True)
                result = json.loads(subprocess.check_output([probe, model, prompt, str(context), "6", "portable"]))
                payload = dict(reference=REFERENCE, file=model.name, sha256=digest(model), prompt=prompt, context=context,
                               source=dict(file=file, sha256=sha256), **result)
                (HERE / f"{name}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                                   encoding="utf-8")
        for name, file, sha256, prompt, context in model_cases:
            model = args.models / file
            if name == "gemma2-2b-swa8" and not model.exists():
                write_sliding_window_fixture(args.models / GEMMA2[0], GEMMA2[1], model, "gemma2", 4096, 8, parser)
            if digest(model) != sha256:
                parser.error(f"unexpected SHA-256 for {model}")
            portable = name.startswith(("bitnet-", "smollm-iq1-", "smollm-iq2-", "smollm-iq3-"))
            frames = 10 if name.startswith("phi3-mini") else 6 if portable else {
                "qwen35moe-35b": 8, "stories": 8, "stories-q4-1": 8, "stories-q5-1": 8, "llama32": 6,
                "gpt2-tq1-0": 6, "gpt2-tq2-0": 6, "gemma-2b-it": 8,
                "gemma2-2b": 8, "gemma2-2b-swa8": 8, "gemma3-270m-swa": 2,
                "gemma4-e2b": 8, "gemma4-e2b-swa": 2, "gemma4-moe-tiny": 6, "gemma4-moe-26b": 6,
            }.get(name, 4)
            command = [probe, model, prompt, str(context), str(frames)]
            if portable or name in ("pythia-14m", "qwen35moe-35b") or name.startswith(("gemma-", "gemma2-", "gemma4-")):
                command.append("portable")
            result = json.loads(subprocess.check_output(command))
            payload = dict(reference=REFERENCE, file=file, sha256=sha256, prompt=prompt, context=context, **result)
            (HERE / f"{name}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
