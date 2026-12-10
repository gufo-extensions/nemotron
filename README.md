# Nemotron Gufo extension

A community [Gufo](https://github.com/gufo-org/gufo) extension for NVIDIA's
Nemotron-H models on AMD Strix Halo (`gfx1151`).

> **Status:** 0.4.3 builds against Gufo 0.41.0 (extension API 0.3.11 or
> later).
> Text generation runs through `gufo serve`, `prompt`, `chat` and `bench`,
> with LiLiCorr drafting, Gufo's continuation cache and image input through
> NVIDIA's vision projector. See
> [quality](docs/models/nemotron-3.5-bolt/QUALITY.md),
> [benchmarks](docs/models/nemotron-3.5-bolt/BENCHMARKS.md) and the known
> limits below.

## Models

| Provider | Model | Files |
| --- | --- | --- |
| `nemotron35-bolt` | Nemotron 3.5 Bolt 74B-A9B | NVIDIA's QAD 24 GB GGUF; optionally its LiLiCorr drafter GGUF and its vision projector GGUF (`mmproj-…`) |

The weights aren't part of this repository. They're published by NVIDIA under
its own license (OpenMDW-1.1); read it before you download them.

`gufo model install nemotron-3.5-bolt` downloads the trunk, the drafter and
the projector at the revisions the extension was tested with (`e0fecb69`,
LiLiCorr `182d2987`) and checks their SHA-256 against `models.lock.json`;
it prints the paths for `--dflash-model` and `--mmproj`, and
`--model nemotron-3.5-bolt` names the trunk.

## Use

```sh
MODEL=/models/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf
DRAFT=/models/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr.gguf
PROJECTOR=/models/mmproj-NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf
gufo prompt --model "$MODEL" --prompt 'What is the capital of France?' --think off
gufo prompt --model "$MODEL" --mmproj "$PROJECTOR" --image screen.png \
  --prompt 'What does the dialog ask?' --think off
gufo serve llm --model "$MODEL" --mmproj "$PROJECTOR" \
  --speculative dflash2 --dflash-model "$DRAFT"
```

- Thinking is on by default and its text arrives as `reasoning_content`;
  `reasoning_effort: "none"` turns it off, `"minimal"`, `"low"` and
  `"medium"` select the template's efficient mode.
- Tool calls use the template's Qwen3-Coder XML format.
- Sampling defaults to temperature 1.0 and top-p 0.95, as NVIDIA recommends.
  For top-k sampling the GPU summarizes each row, so the host sorts a few
  candidates instead of the vocabulary; other settings sample the full row.
- NVIDIA's LiLiCorr drafter is a DFlash drafter, so it loads with
  `--speculative dflash2 --dflash-model`. Each round drafts 7 tokens and the
  trunk verifies them in one pass, up to where the chance of reaching a
  draft falls below 15 % (at least one draft): the drafter's lattice gives
  that chance, scaled by how the request's text has accepted its uncertain
  drafts so far.
  A verified row equals decoding its token alone, so greedy output with the
  drafter equals greedy output without it.
- A request decoding alone drafts. Concurrent requests decode together, one
  token each, in batches of up to eight, unless two or three of them emit
  tokens faster drafting one round each in turn: after 16 tokens of its
  answer, each request's own rounds measure its rate against the timed
  shared passes. Two or three requests writing code or JSON gain 39 % that
  way; prose stays in shared passes. Greedy output is the same either way.
- Beside decoding sessions, a prompt pass splits into up to four layer
  groups (one per 512 tokens) and the image encoder pauses about every
  250 ms, so the others keep decoding between them: they wait up to 0.6 s
  at a time instead of 2.1 s for a long prompt and 4.5 s for a 4K image,
  and the prompt takes 8 to 11 % longer, mostly their decode rounds. A
  request alone runs as in 0.2.2.
- Conversations continue from Gufo's RAM and disk cache: attention rows,
  Mamba states and the drafter's rings are restored instead of recomputed.

### Images

- With `--mmproj` the server takes PNG, JPEG and WebP images in user and tool
  messages (Chat Completions, Responses and Messages); `prompt` and `chat`
  put `--image` files at the start of the first user turn. Gufo doesn't
  look for this projector beside the model, so name it.
- Images are prepared as NVIDIA's processor prepares them: scaled with their
  aspect ratio kept to 1,024 to 13,312 patches of 16x16 pixels, and every
  2x2 patches become one token between `<img>` and `</img>`. An image costs
  256 to 3,328 tokens; a 1080p screenshot 2,040. `detail: "low"` caps an
  image at 256 tokens. Several images in one message are labeled
  `<image 1>`, `<image 2>`, … as the chat template labels them, so
  `add_vision_id` has no effect.
- The encoder (NVIDIA's C-RADIO v4-H and projector) runs on the GPU when
  prefill reaches an image, within 0.1 % of NVIDIA's float32 model.
  Checkpoints before an image also serve text prompts, and a conversation
  about an image continues from the cache without encoding it again.
- The projector takes 1.6 GiB of GPU memory and about 8 s of loading, most
  of it timing matrix-product algorithms for the image sizes.

## Known limits

- Images only: Gufo's text API takes no video, and NVIDIA released Bolt
  without an audio encoder (its projector holds only the vision model).
- 42 of Gufo's 53 functional API suites pass without a projector and 51 of
  63 with it (`image-count` and `image-detail` fail), with and without the
  drafter;
  [QUALITY.md](docs/models/nemotron-3.5-bolt/QUALITY.md) gives the reason for
  each of the others. Most come from the model or its template: earlier
  reasoning is dropped from the history unless the request sets
  `preserve_thinking`, the reasoning-effort hint moves to the last user turn,
  and at effort `high` the model reasons at length before a forced tool call.
- Beside a prompt, other sessions still pause about 0.6 s per layer group:
  Gufo splits a 2,048-token pass into four groups at most
  ([benchmarks](docs/models/nemotron-3.5-bolt/BENCHMARKS.md#concurrent-requests-in-023)).
- Concurrent requests do not verify their drafts in one shared pass, which
  would need Mamba kernels over several sessions' segments; drafting in turn
  pays off only for two or three requests with predictable text, such as
  code.

## Build

Compile the extension into a Gufo source build with extension API 0.3.11
or later (Gufo 0.35.0 or a later 0.3 release; `flake.nix` pins the revision
it was built and tested with):

```sh
cmake --preset release -DGUFO_EXTENSION_DIRS=/absolute/path/to/nemotron
cmake --build --preset release --parallel 4
build/release/gufo diagnose --section extensions
```

With Nix, `nix build` builds the Gufo revision pinned in `flake.nix` with this
extension.

## Tests

```sh
cmake --preset cpu-test -DGUFO_EXTENSION_DIRS=/absolute/path/to/nemotron
cmake --build --preset cpu-test --target nemotron_config_test \
  nemotron_probe_test nemotron_nvfp4_test nemotron_tokenizer_test \
  nemotron_chat_template_test nemotron_vision_test
GUFO_NEMOTRON_BOLT_GGUF=/models/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf \
  ctest --preset cpu-test -R '^nemotron\.' --output-on-failure
```

Tests labeled `external-model` read the released files and skip without
`GUFO_NEMOTRON_BOLT_GGUF`; the drafter and projector are found beside the
trunk by NVIDIA's file names. The golden fixtures in `tests/fixtures/` come
from the scripts in `tools/`, which run the model's Hugging Face tokenizer and
chat template, NVIDIA's image processor and its vision model (through
transformers). `nemotron_reference_probe` runs the scalar CPU reference over
a token sequence; [tools/llama_parity](tools/llama_parity/README.md) compares
its logits with llama.cpp's.

In a `gpu-test` build, `nemotron_kernel_ops_test`, `nemotron_gemv_ops_test`,
`nemotron_drafter_ops_test` and `nemotron_mmq_ops_test` check the HIP kernels
against CPU evaluations of the same formulas (label `gpu`).
`nemotron_kernel_bench` (built on request) times the trunk's products at the
model's shapes for one to eight tokens, on random weights;
`nemotron_runtime_probe --verify-sweep` times draft rounds by their length
and `--draft-stats` records the lattice's probabilities against the trunk's
acceptance.
`nemotron_runtime_test` (labels `external-model`, `slow`) loads the released
files and checks sessions: one-token decode against prefill, snapshots,
batched decoding and, with the drafter, draft-and-verify rounds against
greedy decoding. `nemotron_continuation_test` restores cache checkpoints into
other sessions and compares state, logits and greedy decoding byte for byte. `nemotron_runtime_probe` dumps the runtime's logits for the
same comparison with llama.cpp; the prompts are in
[tools/llama_parity/prompts](tools/llama_parity/prompts).

For images, `nemotron_vision_test` checks the patch grids, the preprocessed
pixels and the prompt expansion (CPU), `nemotron_vision_ops_test` the vision
kernels, and `nemotron_vision_encoder_test` (label `external-model`) the
encoder on the projector found beside the trunk against the reference
model's outputs. `nemotron_vision_probe` times preprocessing and encoding,
and [tools/llama_parity/vision_parity.py](tools/llama_parity/vision_parity.py)
compares image answers with llama.cpp's server.

## Supported Gufo revisions

| Extension | Gufo | Extension API |
| --- | --- | --- |
| 0.4.3 | `06aea4c2` (0.41.0) | 0.3.76 |
| 0.4.2 | `684b716a` (0.37.0) | 0.3.47 |
| 0.4.1 | `4a7d8c6d` (0.36.0) | 0.3.42 |
| 0.4.0 | `0260e116` (0.35.0) | 0.3.20 |
| 0.3.2 | `2845939b` (0.34.0) | 0.3.2 |
| 0.3.1 | `2845939b` (0.34.0) | 0.3.2 |
| 0.3.0 | `2845939b` (0.34.0) | 0.3.2 |
| 0.2.3 | `0e2de43e` | 0.2.25 |
| 0.2.2 | `0e2de43e` | 0.2.25 |
| 0.2.1 | `0e2de43e` | 0.2.25 |
| 0.2.0 | `5f9612c3` | 0.2.16 |
| 0.1.0 | `5f9612c3` | 0.2.16 |

## Release history

- 0.4.3 (2026-12-09): `flake.nix` pins Gufo 0.41.0 (`06aea4c2`). The
  extension's code is unchanged. On 0.41.0 the tests and the same 44
  functional suites pass with the drafter, and the registry's 0.4.0 runs as
  a module installed by name
  ([quality](docs/models/nemotron-3.5-bolt/QUALITY.md#functional-api-suites)).
- 0.4.2 (2026-11-26): `flake.nix` pins Gufo 0.37.0 (`684b716a`). The
  extension's code is unchanged and still builds against Gufo 0.35.0 and
  0.36.0. On 0.37.0 the tests pass, and so does `cache-concurrency` again,
  whose 0.37.0 version labels its system prompts
  ([quality](docs/models/nemotron-3.5-bolt/QUALITY.md#functional-api-suites)).
- 0.4.1 (2026-11-24): `flake.nix` pins Gufo 0.36.0 (`4a7d8c6d`). The
  extension's code is unchanged and still builds against Gufo 0.35.0. On
  0.36.0 the tests pass, and the functional suites as on 0.35.0 except three
  that 0.36.0 changed ([quality](docs/models/nemotron-3.5-bolt/QUALITY.md#functional-api-suites)).
- 0.4.0 (2026-11-18): builds against Gufo 0.35.0 (`0260e116`) and needs
  extension API 0.3.11; Gufo 0.34.0 no longer accepts it. Without thinking
  the prompt ends in `<think></think>`; Gufo now drops the whitespace the
  model writes after it, as after a `</think>` the model wrote, so the
  extension no longer trims it from the answer itself. Answers and tool
  calls are unchanged, and so are throughput and pauses with concurrent
  requests
  ([benchmarks](docs/models/nemotron-3.5-bolt/BENCHMARKS.md#gufo-0350)).
  `gufo model install nemotron-3.5-bolt` installs the tested weights.
- 0.3.2 (2026-11-17): expert routing stays in range when a token's router
  logits are NaN. Such a row used to select an expert id past the expert
  table, which the expert products then read and the prompt's route kernels
  wrote out of bounds; it now selects expert 0 with NaN weights. Rows with
  finite logits route as before. No NaN row has been observed with this
  extension; the change keeps one from turning into a memory fault.
- 0.3.1 (2026-11-16): license notices only. The chat template's text is
  credited to NVIDIA's template (OpenMDW-1.1) and its tool-call instructions
  to Qwen3-Coder's (Apache-2.0), and every adapted file names its source;
  code and behavior are unchanged.
- 0.3.0 (2026-11-13): builds against Gufo 0.34.0 (`2845939b`) with
  extension API 0.3; Gufo releases with API 0.2 (0.33 and earlier) no longer
  accept it. The extension's code is unchanged; on Gufo 0.34.0 prompts run
  2 to 3 % faster than with 0.2.3 and decoding 0.5 % faster.
- 0.2.3 (2026-11-11): prompt passes beside decoding sessions split into
  layer groups, and image encoding pauses for them, so other sessions wait
  at most about 0.6 s at a time instead of 2.1 s (long prompts) and 4.5 s
  (4K images); results stay bit-identical. Two or three concurrent
  requests draft one round each in turn when that emits tokens faster than
  a shared pass: 39 % more tokens per second together for code and JSON,
  16 % for code beside prose, unchanged for prose and four requests. A
  request alone prefills and decodes as before.
- 0.2.2 (2026-11-11): draft verification and batched decoding run the
  IQ2_XXS experts on BF16 activations without staging, the routed ones once
  per expert for all tokens of a block that chose it; results stay
  bit-identical to one-token decoding (LiLiCorr decoding 6 to 7 % faster,
  greedy and sampled; autoregressive decoding unchanged). Rounds verify only
  the drafts likely enough to be accepted: 3 to 16 % faster on prose,
  explanations and JSON, greedy and sampled, 2 % slower on code, whose
  rounds keep 6 of 7 drafts anyway.
- 0.2.1 (2026-11-10): builds against Gufo `0e2de43e`, whose cache retention
  lets the full functional run pass `sampling-defaults` and `cache-edits`.
  Gufo now ignores `--draft-tokens` and `--draft-policy`; each round drafts
  7 tokens.
- 0.2.0 (2026-11-10): image input through NVIDIA's vision projector
  (`--mmproj`) in `serve`, `prompt` and `chat`.
- 0.1.0 (2026-11-09): Nemotron 3.5 Bolt 74B-A9B with the ROCm runtime,
  LiLiCorr drafting, batched decoding and continuation through Gufo's cache.

## License

MIT, see [LICENSE](LICENSE). The quantized matrix kernels are adapted from
llama.cpp, DS4 and Gufo, the continuation adapter from the LFM3 extension,
all MIT; the vision encoder follows NVIDIA's model code (Apache-2.0) and its
image resizing PyTorch's (BSD-3-Clause); the chat template's text comes
from NVIDIA's template (OpenMDW-1.1) and its tool-call instructions from
Qwen3-Coder's (Apache-2.0). See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

This is an independent community project, not affiliated with or endorsed
by NVIDIA or AMD. Model, product and company names belong to their owners
and only identify the models and hardware the extension supports.

Maintainer: [@mduka](https://github.com/mduka).
