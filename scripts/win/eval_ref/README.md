# eval_ref — the cached llama.cpp CPU reference for the real-text eval gate

WP21, 2026-12-10. The permanent reference the eval gate (`scripts/win/eval_gate.ps1`) compares the
engine against, cached here (repo, commit-safe) so the gate never needs a llama.cpp CPU inference
run (RAM: the engine and a CPU inference must never share the 32 GB box).

## What is here

| dir | files | what |
|---|---|---|
| `prompts/` | `<name>.bin` + `<name>.ids` ×21 | the WP18 prompt set: `.bin` = ref-format prompt file (nl u32, "tokens", nd u32=1, ne i64, ne×f32 ids), `.ids` = the same ids csv. Tokenized by `wp18_refllama tok` (llama.cpp 3cf0325, `tokenizer.ggml.pre` overridden `qwen4`→`qwen35`, no special tokens). |
| `no_roundtrip.txt` | | prompts whose ids are synthetic (not a tokenization of text): the tokenizer round-trip exempts them. |
| `ref/` | `<name>.lgr` ×21 | teacher-forced top-64+LSE dumps (LGR1) of the reference's OWN greedy continuation — the trajectory every config is measured along. fp32 CPU, one prompt per fresh context. |
| `ref/` | `<name>.greedy` ×21 | the reference's greedy continuation ids (one per line; stops at EOG or 64 tokens). |
| `ref/` | `<name>.text` ×21 | `<name>.greedy` detokenized by the reference tool. |
| `cont/` | `<name>.txt` ×21 | the continuation ids (one per line) — byte-identical copies of `ref/<name>.greedy`, the form `wp18_drv`/`fnx_run logits` consume. |
| `prompt_manifest.txt` | | WP18's prompt manifest (`name prompt.bin` lines; the paths it lists are the original WP18 run's — informational), prompt order canonical. The gate generates its own manifest pointing here. |
| `MANIFEST.txt` | | sha256 of every file here; `eval_gate.ps1` verifies it before a run. |

## Provenance

- Model: `C:\git\PolyStrata-data\models\qwen4-35B-A3B-UD-Q2_K_XL\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf`
  — but the pinned llama.cpp cannot read that fused file as-is (it does not know the fused
  `attn_qkv_gate`/`ssm_beta_alpha`/`hc_*_down_inject` tensors), so the reference ran on WP18's
  converter output (`scripts\win\wp18_gguf_split.py`: the fused tensors split per the engine's own
  map, MTP layer dropped, streamed, originals read-only). The tokenizer metadata is untouched by
  the conversion, so the vocabulary is the original's. **WP24 moved that split file out of the
  volatile %TEMP% to a durable home beside the original model:**
  `C:\git\PolyStrata-data\models\qwen4-35B-A3B-UD-Q2_K_XL-split-llamacpp\Qwen4-35B-A3B-UD-Q2_K_XL-wp18split.gguf`
  (27,195,010,304 bytes; the old WP21 %TEMP% copy was already gone). `eval_gate.ps1` /
  `bench_text.ps1` resolve it EVAL_TOK_MODEL → the durable path → the two legacy %TEMP% paths
  (WP18's, WP21's — kept only as fallbacks; regenerate with the converter if it is ever missing).
  The engine side of the gate reads the ORIGINAL file (the engine splits the fused tensors itself
  at load).
- Reference: llama.cpp pinned `3cf0325` (`third_party/llama.cpp`, "CUDA: enable sparse fa for
  qwen4 (#28770)"), CPU backend, fp32 accumulation, built by `scripts/win/wp18_build_refllama.ps1`
  (out-of-source; the checkout stays read-only).
- The GGUF declares `tokenizer.ggml.pre = "qwen4"`, unknown to the pinned llama.cpp; the loader's
  `kv_overrides` map it to `qwen35` (the repo's own mapping — `engine-q35/qwen4_vocab_gguf.py`).
  `eval_tok` uses the identical override, so its ids/pieces are the reference's by construction.
- Original run: WP18, `C:\git\ai\orchestration\logs\wp18-run\{ref,cont,prompts}` (the trail; this
  cache is the copy the gate uses). WP18's report: `orchestration\reports\WP18.md`.
- The reference greedy continuations are the CORRECT outputs (WP18 verified: right math solution,
  right French translation, right Python function). The engine collapsed on these same prompts
  (~23% teacher-forced top-1) — that collapse is what the gate exists to catch.
- `warmup_degen` is WP17's degenerate serve warm-up (the synthetic ids 100,200,300), kept in the
  prompt set as a degenerate-input case. Its ids are not a tokenization of any text, so it is
  listed in `no_roundtrip.txt`: the tokenizer's round-trip check exempts it (everything else in
  prompts/ must round-trip exactly — WP21 verified all 20 text prompts do).

## Regenerating

Only if the model or the prompt set changes (needs the GPU box free and NO engine loaded — a llama.cpp
CPU inference must not run concurrently with the engine). The split GGUF itself is durable now
(WP24, path above) — it only needs regenerating if the ORIGINAL model changes:

```powershell
python scripts\win\wp18_gguf_split.py C:\git\PolyStrata-data\models\qwen4-35B-A3B-UD-Q2_K_XL\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf C:\git\PolyStrata-data\models\qwen4-35B-A3B-UD-Q2_K_XL-split-llamacpp\Qwen4-35B-A3B-UD-Q2_K_XL-wp18split.gguf
pwsh scripts\win\wp18_build_refllama.ps1          # once per reboot (%TEMP% is volatile)
$tok = "$env:TEMP\opencode\wp18\refllama-build\wp18_refllama.exe"   # (find it in the build tree)
pwsh scripts\win\eval_gate.ps1 -Mode ref          # tok -> run (greedy + .lgr) -> copy into eval_ref\
```

`-Mode ref` (if absent) shells out to `wp18_refllama tok/run` and rewrites this directory + MANIFEST.
After regenerating, re-run `eval_gate.ps1 -Mode verify` (tokenizer round-trip against the new cache).