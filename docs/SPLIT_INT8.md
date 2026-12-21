# Experimental split INT8 refinement

This optional research path is available on main. The default remains
progressive INT5 with three one-bit residual refinements. FP16 split low-bit
variants support ordinary TP1/TP2; direct INT8 also has an experimental BF16
TP1 path. BF16 split low digits and speculative BF16 direct INT8 are unsupported.
See [the serving guide](PLUGIN.md) and [development benchmarks](DEVELOPMENT.md).

This opt-in Native head replaces the independent
INT5 plus three fitted sign planes with one uniform 8-bit code and two packed
digits. With high bits B=5 and low bits L=3, define F=2^L and O=floor(F/2).
For each 128 consecutive channels, store a FP16 coarse scale S; the fine step
is S/F (exact power-of-two rescaling in FP32/FP64).

    c = clamp(round(w/(S/F)) + O, -128, 127)
    hi = c >> L
    lo = c & (F-1)
    w8 = hi*S + (lo-O)*(S/F)

This is an 8-bit code with a centered low digit (shifted zero point), not
independent fitting or a standard symmetric INT8 zero point. Centering avoids
a one-sided truncation bias in the coarse projection. The coarse Humming
projection stores only the signed high digit, while the low digit uses exactly
L bits per weight in a separate contiguous bitstream. Scales are duplicated
because Humming transforms its weight layout. No dense INT8 copy is retained.
The original FP16 head is always retained.

With B=8, L=0 the offset is zero (`floor(F/2)=0`) and this is symmetric
signed INT8 with FP16 group scale. No low digit stream, correction scale copy,
or refinement metadata is retained. Initial bounds already use the full INT8
residual, and the initial list is the terminal list. No center-bound writes
or second list-count initialization are needed. The seed and final qualified
FP16 recomputations, validation, capacity selection and fallback remain.

1. Run Humming Native INT-B full-vocabulary projection.
2. Select the 32 coarse top candidates (existing configurable seed count);
   perform the original qualified FP16 seed GEMM. Compute the cutoff from
   the kth seed **lower** bound, not from an approximate or unqualified logit.
3. Keep every non-seed with upper bound >= cutoff, including ties.
4. Decode only those survivors' low digits; use both outward-directed
   products and reductions to add the low correction. Intersect the old and
   new intervals and compact remaining candidates in one kernel launch.
5. Reuse the original candidate union, qualified native final FP16 GEMM,
   sampling certificate, conditional CUDA graph and fallback. Never truncate
   an overflowing list. Dynamic top-k > seed count uses the existing full
   initial lower-bound cutoff route.

Metadata covers both exact decoded high weights and their FP16-rounded
representations, at each stage, using the same outward norm helpers and
weighted Cauchy–Schwarz bounds as the progressive implementation. The
low residual is constructed from the actual packed digits and stored scale.
The original arithmetic and native qualification assumptions still apply;
this is not a new proof of unconditional FP16 or sampler bit equality.

## Screening/refinement launch modes

| Mode | Initial screening | Low digit refinement | Scheduling |
| --- | --- | --- | --- |
| progressive (default, no split options) | separate | 1-bit x3 in original fused residual kernel | original |
| int8_direct (`high_bits=8`) | full INT8 | none | direct to final FP16 rescore |
| split | separate | one low-digit kernel | initial survivor list |
| fused | fused in one kernel | same kernel | fixed vocabulary tiles |
| persistent | fused in one kernel | same kernel | CTA tickets per batch row |

Fused and persistent retain the existing final validation, union packing,
qualified native rescore, sampler, and fail-closed fallback. Each initial
vocabulary tile writes final bounds once; no intermediate candidate list or
intermediate bound reload is needed. The persistent ticket counter is reset
on every graph replay. A CTA never waits for another CTA: each ticket is
unique, and its work ends after the final vocabulary tile. All three split
strategies use the same quantized weight representation and error bounds.
Changing the tile may change the floating-point reduction tree; correctness
means retaining all true top-k ties, not necessarily identical conservative
candidate lists. Runtime top-k greater than the seed count runs the original
full-initial-lower-bound cutoff plus separate refinement in a flat conditional
graph node. This is slower but preserves the exact fallback contract.

To serve the fused path:

```bash
USE_LIGHTHEAD=1 LIGHTHEAD_SPLIT_INT8_HIGH_BITS=5 \
LIGHTHEAD_SPLIT_INT8_MODE=fused LIGHTHEAD_SPLIT_INT8_TILE=32 \
vllm serve JunHowie/Qwen3-8B-GPTQ-Int4 --dtype half --tensor-parallel-size 1 --max-num-seqs 16
```

High bits 8 is only valid with split mode/default tile and selects
`int8_direct`. To serve direct INT8 set `LIGHTHEAD_SPLIT_INT8_HIGH_BITS=8`
without mode/tile overrides. Mode accepts `split` (default), `fused`, `persistent`; tile accepts
16, 32, 64, 128 for the last two modes. The checkpoint, bit split, mode
and tile enter the runtime variant/fingerprint. The auxiliary weights are
unchanged across modes for the same high bits.

## One-command comparison

```bash
CUDA_VISIBLE_DEVICES=0 VLLM_ENABLE_V1_MULTIPROCESSING=0 \
python3 scripts/benchmark_refinement.py \
  --model JunHowie/Qwen3-8B-GPTQ-Int4 --assume-rn \
  --batch-sizes 1 2 4 8 16 32 64 \
  --high-bits 5 6 --modes split fused persistent --tiles 32 \
  --out runs/refinement_matrix
```

The default matrix now uses one stock repeat and one speed repeat,
progressive plus high bits 5, 6, 7, 8 (non-fused); four measured waves
within each repeat are retained. Override `--speed-repeats` and
`--stock-repeats` for more observations, or use `--waves 2` for a shorter run.
Fusion/persistent sweeps remain available explicitly via `--modes`.
The default uses fixed output lengths to isolate exact decode M (use
`--staggered` for the dynamic M workload). Each arm saves its own native
reference and throughput runs. The controller pins the checkpoint once,
checks workload equality and token IDs across arms, and writes
`comparison.csv` (mean/median throughput, gain versus progressive, token
agreement, fast coverage, fallback rate, mean packed union) and
`matrix.json` (per-arm return codes; failed or mismatched arms are not hidden).
It exits nonzero if any arm fails or mismatches. Add `--audit` for a separate
same-state audit of every completed arm (full Head audit on TP1; TP2
uses the existing native/shadow sampler audit). For faster first tests use
`--batch-sizes 1 8 16 --high-bits 5 --speed-repeats 1 --waves 2`.
For the full sweep, use `--high-bits 3 4 5 6 7 8 --modes split fused persistent --tiles 16 32 64 128`.
The full sweep can be expensive since each arm initializes independent engines.

## Qwen3.5-9B W4A16 and TP=2

The experiment supports the reviewed Qwen3.5 dense text projection
(`Qwen3_5ForConditionalGeneration` wrapping the exact text CausalLM, or
the standalone text CausalLM when registered), including the NVIDIA-specific
implementation in `vllm.models.qwen3_5.nvidia.model` shipped in vLLM 0.34.0.
Only the exact reviewed outer and inner classes are accepted, and the loaded
head layout and native projection comparisons remain required. Its hybrid model state must
inherit the standard projection method. The hybrid cache/postprocess and
attention kernels are unchanged. Checkpoint preflight resolves the nested text
config and floating head/final norm; quantized LM head checkpoints are rejected.
The Gemma-style effective final norm (1 + checkpoint scale) is used only for
channel ranking/diagonal selection. The weighted bounds use real head weights
and inputs. Image/video workflows and speculative Qwen3.5 are not validated.

Example checkpoint: [InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128](https://huggingface.co/InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128)
(model card describes unquantized head and mixed-precision W4A16 decoder;
the existing FP16 path explicitly requests half).

```bash
MODEL=InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128
CUDA_VISIBLE_DEVICES=0 VLLM_ENABLE_V1_MULTIPROCESSING=0 \
python3 scripts/benchmark_refinement.py --model "$MODEL" --tp 1 --assume-rn \
  --batch-sizes 1 2 4 8 16 --high-bits 5 6 7 8 --waves 2 \
  --out runs/qwen35_tp1

# Two visible GPUs on a runtime requiring multiprocessing (throughput-only).
env -u VLLM_ENABLE_V1_MULTIPROCESSING CUDA_VISIBLE_DEVICES=0,1 \
python3 scripts/benchmark_refinement.py --model "$MODEL" --tp 2 --assume-rn --allow-multiprocessing \
  --batch-sizes 1 2 4 8 16 --high-bits 5 6 7 8 --waves 2 \
  --out runs/qwen35_tp2
```

The TP2 variants screen vocabulary shards independently using local FP16
seed cutoffs and local native FP16 rescoring. The existing qualified compact
collective and sampler/fallback remain unchanged. A local top-k superset of
each shard contains every global top-k candidate; global sampling stays on
the original path. Packet capacity and wire size do not automatically shrink
with local candidates. `--tp2-capacity-policy adaptive` is optional, default
reference. Start from the same capacity policy for every arm; compare TP1
against its own progressive/stock and TP2 against its own progressive/stock.
The matrix checks the runtime variant on both TP ranks. Mean packed union is
per rank per attempted replay, not a per-row count nor actual wire bytes.
TP2 uses private scratch by default, TP1 shared. GPU verification is needed
for each checkpoint, variant and TP size.

## Untimed per-stage candidate analysis

Capture actual decode hidden states once using the stock model, then reuse
the same rows for all variants (no model forward or generation in analysis).
Files contain only ordinary decode rows, not prefill, with one bank per TP
rank. The manifest reports whether rank tensors are bit-identical.

```bash
CUDA_VISIBLE_DEVICES=0 VLLM_ENABLE_V1_MULTIPROCESSING=0 \
python3 scripts/capture_refinement_hidden.py --model "$MODEL" --tp 1 \
  --rows 512 --out runs/qwen35_hidden_tp1

CUDA_VISIBLE_DEVICES=0 python3 scripts/benchmark_refinement_counts.py \
  --model "$MODEL" --assume-rn --hidden-states runs/qwen35_hidden_tp1 \
  --batch-sizes 1 2 4 8 16 32 64 --high-bits 5 6 7 8 \
  --out runs/qwen35_counts_tp1.csv
```

For TP2, capture with both GPUs and `--tp 2` (unset the TP1
multiprocessing override), then use `--shards 2 --hidden-states CAPTURE_DIR`
in the candidate analysis with ONLY one visible GPU. Each local shard is
processed sequentially with its corresponding actual hidden states. No
NCCL or full-model timing is measured in this local analysis. A single tensor
file (e.g. rank0.pt) can also be reused across all shards deliberately.

The summary CSV is stage-by-stage: full vocab, initial screening, then each
actual residual stage (three for legacy, one for split, zero for direct).
It includes mean/median/P95/max total and mean nonseed candidates, percentage
retained/pruned and unique batch union. `*.rows.csv` records each sample and
row before/after every stage; seeds always count as retained. Union counts
are local unique rows across the batch and are not final FP16 capacity.
All snapshots and stage audits are outside any timing. This analysis uses
F.linear for the seed/reference, not the production-qualified Lt descriptor.
Use the E2E benchmark for actual TP speed/equality. Omitting
`--hidden-states` gives a clearly marked synthetic-input test.

## Candidate pipeline microbenchmark

```bash
CUDA_VISIBLE_DEVICES=0 python3 scripts/benchmark_refinement_head.py \
  --model JunHowie/Qwen3-8B-GPTQ-Int4 --assume-rn \
  --batch-sizes 1 2 4 8 16 --high-bits 5 6 7 8 --modes split fused persistent --tiles 16 32 64 \
  --out runs/refinement_head.csv
```

This CUDA-event microbenchmark loads actual LM head weights and times a
captured candidate graph (Humming + seed FP16 GEMM + screening/refinement,
excluding final rescore/sampling). Same quantized payload is reused across
launch modes, and the same bank of input states is used across every arm.
Initial/final non-seed candidate counts, interval checks, list consistency,
and top-k containment are recorded outside the timed graph. Hidden states
are synthetic RMSNorm-scaled Gaussian by default; pass
`--hidden-states captured.pt` for a saved tensor [rows, hidden], with at
least samples*max(batch_sizes) rows. The seed GEMM uses F.linear here rather
than the serving-qualified Lt descriptors; do not treat the timings as full
production Head latency.

```bash
python -m pytest -q tests/test_split_variant.py tests/test_split_int8.py tests/test_qwen35_refinement_contract.py
```

CUDA tests cover all three launch modes, replay, zero-input ties,
pruned bounds, and mixed-size runtime K across replays (conditional graph
bindings required for the conditional capture test). No measured speedup or
universal exactness claim is made before real GPU tests.

## Run comparison (manual legacy split)

Choose 3, 4, 5, 6, 7, or 8 high bits; total width stays 8. Unset
LIGHTHEAD_SPLIT_INT8_HIGH_BITS to use baseline. The additional backend is
limited to TP1/TP2 FP16. The existing CUDA graph and capacity machinery is reused.
A new variant/fingerprint gets separate qualification cache entries.

```bash
export CUDA_VISIBLE_DEVICES=0
export VLLM_ENABLE_V1_MULTIPROCESSING=0

python3 scripts/benchmark_speed.py \
  --model JunHowie/Qwen3-8B-GPTQ-Int4 --assume-rn --tp 1 \
  --batch-sizes 1 2 4 8 16 --max-model-len 1024 \
  --waves 4 --output-len 512 --stock-repeats 1 --speed-repeats 1 \
  --require-match --out runs/progressive

for B in 4 5 6 7 8; do
  python3 scripts/benchmark_speed.py \
    --model JunHowie/Qwen3-8B-GPTQ-Int4 --assume-rn --tp 1 \
    --batch-sizes 1 2 4 8 16 --max-model-len 1024 \
    --waves 4 --output-len 512 --stock-repeats 1 --speed-repeats 1 \
    --split-int8-high-bits "$B" --require-match --out "runs/split_${B}"
done

python3 scripts/verify_same_state.py --from-run runs/split_5 \
  --out runs/split_5_audit --assume-rn --audit-head
```

The benchmark worker explicitly propagates the CLI setting into its sanitized
environment; the saved workload settings preserve the variant for same-state
replay. Inspect summary.csv and startup.json for selected shapes, speed,
agreement, and fast-path coverage. A match obtained by all-stock fallback
is not evidence of acceleration. Compare absolute throughput against the
progressive arm, not just gains versus each stock run.

GPU smoke test: `python -m pytest -q tests/test_split_int8.py`.
It checks both candidate APIs, stages, ties in containment checks, and CUDA graph
replay on new inputs; synthetic tests do not qualify native descriptors.
The full same-state audit above is needed on realistic hidden states.

## Expected trade-off, not measurements

Fewer serial residual bounds and branches; greater low-bit traffic because
every initial survivor reads all L bits. The current three sign planes are
already fused into one kernel, so any speedup comes from less per-candidate
work and better final quantization, not eliminating three kernel launches.
Centered splitting replaces the old individually optimized base scales;
initial candidate counts and final capacity overflow may worsen. Compare
initial and final candidate counts, fallback rates, actual throughput and
additional memory across configurations. No performance or GPU correctness
claim is made before running these tests.
