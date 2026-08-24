# Tensor and Expert Parallelism for d-inference

**Status:** Accepted (Stage 0) — GO, with the communication-cost condition in
[Decision gate](#decision-gate) binding on Stage 4.

## Context

Darkbloom serves inference on Apple Silicon providers through the existing
ContinuousBatchingV2 engine. Every model must fit one provider's unified memory.
That caps the catalog at what a single supported machine can hold.

This ADR pins the fact base for adding **TP2 + EP2** — two-way tensor
parallelism across attention and two-way expert parallelism across the MoE
layers — so a model larger than one node can be served by a pair of them.

The goal is the capability. Stage 0 exists to establish that the capability is
worth having, that the transport can carry it, and that the seams it will touch
are known — before any production code is written.

### Note on the previous revision

An earlier revision of this ADR pinned the production target's layer count at
24, asserted that the target "fails single-node admission on the reviewed 32 GB
provider class", and left every viability calculation as an unevaluated formula.
All three were wrong or unfinished:

- 24 layers is the **gpt-oss-20b** geometry, not the target's (see
  [Production target](#production-target-0b)).
- No "32 GB provider class" is defined anywhere in this repository. Admission is
  now derived per memory tier from the provider's real policy.
- `T_comm`, `T_predicted` and the throughput ceilings are now computed, and the
  result materially changes the design (see
  [Communication cost](#communication-cost-0c)).

The benchmark harness backing the old numbers also allocated float32 tensors
while reporting `"dtype": "bfloat16"`, and sized every activation by an
arbitrary row multiplier — measuring ~94 MB transfers where a decode step moves
~92 KB. Both are corrected; the stale `collective_latency_ring.json` is deleted
rather than kept, because a report whose labels contradict its contents is worse
than no report. It remains recoverable at commit `e7d8d920`.

## Baseline (0.A)

Recorded from this checkout, 2026-08-24. Submodule SHAs re-derived with
`git ls-tree 080d7e66 libs/` (the pre-TP/EP parent commit).

| Field | Value |
| --- | --- |
| Repository | `darkbloom/d-inference` |
| Top-level git SHA | `080d7e66782b28ab038f34dfb5ce23469f19642b` |
| Branch | `master` |
| Provider build/version | `0.8.10` (`ProviderCore.version`, `ProviderCore.swift:243`) |
| Protocol version | Negotiated at registration; `prefixCacheProtocol` 2 current (`CoordinatorClient+Registration.swift`, `coordinator/registry/cache_receipts_v2.go`) |
| macOS | 26.5.2 (build 25F84) |
| Apple hardware | MacBook Pro, Mac17,7, Apple M5 Max, 18 cores |
| Unified memory | 128 GB (137,438,953,472 bytes) |
| `libs/mlx` | `0a725e3000edabc4911cde345270ca950bfa152f` (`darkbloom-base`; hosts the JACCL backend) |
| `libs/mlx-swift` | `606d28cfa8c1d66b2975d3162a4aac9756835c5f` |
| `libs/mlx-swift-lm` | `ab73a827c9dde6f8802507003aa0be71605aab8e` |
| `libs/mlx-swift/Source/Cmlx/mlx-c` | `60df937489cc5840fae94ef4929bf5cd3c4bec95` |
| Network topology | JACCL after qualification (requires fully connected Thunderbolt, `libs/mlx/docs/src/usage/distributed.rst`); reference ring backend for deterministic CI |
| Memory policy | `UnifiedMemoryCap.hardCapBytes()` = `min(0.90 × physical, physical − 2 GiB)`; activation reserve 5.5 GiB; load headroom = activation reserve + 1 GiB minimum KV (`UnifiedMemoryCap.swift:136`) |

## Control model (0.B)

`gpt-oss-20b` is a **correctness oracle only**. It fits a single supported node,
so it is never the memory justification for distributed serving.

| Field | Value |
| --- | --- |
| Model ID | `gpt-oss-20b` (`mlx-community/gpt-oss-20b-MXFP4-Q8`, `e2e/testbed/config.go`) |
| Manifest | `ca1fe4e9c149…`, aggregate SHA-256 `61bfc04e4016…` |
| On-disk bytes | 12,104,215,835 (`total_size_bytes`, 10 files) |
| Quantization | MXFP4 experts; affine 8-bit embeddings, attention projections, router, `lm_head` |
| Layers / experts / top-k | 24 / 32 / 4 |
| Heads (Q/KV) / head dim | 64 / 8 / 64 |
| Hidden / intermediate / vocab | 2880 / 2880 / 201088 |
| Registry `min_ram_gb` | 24 |
| Single-node admission | ADMITS (needs 17.6 GiB against a 21.6 GiB cap on a 24 GB host) |

The derived weight footprint for this geometry is **11.9 GB** against a measured
12.10 GB manifest — a 1.7% gap, accounted for by tokenizer, config and index
files. That agreement is what validates the footprint model used for the target
below.

## Production target (0.B)

Pinned: **`gpt-oss-120b`**.

| Field | Value | Source |
| --- | --- | --- |
| Layers | **36** | `GPTOSSConfiguration` default (`GPTOSS.swift:19`) and mlx-lm `ModelArgs` default — two independent implementations |
| Experts / top-k | **128** / 4 | same |
| Heads (Q/KV) / head dim | 64 / 8 / 64 | same |
| Hidden / intermediate / vocab | 2880 / 2880 / 201088 | same |
| Derived parameters | **116.79 B** | `benchmarks/python/memory_footprint.py` |
| Derived weight bytes | **58.7 GiB (63.0 GB)** | experts @ MXFP4 4.25 bit, remainder @ int8 |
| Active parameters / token | **5.13 B** | top-4 of 128 experts + attention + router + `lm_head` |
| Quantization | MXFP4 (staged build confirmation pending) | — |
| Staged build hash | PENDING — record at canary | — |

The 116.79 B derived parameter count matches the published ~116.8 B for
gpt-oss-120b. A 24-layer variant would derive ~78 B and could not. This is the
cross-check that settles the layer count.

Note that the mlx-swift-lm and mlx-lm **defaults are the 120b geometry** — the
20b values arrive from its `config.json`. The previous revision inverted this.

No production code may hardcode these dimensions; all local head and expert
counts derive from the loaded configuration.

### Single-node admission by memory tier

Weights 58.7 GiB, plus the 6.5 GiB load headroom every rank pays regardless of
sharding. Under TP2 + EP2 the weights halve; the headroom does not.

| Host | Cap (GiB) | Single node | TP2 + EP2 pair |
| --- | --- | --- | --- |
| 16 GB | 14.0 | fails | fails |
| 24 GB | 21.6 | fails | fails |
| 32 GB | 28.8 | fails | fails |
| 36 GB | 32.4 | fails | fails |
| **48 GB** | 43.2 | **fails** | **FITS** |
| **64 GB** | 57.6 | **fails** | **FITS** |
| 96 GB | 86.4 | FITS | FITS |
| 128 GB | 115.2 | FITS | FITS |

This is the honest justification, and it is narrower than the previous revision
claimed. TP2 + EP2 **unlocks `gpt-oss-120b` on 48 GB and 64 GB provider pairs,
which cannot serve it alone.** At 96 GB and above a single node already admits
it, so distribution buys throughput headroom there, not capability.

The 128 GB review host therefore admits the target single-node. That is a
convenience — it means the single-node parity oracle every later stage compares
against can run on this machine — not a contradiction.

## Communication cost (0.C)

Harness: `libs/mlx/benchmarks/python/collective_latency_bench.py`, run under
`mlx.launch` with a two-rank hostfile. Both ranks write a report; directed
transfers are read from the **receiving** rank, which is the side that waits.

```bash
mlx.launch --hostfile hosts.json -- \
    python3 collective_latency_bench.py --report collective_latency.json \
        --backend ring --loopback
```

Measured on this M5 Max / 128 GB host, ring backend, **both ranks on one
machine**, MLX 0.31.2. Activations are bf16 at true decode shapes.

| B | attention all-reduce | expert all-reduce | route indices | route weights | token | step control |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.198 / 0.235 | 0.191 / 0.243 | 0.061 / 0.095 | 0.083 / 0.111 | 0.074 / 0.104 | 0.078 / 0.110 |
| 4 | 0.198 / 0.267 | 0.188 / 0.248 | 0.072 / 0.112 | 0.071 / 0.106 | 0.066 / 0.103 | 0.079 / 0.108 |
| 8 | 0.200 / 0.249 | 0.196 / 0.266 | 0.079 / 0.116 | 0.074 / 0.120 | 0.078 / 0.111 | 0.078 / 0.108 |
| 16 | 0.224 / 0.284 | 0.228 / 0.278 | 0.071 / 0.101 | 0.072 / 0.114 | 0.073 / 0.106 | 0.065 / 0.096 |

p50 / p95 milliseconds. At B=16 an attention all-reduce moves 92,160 bytes.

**Latency is flat in payload size across the whole decode range.** A 16× batch
increase moves 16× the bytes for +13% latency. These transfers are far below the
transport's bandwidth knee: what is being paid is per-operation fixed overhead,
about **0.132 ms per collective**.

### Derived throughput

`collectives_per_decode_step = 3 × 36 + 1 = 109` under the plan's assumed
schedule. The implemented schedule issues four per layer, because the route plan
is two tensors (indices and weights): **146**.

```text
T_comm(B)   = layers × (attn_ar + expert_ar + route_idx + route_wt) + token + step_control
T_predicted = per_rank_compute(B) + T_comm(B)
```

`per_rank_compute` is derived from the repository's own calibrated bandwidth
model (`registry/throughput_anomaly.go`): decode reads each active weight once
per token, at `DefaultDecodeEfficiency` 0.80 of the chip's peak bandwidth. Under
TP2 + EP2 each rank reads ~1.77 GB/token of the 3.55 GB total — **3.70 ms** on
an M5 Max (600 GB/s).

| B | T_comm (ms) | compute (ms) | T_predicted (ms) | predicted tok/s | comm-only ceiling |
| --- | --- | --- | --- | --- | --- |
| 1 | 19.34 | 3.70 | 23.04 | 43.4 | 51.7 |
| 4 | 19.20 | 3.70 | 22.90 | 174.7 | 208.3 |
| 8 | 19.90 | 3.70 | 23.60 | 339.0 | 402.0 |
| 16 | 21.56 | 3.70 | 25.26 | 633.5 | 742.1 |

These are **predictions, not measurements**: compute is modelled, not observed,
and the transport figures are a loopback floor.

### The finding

At B=1, **84% of a decode step is coordination** — 19.34 ms of collectives
against 3.70 ms of compute — and that is with both ranks on one machine and no
network at all. Single-stream decode is capped near **43 tok/s** before any real
link cost, against ~135 tok/s for a hypothetical single node that could hold the
model.

The cause is round-trip count, not bandwidth: 146 collectives × 0.132 ms. Two
consequences follow, and they are design constraints rather than observations:

1. **TP2 + EP2 is a throughput design, not a latency design.** Batching
   amortizes the fixed cost well (633 tok/s at B=16). Single-stream latency is
   structurally worse than a single node. Route traffic accordingly.
2. **Collective count per layer is the optimization variable.** Packing route
   indices and weights into one message removes 36 round trips (~4.8 ms/step).
   Deriving routes redundantly on both ranks from identical router logits — they
   already share the input — removes the route broadcast entirely, ~9.5 ms/step,
   roughly halving `T_comm`. Stage 4 should treat the route broadcast as
   something to eliminate rather than optimize.

### Prefill

| Tokens | attention all-reduce | expert all-reduce | bytes |
| --- | --- | --- | --- |
| 128 | 0.636 | 0.552 | 737,280 |
| 512 | 1.299 | 1.259 | 2,949,120 |
| 2048 | 4.404 | 4.790 | 11,796,480 |

p50 ms. Prefill enters the bandwidth-bound regime: at 2048 tokens, 36 layers of
attention + expert reduction is ~331 ms of transport, which lands directly in
TTFT. Chunked prefill sizing must account for it.

## Security boundary (0.D)

Reviewed against `docs/architecture/security/encryption.md` and
`docs/consumer/privacy-expectations.md`.

```text
Each rank is a final decryption endpoint.
The coordinator must seal the request independently to every attested member.
Collective traffic contains sensitive intermediate state.
Public multi-operator serving requires authenticated encryption.
Group trust is the minimum trust of all group members.
```

Today one provider is the single final decryption endpoint. With two ranks both
are, so the coordinator must seal each request independently to every attested
member (Stage 8) — never seal once and relay.

Collective traffic carries activations, router logits and expert outputs. These
are sensitive intermediate state: activations are invertible enough to leak
prompt content, and the router plan leaks token-level structure. **If JACCL
cannot provide authenticated encryption on the wire, it is a lab-only backend
and TP2 + EP2 may not be enabled across operator boundaries.** A group formed
from two ranks inherits the *minimum* trust of its members, so mixed-trust
groups are prohibited.

This condition is unresolved and is a Stage 8 gate, not a Stage 0 blocker: the
capability can be built and canaried single-operator before it is exposed
multi-operator.

## Repository extension points

The only production seams Stage 1+ may modify.

| Layer | Symbol |
| --- | --- |
| Model config | `GPTOSSConfiguration` (`libs/mlx-swift-lm/Libraries/MLXLLM/Models/GPTOSS.swift`) |
| Model core | `GPTOSSModel`, `GPTOSSModelInner`, `GPTOSSTransformerBlock`, `AttentionBlock`, `MLPBlock`, `SwiGLUSwitchGLU` |
| Model cache | `newCache` / `newCacheV2` / `cbv2LayerKinds` in `GPTOSSModel` |
| Provider engine | `EngineV2Factory.makeProductionEngine`, `EngineV2SupportedModels` |
| Provider memory | `UnifiedMemoryCap`, `ModelLoadAdmission` |
| Provider loading | `ProviderLoop+ModelLoading.swift` (`ensureModelLoaded`) |
| Provider config | `ProviderSettings` / `BackendSettings` (`ProviderConfig.swift`) |
| Coordinator registry | `coordinator/api/model_registry_handlers.go`, `model_alias_handlers.go`, `registry/scheduler.go` |
| Coordinator e2e | `coordinator/internal/e2e/e2e.go` |
| Collective runtime | `libs/mlx` distributed backend, JACCL (`mlx/distributed`) |

## Decision gate

| Condition | Verdict | Evidence |
| --- | --- | --- |
| The production target fails single-node admission | **PASS** on 48/64 GB tiers | Admission table above; fails ≤64 GB, admits ≥96 GB |
| Collective latency can satisfy the SLO | **CONDITIONAL** | 43 tok/s single-stream, 633 tok/s at B=16; comms are 84% of a step |
| Rank-local byte-range checkpoint loading is possible | **PASS** | Safetensors headers give per-tensor byte ranges; verified in Stage 2 |
| Embeddings + LM head fit after sharding | **PASS** | 2.0 GiB replicated against a 43.2 GiB cap at the 48 GB tier |
| No eval barrier per collective is required | **PASS** | Lazy primitive verified in Stage 1 |
| Multi-member privacy boundary approved | **DEFERRED to Stage 8** | Requires authenticated JACCL transport |

**GO**, with one binding condition: because communication dominates the decode
step, **Stage 4 must minimize collectives per layer, not merely implement them.**
If the implemented per-layer collective count cannot be reduced below four, the
Stage 5 performance gate should be treated as at risk.

No SLO has been pinned by product. The reference point available in-repo is
gpt-oss-20b at ~69 tok/s single-stream on this chip class
(`registry/throughput_anomaly.go`). Pinning minimum decode TPS, maximum p95
TTFT, and maximum p95 inter-token gap is an open product decision.

## Open items

These are environment-blocked here and must close during canary rollout, before
Stage 8:

1. **Staged `gpt-oss-120b` build hash and quantization confirmation.** The model
   ID and geometry are pinned; the exact manifest is not. No weights on this
   machine.
2. **Remote JACCL latency over two physical hosts.** Every transport figure here
   is a loopback floor. Thunderbolt round trips will exceed 0.132 ms, and since
   the step is round-trip-bound, T_comm scales directly with that gap. **This is
   the measurement most likely to change the Stage 5 verdict.**
3. **Live `/v1/models` catalog capture.** Requires coordinator credentials. The
   catalog is DB-backed, so target placement cannot be confirmed from the repo.
4. **Compute term measurement.** `per_rank_compute` is derived from the repo's
   bandwidth model, not observed. Confirm against a real two-rank forward pass in
   Stage 5.

## Known defect (not blocking)

`QMVWideMetalTests` (`provider-swift/Tests/ProviderCoreTests/`) fails on this
M5 Max / macOS 26.5.2 build for the affine quantized wide `qmv` path at M>1
(W4/W8, GPU): `nan` and O(1e18) errors. The narrow M=1 path is correct.

An attempted fix — forcing `k_lanes = 32` plus the matching
`scripts/fetch-metallib.sh` symbol names — did not clear it and **has been
abandoned and reverted**. It touched three trees that must move together:
`libs/mlx`, the mlx nested inside `libs/mlx-swift/Source/Cmlx/mlx` (the tree
that actually builds `mlx.metallib`), and the symbol names in
`scripts/fetch-metallib.sh`. Reverting only some would leave the script looking
for kernels the build no longer produces.

A related set of CBv2 attention-parity tests also fails on this build
(`CBv2QueryBlockAttention`, `CBv2LastQueryPrefill`, `CBv2 Gemma4 scheduled
prefill`, `SpeculativeDecoding`, Qwen MTP), missing 2e-5/5e-5 tolerances by
roughly 1e-3. These were confirmed to persist with the abandoned fix fully
reverted, so they are genuine pre-existing defects rather than fallout from it.

Both are unrelated to TP/EP, which validates model-sharding correctness
independently of this kernel path.

## Verification

Every figure above was re-derived from repository evidence and re-measured on
this machine. Reproduce with:

```bash
cd libs/mlx/benchmarks/python
python3 memory_footprint.py --model gpt-oss-120b
mlx.launch --hostfile hosts.json -- \
    python3 collective_latency_bench.py --report collective_latency.json \
        --backend ring --loopback
```

`make coordinator-test` and `make e2e-integration` were **not** run: no Go
toolchain is installed here (`mise` absent). They remain required before Stage 6
touches the engine and Stage 8 touches the coordinator.
