# Distributed Serving (TP2 + EP2) — Operator Runbook

How to enable, observe, and roll back tensor + expert parallel serving.

**Default state: OFF.** Nothing in this document takes effect until an operator
explicitly allow-lists a target.

---

## What it is

Two Apple Silicon providers serve one model as a single logical unit:

- **TP2** splits attention by head across both ranks.
- **EP2** splits the MoE experts into contiguous per-rank blocks.

Each rank holds roughly half the weights. Neither can serve alone.

Rank 0 is the **leader**: it composes batches, samples tokens, streams output,
owns the idle timeout, and is the only member that advertises capacity. Rank 1
executes the leader's plan and produces no external output.

## When it helps, and when it doesn't

`gpt-oss-120b` needs ~58.7 GiB of weights plus ~6.5 GiB of headroom per rank.

| Provider tier | Single node | TP2 + EP2 pair |
| --- | --- | --- |
| ≤ 36 GB | fails | fails |
| **48 GB** | fails | **works** |
| **64 GB** | fails | **works** |
| ≥ 96 GB | works | works |

So this unlocks the model on **48 GB and 64 GB pairs**. At 96 GB and above a
single node already admits it, and distribution only costs latency.

**It is a throughput design, not a latency design.** At batch 1 roughly 84% of a
decode step is coordination rather than compute. Single-stream latency is
structurally worse than a single node; batching amortizes it well. Route traffic
accordingly.

---

## Enabling

Every condition below must hold. The gate is conjunctive, and an unset
allow-list allows **nothing**.

```bash
EIGENINFERENCE_DISTRIBUTED_ENABLED=true
EIGENINFERENCE_DISTRIBUTED_MODELS=gpt-oss-120b
EIGENINFERENCE_DISTRIBUTED_PROVIDER_BUILDS=0.8.10
EIGENINFERENCE_DISTRIBUTED_BACKENDS=jaccl
EIGENINFERENCE_DISTRIBUTED_CHIP_CLASSES="M5 Max"
EIGENINFERENCE_DISTRIBUTED_MIN_PROTOCOL=2
EIGENINFERENCE_DISTRIBUTED_WORLD_SIZE=2
```

A mismatch on any axis falls back to ordinary single-node serving. It never
falls back to a partially-distributed state.

> **Production mutation is human-only.** Agents may prepare the change, the PR
> and the exact commands, but must not apply them.

---

## Canary order

Do not skip steps. Each one can fail in a way the previous cannot show.

1. **Local two-process reference backend.** Correctness only.
2. **Two trusted lab Macs**, JACCL over Thunderbolt. First real transport numbers.
3. **Repeated load/serve/unload soak.** Catches leaks and stuck groups.
4. **One coordinator-formed lab group.** Exercises formation, sealing, capacity.
5. **Internal canary traffic.**
6. **Small allow-listed production canary.**
7. **Wider rollout**, only after reviewing metrics and failure logs.

---

## Rollback

Identical whether planned or under incident, so the path stays exercised:

1. Disable the feature flag.
2. Stop forming new groups.
3. Drain existing groups.
4. Unload both ranks.
5. Providers return to ordinary single-node registration.

**Drain before unload.** Unloading first fails in-flight requests instead of
letting them finish. **No mid-request migration is attempted** — a request
already sealed to two members cannot be re-sealed to one.

Disabling the flag alone does not tear down existing groups; it stops new
formations. Draining is the caller's step.

---

## What to watch

Bounded-cardinality metrics only — never label by request or provider ID.

| Metric | Meaning | Investigate when |
| --- | --- | --- |
| `distributed.group.formations` | formations attempted, by outcome | rejection rate climbing |
| `distributed.group.ready` | groups currently servable | drops without a drain |
| `distributed.group.close` | closes by reason | `member_lost` or `collective_failure` rising |
| `distributed.collective.latency` | per-collective p50/p95, by phase | p95 well above the loopback floor |
| `distributed.collective.deadline_exceeded` | bounded-wait expiries | any sustained non-zero |
| `distributed.step.divergence` | follower refused a plan | **any occurrence** |

`distributed.step.divergence` should be flat zero. A non-zero value means the
two ranks composed different batches, which is a correctness bug, not load.

`close_reason=schedule_window_ended` is **normal**. Do not alert on it.

---

## Failure modes

**One member drops.** The group fails immediately and leaves rotation. There is
no degraded mode — half a group cannot serve, and leaving it listed would strand
requests against a missing peer. The surviving provider returns to single-node
registration after unload.

**Collective deadline exceeded.** Decode collectives are bounded at 2s, prefill
at 10s, barriers at 15s. An external watchdog closes the session without
depending on the blocked MLX evaluation thread. Expect a failed request, not a
hung provider.

**Follower refuses a plan.** The follower verifies its batch layout against the
leader's plan *before* issuing any collective. After the first collective the
ranks are already mismatched and the symptom becomes a hang, so this check is
deliberately early. The group poisons itself and must be re-formed.

**Schedule window closes.** Coordinated drain begins ahead of the boundary
(default 120s lead) so in-flight work finishes. Normal close.

**Manifest replay.** Nonces are single-use and retained 60s past expiry. A
replayed manifest is rejected. Note the nonce store must be durable — an
in-memory-only store forgets every spent nonce on coordinator restart.

---

## Security

Both ranks are **final decryption endpoints**. The coordinator seals each
request independently to each member's own attested key. Rank 1 never receives
plaintext relayed by rank 0.

**Group trust is the minimum across members.** Pairing a hardware-attested
provider with a self-signed one gives self-signed handling of the prompt.

Collective traffic carries activations, router logits and expert outputs — all
sensitive intermediate state. Activations are invertible enough to leak prompt
content, and the route plan leaks token-level structure. **If the transport
cannot provide authenticated encryption, the backend is lab-only and must not
serve multi-operator traffic.** The compatibility check enforces this by
default; waiving it is a deliberate single-operator lab setting.

See [encryption.md](../architecture/security/encryption.md) and
[privacy-expectations.md](../consumer/privacy-expectations.md).

---

## Related

- ADR: [tensor-expert-parallelism.md](../architecture/decisions/tensor-expert-parallelism.md)
- Benchmarks: `libs/mlx/benchmarks/python/collective_latency_bench.py`,
  `memory_footprint.py`
