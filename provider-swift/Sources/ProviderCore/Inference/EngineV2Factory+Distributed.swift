//
//  EngineV2Factory+Distributed.swift
//  ProviderCore
//
//  Stage 6: build a ContinuousBatchingV2 engine over a distributed model.
//
//  There is no second engine and no second scheduler. The distributed model
//  conforms to LanguageModel, so this hands it to the SAME
//  makeProductionEngine path a single-node model takes. Everything that makes
//  it distributed lives below the model interface.
//
//  What does differ is capacity accounting. A rank holds half the weights but
//  pays the full activation reserve, and the pair serves ONE logical stream of
//  requests, not two. Sizing a rank's engine as though it were an independent
//  provider would over-admit by roughly the tensor degree.
//

import Foundation
import MLX
import MLXLLM
import MLXLMCommon

extension EngineV2Factory {

    /// Everything needed to stand up a rank-local distributed engine.
    public struct DistributedEngineSpec: Sendable {
        public let configuration: GPTOSSConfiguration
        public let plan: ParallelPlan
        /// KV bytes this RANK may use. Already rank-local: the caller derives
        /// it from this member's own admission headroom.
        public let kvBytesCapacity: Int
        /// Concurrency for the GROUP, not per rank. Both members run the same
        /// batch, so this is the number of requests in flight across the pair.
        public let maxConcurrentRequests: Int
        public let maxContextLength: Int?

        public init(
            configuration: GPTOSSConfiguration,
            plan: ParallelPlan,
            kvBytesCapacity: Int,
            maxConcurrentRequests: Int,
            maxContextLength: Int? = nil
        ) {
            self.configuration = configuration
            self.plan = plan
            self.kvBytesCapacity = kvBytesCapacity
            self.maxConcurrentRequests = maxConcurrentRequests
            self.maxContextLength = maxContextLength
        }
    }

    /// A built distributed engine plus the handles the serving loop needs.
    public struct DistributedEngineBuild {
        public let engine: any CBv2Engine
        /// The model, so the loop can align steps to the leader's plan and
        /// attach rank-local weights.
        public let model: GPTOSSDistributedLanguageModel
        /// Must be drained after every step. A latched failure that nobody
        /// takes is a request served from a broken group.
        public let failures: DistributedFailureLatch
    }

    /// Build the rank-local engine.
    ///
    /// The weights are attached by the caller via the distributed loader; this
    /// only constructs the model and wraps it in the ordinary engine.
    public static func makeDistributedEngine(
        spec: DistributedEngineSpec,
        collectives: any CollectiveGraph,
        tokenizer: any MLXLMCommon.Tokenizer,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> DistributedEngineBuild {
        try spec.plan.validateV1()

        let failures = DistributedFailureLatch()
        let model = try GPTOSSDistributedLanguageModel(
            spec.configuration,
            plan: spec.plan,
            collectives: collectives,
            failures: failures)

        // Deliberately the ordinary production path. If this ever needs a
        // distributed-only branch, the invariant "CBv2 remains the serving
        // engine" has been broken and the design needs revisiting, not a flag.
        let engine = try makeProductionEngine(
            model: model,
            tokenizer: tokenizer,
            kvBytesCapacity: spec.kvBytesCapacity,
            maxConcurrentRequests: spec.maxConcurrentRequests,
            // Prefix cache is disabled for v1 distributed serving: its reuse
            // decisions are per-provider, and two ranks reaching different
            // reuse conclusions would desynchronize the batch layout.
            prefixCache: nil,
            mtpDrafter: nil,
            mtpConfig: CBv2MTPConfig(),
            kvBackend: .auto,
            maxContextLength: spec.maxContextLength,
            environment: environment)

        return DistributedEngineBuild(engine: engine, model: model, failures: failures)
    }

    /// KV capacity for one rank, given its own admission headroom.
    ///
    /// Sharding halves the WEIGHTS, not the activation reserve: both ranks run
    /// a full batch's activations. This returns whatever the member has left
    /// after its own weights and reserve, which is the only figure that is
    /// safe to use locally.
    public static func distributedKVBytesCapacity(
        admittableBytes: UInt64,
        rankWeightBytes: UInt64,
        activationReserveBytes: UInt64
    ) -> Int {
        let committed = rankWeightBytes &+ activationReserveBytes
        guard admittableBytes > committed else { return 0 }
        let free = admittableBytes - committed
        return free > UInt64(Int.max) ? Int.max : Int(free)
    }

    /// Serving capacity the GROUP advertises.
    ///
    /// Only the leader advertises; rank 1 reports zero. Counting both members
    /// would tell the coordinator the pair can run twice the work it can.
    public static func distributedAdvertisedCapacity(
        rank: Int, groupCapacity: Int, groupIsReady: Bool
    ) -> Int {
        guard rank == 0, groupIsReady else { return 0 }
        return max(0, groupCapacity)
    }
}
