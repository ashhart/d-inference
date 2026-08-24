//
//  ProviderLoop+DistributedModelLoading.swift
//  ProviderCore
//
//  Stage 7: accepting a group manifest and loading a rank-local shard.
//
//  The flow, and why it is ordered this way:
//
//      manifest arrives
//        -> validate locally          (never trust "the coordinator sent it")
//        -> build the member profile  (what THIS rank can actually do)
//        -> PREPARE vote              (no memory committed yet)
//        -> COMMIT                    (byte-range load of owned tensors only)
//        -> warm + READY
//
//  The vote comes before any allocation on purpose. A rank that loads 30 GB
//  and only then discovers its peer cannot has to unwind a load that should
//  never have started, while the coordinator has already taken both providers
//  out of single-node rotation.
//

import Foundation
import MLX
import MLXLLM
import MLXLMCommon

/// A rank-local shard, loaded and serving.
public struct DistributedShard {
    public let manifest: GroupManifest
    public let plan: ParallelPlan
    public let build: EngineV2Factory.DistributedEngineBuild
    public let lifecycle: GroupLifecycle
    public let driver: DistributedRankDriver

    public init(
        manifest: GroupManifest,
        plan: ParallelPlan,
        build: EngineV2Factory.DistributedEngineBuild,
        lifecycle: GroupLifecycle,
        driver: DistributedRankDriver
    ) {
        self.manifest = manifest
        self.plan = plan
        self.build = build
        self.lifecycle = lifecycle
        self.driver = driver
    }
}

public enum DistributedLoadError: Error, Sendable, Equatable, CustomStringConvertible {
    case manifestRejected(String)
    case notAMember(providerID: String)
    case admissionRefused(needed: UInt64, admittable: UInt64)
    case unsupportedPlan(String)

    public var description: String {
        switch self {
        case .manifestRejected(let why): return "group manifest rejected: \(why)"
        case .notAMember(let id): return "this provider (\(id)) is not a member of the group"
        case .admissionRefused(let needed, let admittable):
            return "rank needs \(needed) bytes, can admit \(admittable)"
        case .unsupportedPlan(let why): return "unsupported parallel plan: \(why)"
        }
    }
}

/// Prepares and loads a rank-local shard from a coordinator manifest.
///
/// Written as a standalone coordinator object rather than methods on
/// ProviderLoop so the whole two-phase sequence is testable without a running
/// provider.
public final class DistributedModelLoader: @unchecked Sendable {
    public let providerID: String
    private let lifecycle: GroupLifecycle
    private let loadCoordinator: GroupLoadCoordinator

    public init(providerID: String, lifecycle: GroupLifecycle = GroupLifecycle()) {
        self.providerID = providerID
        self.lifecycle = lifecycle
        self.loadCoordinator = GroupLoadCoordinator(lifecycle: lifecycle)
    }

    public var state: GroupState { lifecycle.state }
    public var groupLifecycle: GroupLifecycle { lifecycle }

    /// Validate a manifest and decide whether this rank can serve it.
    ///
    /// Local enforcement is not redundant with the coordinator's: a member
    /// that accepted an expired or unaddressed manifest because it arrived
    /// over an authenticated channel would defeat the point of signing it.
    public func evaluate(
        manifest: GroupManifest,
        now: Date,
        admittableBytes: UInt64,
        estimatedRankBytes: UInt64,
        freeSlots: Int,
        collectiveHealthy: Bool,
        chipClass: String,
        binaryVersion: String,
        protocolVersion: Int,
        unifiedMemoryBytes: UInt64,
        attestedIdentity: String,
        transportAuthenticated: Bool
    ) throws -> GroupMemberProfile {
        do {
            try manifest.validate(at: now, providerID: providerID)
        } catch {
            throw DistributedLoadError.manifestRejected(String(describing: error))
        }
        guard let entry = manifest.member(providerID) else {
            throw DistributedLoadError.notAMember(providerID: providerID)
        }
        guard estimatedRankBytes <= admittableBytes else {
            throw DistributedLoadError.admissionRefused(
                needed: estimatedRankBytes, admittable: admittableBytes)
        }

        let plan = ParallelPlan(
            groupGeneration: manifest.generation,
            rank: entry.rank,
            worldSize: manifest.members.count,
            tensorDegree: 2,
            expertDegree: 2)
        do {
            try plan.validateV1()
        } catch {
            throw DistributedLoadError.unsupportedPlan(String(describing: error))
        }

        return GroupMemberProfile(
            rank: entry.rank,
            modelPin: manifest.modelID + "@" + manifest.modelHash,
            plan: plan,
            binaryVersion: binaryVersion,
            protocolVersion: protocolVersion,
            chipClass: chipClass,
            unifiedMemoryBytes: unifiedMemoryBytes,
            estimatedResidentBytes: estimatedRankBytes,
            admittableBytes: admittableBytes,
            freeSlots: freeSlots,
            collectiveHealthy: collectiveHealthy,
            attestedIdentity: attestedIdentity,
            transportAuthenticated: transportAuthenticated,
            scheduleStart: Int(now.timeIntervalSince1970),
            scheduleEnd: Int(manifest.scheduleEnd.timeIntervalSince1970))
    }

    /// This rank's PREPARE vote, derived from its own evaluation.
    public func prepareVote(
        manifest: GroupManifest, profile: GroupMemberProfile
    ) -> GroupPrepareVoteMessage {
        GroupPrepareVoteMessage(
            groupID: manifest.groupID,
            generation: manifest.generation,
            providerID: providerID,
            accepted: true,
            estimatedResidentBytes: profile.estimatedResidentBytes)
    }

    /// A rejection vote carrying the reason, so the coordinator can log why a
    /// formation failed rather than just that it did.
    public func rejectionVote(
        manifest: GroupManifest, reason: String
    ) -> GroupPrepareVoteMessage {
        GroupPrepareVoteMessage(
            groupID: manifest.groupID,
            generation: manifest.generation,
            providerID: providerID,
            accepted: false,
            reason: reason)
    }

    /// Run PREPARE, then COMMIT the load, then warm to READY.
    ///
    /// `attachWeights` performs the rank-local byte-range load. It runs inside
    /// COMMIT so a failure there unwinds through the same teardown a healthy
    /// drain uses, leaving the member idle rather than half-resident.
    public func load(
        manifest: GroupManifest,
        localProfile: GroupMemberProfile,
        peerProfile: GroupMemberProfile,
        votes: [GroupPrepareVote],
        requireAuthenticatedTransport: Bool,
        makeEngine: () throws -> EngineV2Factory.DistributedEngineBuild,
        attachWeights: (GPTOSSDistributedLanguageModel) throws -> Void,
        makeDriver: (ParallelPlan) -> DistributedRankDriver
    ) throws -> DistributedShard {
        try loadCoordinator.prepare(
            local: localProfile,
            peer: peerProfile,
            votes: votes,
            requireAuthenticatedTransport: requireAuthenticatedTransport)

        var built: EngineV2Factory.DistributedEngineBuild?
        try loadCoordinator.commit {
            let build = try makeEngine()
            try attachWeights(build.model)
            built = build
        }
        let build = try require(built)

        try loadCoordinator.markReady {
            // Prime the sinks probe off the step path so the decode loop never
            // host-syncs on it.
            build.model.prepareSinksActivation()
        }

        return DistributedShard(
            manifest: manifest,
            plan: localProfile.plan,
            build: build,
            lifecycle: lifecycle,
            driver: makeDriver(localProfile.plan))
    }

    /// Drain then unload, returning the member to idle.
    ///
    /// Drain precedes unload so in-flight work finishes; unloading first would
    /// fail requests that were about to complete.
    public func unload(reason: GroupCloseReason) throws {
        try lifecycle.teardown(reason: reason)
    }

    /// Fail the group and release memory by the same route a healthy drain
    /// takes, so the teardown path is exercised on every failure.
    public func abort(reason: GroupCloseReason) {
        loadCoordinator.abort(reason: reason)
    }

    private func require<T>(_ value: T?) throws -> T {
        guard let value else {
            throw DistributedLoadError.manifestRejected("engine build produced no result")
        }
        return value
    }
}
