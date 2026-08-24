//
//  DistributedGroupSession.swift
//  ProviderCore
//
//  Stage 7: the provider's live group state.
//
//  DistributedGroupFrameHandler decides what a frame MEANS. This owns what the
//  provider currently IS: which manifest it prepared, which group it is
//  serving, and the loader holding the shard. Frames route through here so the
//  decision and the state change happen in one place.
//
//  One session per provider process. A member belongs to at most one group at
//  a time, because a resident shard consumes the whole provider -- there is no
//  meaningful state where it half-belongs to two.
//

import Foundation
import MLXLLM
import MLXLMCommon

/// Live distributed-group state for this provider.
public final class DistributedGroupSession: @unchecked Sendable {
    private let lock = NSLock()
    private let providerID: String

    /// The manifest most recently accepted at PREPARE, if any.
    ///
    /// Kept separate from `active` because PREPARE deliberately commits
    /// nothing: between voting and COMMIT the provider has agreed to a
    /// formation but holds no memory for it.
    private var prepared: GroupManifest?
    /// The manifest currently being served or loaded.
    private var active: GroupManifest?
    private var loader: DistributedModelLoader
    private var loadedShard: DistributedShard?

    public init(providerID: String, loader: DistributedModelLoader? = nil) {
        self.providerID = providerID
        self.loader = loader ?? DistributedModelLoader(providerID: providerID)
    }

    public var preparedManifest: GroupManifest? { lock.withLock { prepared } }
    public var activeManifest: GroupManifest? { lock.withLock { active } }
    public var state: GroupState { loader.state }
    public var lifecycle: GroupLifecycle { loader.groupLifecycle }

    /// Whether this provider currently holds a shard.
    public var isResident: Bool { loader.groupLifecycle.isResident }

    /// Whether this provider may accept inference work for its group.
    public var acceptsRequests: Bool { loader.groupLifecycle.acceptsRequests }

    // MARK: - Frame handling

    /// Handle `group_prepare`: validate, vote, and remember what was agreed.
    ///
    /// The manifest is recorded ONLY on an accept. Remembering a rejected one
    /// would let a later COMMIT for it look legitimate.
    public func handlePrepare(
        manifest: GroupManifest,
        now: Date,
        capacity: DistributedGroupCapacitySnapshot
    ) -> (outcome: DistributedGroupFrameHandler.DistributedGroupOutcome,
          vote: GroupPrepareVoteMessage)
    {
        // A provider already holding a shard cannot take another group. Its
        // memory is committed, and accepting would promise capacity twice.
        if isResident {
            let reason = "already serving group \(activeManifest?.groupID ?? "unknown")"
            return (
                .voted(accepted: false, reason: reason),
                loader.rejectionVote(manifest: manifest, reason: reason)
            )
        }

        let result = DistributedGroupFrameHandler.handleGroupPrepare(
            manifest: manifest, loader: loader, now: now, capacity: capacity)
        if case .voted(let accepted, _) = result.outcome, accepted {
            lock.withLock { prepared = manifest }
        }
        return result
    }

    /// Handle `group_commit`.
    ///
    /// Promotes the prepared manifest to active only for the exact group and
    /// generation this rank prepared. The caller performs the actual load; this
    /// records that the load is authorized.
    public func handleCommit(
        groupID: String, generation: UInt64
    ) -> DistributedGroupFrameHandler.DistributedGroupOutcome {
        let snapshot = lock.withLock { prepared }
        let outcome = DistributedGroupFrameHandler.handleGroupCommit(
            groupID: groupID, generation: generation, preparedManifest: snapshot)
        if case .committing = outcome, let snapshot {
            lock.withLock {
                active = snapshot
                prepared = nil
            }
        }
        return outcome
    }

    /// Handle `group_drain`: stop admitting, let in-flight work finish.
    public func handleDrain(
        groupID: String, generation: UInt64, reason: String
    ) -> DistributedGroupFrameHandler.DistributedGroupOutcome {
        DistributedGroupFrameHandler.handleGroupDrain(
            groupID: groupID, generation: generation, reason: reason,
            lifecycle: loader.groupLifecycle, activeManifest: lock.withLock { active })
    }

    /// Handle `group_abort`: tear down and return to idle.
    ///
    /// Clears BOTH manifests. A formation that aborted must be re-proposed
    /// from scratch, not resumed from a stale prepared manifest.
    public func handleAbort(
        groupID: String, generation: UInt64, reason: String
    ) -> DistributedGroupFrameHandler.DistributedGroupOutcome {
        let snapshot = lock.withLock { active ?? prepared }
        let outcome = DistributedGroupFrameHandler.handleGroupAbort(
            groupID: groupID, generation: generation, reason: reason,
            loader: loader, activeManifest: snapshot)
        if case .tornDown = outcome {
            lock.withLock {
                active = nil
                prepared = nil
                loadedShard = nil
            }
        }
        return outcome
    }

    /// Perform the rank-local two-phase load for the committed group.
    ///
    /// Runs PREPARE's decision through to COMMIT, with weight attachment
    /// INSIDE commit so a failure unwinds through the same teardown a healthy
    /// drain uses -- the member ends idle, never half-resident.
    ///
    /// `makeEngine` and `attachWeights` are injected because they are the two
    /// steps that need a real checkpoint on disk; everything around them is
    /// exercisable without one.
    @discardableResult
    public func load(
        peerProfile: GroupMemberProfile,
        localProfile: GroupMemberProfile,
        votes: [GroupPrepareVote],
        requireAuthenticatedTransport: Bool,
        makeEngine: () throws -> EngineV2Factory.DistributedEngineBuild,
        attachWeights: (GPTOSSDistributedLanguageModel) throws -> Void,
        makeDriver: (ParallelPlan) -> DistributedRankDriver
    ) throws -> DistributedShard {
        guard let manifest = activeManifest else {
            throw DistributedLoadError.manifestRejected("load called with no committed group")
        }
        let shard = try loader.load(
            manifest: manifest,
            localProfile: localProfile,
            peerProfile: peerProfile,
            votes: votes,
            requireAuthenticatedTransport: requireAuthenticatedTransport,
            makeEngine: makeEngine,
            attachWeights: attachWeights,
            makeDriver: makeDriver)
        lock.withLock { loadedShard = shard }
        return shard
    }

    /// The loaded shard, once COMMIT has completed.
    public var shard: DistributedShard? { lock.withLock { loadedShard } }

    /// Record that the shard finished loading and this rank is serving.
    public func markReady() -> GroupReadyMessage? {
        guard let manifest = activeManifest else { return nil }
        return GroupReadyMessage(
            groupID: manifest.groupID,
            generation: manifest.generation,
            providerID: providerID)
    }

    /// Release the shard and return to idle after a completed drain.
    public func unload(reason: GroupCloseReason) throws {
        try loader.unload(reason: reason)
        lock.withLock {
            active = nil
            prepared = nil
            loadedShard = nil
        }
    }

    /// Capacity this provider should advertise for its group.
    ///
    /// Zero unless this is the leader of a serving group: counting both
    /// members would let the coordinator admit twice the real capacity.
    public func advertisedCapacity(groupCapacity: Int) -> Int {
        guard let manifest = activeManifest,
            let member = manifest.member(providerID)
        else { return 0 }
        return EngineV2Factory.distributedAdvertisedCapacity(
            rank: member.rank,
            groupCapacity: groupCapacity,
            groupIsReady: acceptsRequests)
    }
}
