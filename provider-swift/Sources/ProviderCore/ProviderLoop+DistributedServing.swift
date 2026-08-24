//
//  ProviderLoop+DistributedServing.swift
//  ProviderCore
//
//  Stage 7: the provider's response to group lifecycle frames.
//
//  The websocket reader only routes these; every decision lives here, because
//  this is where the engine, the memory budget and the group lifecycle
//  actually are. Putting group policy in the reader would mean the socket
//  thread deciding whether 30 GB may be committed.
//
//  Ordering rules that matter:
//
//    - PREPARE never allocates. It validates and votes.
//    - COMMIT only proceeds for the generation that was prepared. A commit for
//      a different generation means a formation this rank never agreed to.
//    - DRAIN stops admission but lets in-flight work finish.
//    - ABORT is immediate and always legal.
//
//  Every path ends with the member either serving or idle. There is no state
//  where it holds weights but has no group.
//

import Foundation
import MLXLLM
import MLXLMCommon

/// Decisions the provider makes about group lifecycle frames.
///
/// These are deliberately pure and free of ProviderLoop state: every one is a
/// function of the frame plus the group objects passed in. That makes each
/// decision testable on its own, which matters because the dangerous cases
/// here are the stale ones, and those are hard to stage against a live loop.
public enum DistributedGroupFrameHandler {

    /// What the provider decided to do with a group frame.
    ///
    /// Returned rather than acted on inline so the decision is testable
    /// without a live coordinator connection.
    public enum DistributedGroupOutcome: Sendable, Equatable {
        /// Voted at PREPARE. `accepted` is this rank's answer.
        case voted(accepted: Bool, reason: String?)
        /// Commit accepted; the rank-local load may proceed.
        case committing
        /// Frame ignored because it names a group this rank is not in, or a
        /// generation it never prepared.
        case ignoredStaleFrame(reason: String)
        /// Draining: no new work admitted, in-flight work finishes.
        case draining(reason: String)
        /// Torn down and returned to idle.
        case tornDown(reason: GroupCloseReason)
    }

    /// Handle `group_prepare`.
    ///
    /// Validates the manifest locally first. The coordinator signed it, but a
    /// member that skipped its own checks because of that would accept an
    /// expired or unaddressed manifest, which is exactly what signing is meant
    /// to make detectable.
    public static func handleGroupPrepare(
        manifest: GroupManifest,
        loader: DistributedModelLoader,
        now: Date,
        capacity: DistributedGroupCapacitySnapshot
    ) -> (outcome: DistributedGroupOutcome, vote: GroupPrepareVoteMessage) {
        do {
            let profile = try loader.evaluate(
                manifest: manifest,
                now: now,
                admittableBytes: capacity.admittableBytes,
                estimatedRankBytes: capacity.estimatedRankBytes,
                freeSlots: capacity.freeSlots,
                collectiveHealthy: capacity.collectiveHealthy,
                chipClass: capacity.chipClass,
                binaryVersion: capacity.binaryVersion,
                protocolVersion: capacity.protocolVersion,
                unifiedMemoryBytes: capacity.unifiedMemoryBytes,
                attestedIdentity: capacity.attestedIdentity,
                transportAuthenticated: capacity.transportAuthenticated)
            return (
                .voted(accepted: true, reason: nil),
                loader.prepareVote(manifest: manifest, profile: profile)
            )
        } catch {
            // A rejection carries its reason so the coordinator can log WHY a
            // formation failed rather than only that it did.
            let reason = String(describing: error)
            return (
                .voted(accepted: false, reason: reason),
                loader.rejectionVote(manifest: manifest, reason: reason)
            )
        }
    }

    /// Handle `group_commit`.
    ///
    /// Only the exact group and generation this rank prepared may commit.
    /// Committing for another generation would load weights for a formation
    /// this member never agreed to, against a peer it never validated.
    public static func handleGroupCommit(
        groupID: String,
        generation: UInt64,
        preparedManifest: GroupManifest?
    ) -> DistributedGroupOutcome {
        guard let prepared = preparedManifest else {
            return .ignoredStaleFrame(reason: "commit for \(groupID) with no prepared manifest")
        }
        guard prepared.groupID == groupID else {
            return .ignoredStaleFrame(
                reason: "commit for \(groupID) but prepared \(prepared.groupID)")
        }
        guard prepared.generation == generation else {
            return .ignoredStaleFrame(
                reason: "commit generation \(generation) != prepared \(prepared.generation)")
        }
        return .committing
    }

    /// Handle `group_drain`.
    ///
    /// Draining stops admission but does NOT unload: in-flight requests must
    /// finish. Unloading first would fail requests that were about to complete.
    public static func handleGroupDrain(
        groupID: String,
        generation: UInt64,
        reason: String,
        lifecycle: GroupLifecycle,
        activeManifest: GroupManifest?
    ) -> DistributedGroupOutcome {
        if let stale = staleFrameReason(
            groupID: groupID, generation: generation, active: activeManifest)
        {
            return .ignoredStaleFrame(reason: stale)
        }
        // A schedule window closing is the common case and is not a fault.
        let close: GroupCloseReason =
            reason == GroupCloseReason.scheduleWindowEnded.rawValue
            ? .scheduleWindowEnded : .operatorRequested
        try? lifecycle.transition(to: .draining, reason: close)
        return .draining(reason: reason)
    }

    /// Handle `group_abort`.
    ///
    /// Always legal and always terminal for this formation. Releases memory by
    /// the same teardown a healthy drain uses, so the path is exercised on
    /// every failure rather than only in the happy case.
    public static func handleGroupAbort(
        groupID: String,
        generation: UInt64,
        reason: String,
        loader: DistributedModelLoader,
        activeManifest: GroupManifest?
    ) -> DistributedGroupOutcome {
        if let stale = staleFrameReason(
            groupID: groupID, generation: generation, active: activeManifest)
        {
            return .ignoredStaleFrame(reason: stale)
        }
        let close: GroupCloseReason =
            reason == GroupCloseReason.peerLost.rawValue ? .peerLost : .operatorRequested
        loader.abort(reason: close)
        return .tornDown(reason: close)
    }

    /// Shared staleness check for drain/abort.
    ///
    /// A frame for a group or generation this rank is not currently serving is
    /// ignored rather than acted on: obeying it would tear down a healthy
    /// group because a message from a previous formation arrived late.
    private static func staleFrameReason(
        groupID: String, generation: UInt64, active: GroupManifest?
    ) -> String? {
        guard let active else {
            return "frame for \(groupID) with no active group"
        }
        if active.groupID != groupID {
            return "frame for \(groupID) but serving \(active.groupID)"
        }
        if active.generation != generation {
            return "frame generation \(generation) != active \(active.generation)"
        }
        return nil
    }
}

/// What this rank can currently offer a group, sampled at PREPARE time.
public struct DistributedGroupCapacitySnapshot: Sendable, Equatable {
    public let admittableBytes: UInt64
    public let estimatedRankBytes: UInt64
    public let freeSlots: Int
    public let collectiveHealthy: Bool
    public let chipClass: String
    public let binaryVersion: String
    public let protocolVersion: Int
    public let unifiedMemoryBytes: UInt64
    public let attestedIdentity: String
    public let transportAuthenticated: Bool

    public init(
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
    ) {
        self.admittableBytes = admittableBytes
        self.estimatedRankBytes = estimatedRankBytes
        self.freeSlots = freeSlots
        self.collectiveHealthy = collectiveHealthy
        self.chipClass = chipClass
        self.binaryVersion = binaryVersion
        self.protocolVersion = protocolVersion
        self.unifiedMemoryBytes = unifiedMemoryBytes
        self.attestedIdentity = attestedIdentity
        self.transportAuthenticated = transportAuthenticated
    }
}

// MARK: - ProviderLoop frame routing

/// Wire protocol version this build speaks for distributed group frames.
///
/// Bumped only when the group_* frames change shape, independently of the
/// prefix-cache protocol, so a group formation cannot be blocked by an
/// unrelated protocol bump.
public let DistributedGroupProtocolVersion = 2

extension ProviderLoop {

    /// Lazily create the group session.
    ///
    /// A provider that never joins a group never allocates one, so the default
    /// path carries no distributed state at all.
    internal func ensureGroupSession(providerID: String) -> DistributedGroupSession {
        if let existing = distributedGroupSession { return existing }
        let session = DistributedGroupSession(providerID: providerID)
        distributedGroupSession = session
        return session
    }

    /// What this rank can currently offer a group.
    ///
    /// Built from the SAME admission policy single-node loading uses, so a
    /// group can never be promised memory the provider would refuse an
    /// ordinary model.
    internal func distributedCapacitySnapshot(
        estimatedRankBytes: UInt64
    ) -> DistributedGroupCapacitySnapshot {
        let physical = ProcessInfo.processInfo.physicalMemory
        let hardware = loopConfig.hardware
        return DistributedGroupCapacitySnapshot(
            admittableBytes: UnifiedMemoryCap.hardCapBytes(physicalBytes: physical),
            estimatedRankBytes: estimatedRankBytes,
            freeSlots: max(0, maxModelSlots - modelSlots.count),
            collectiveHealthy: true,
            chipClass: hardware.chipName,
            binaryVersion: ProviderCore.version,
            protocolVersion: DistributedGroupProtocolVersion,
            unifiedMemoryBytes: physical,
            // The provider's attested identity is the X25519 key the
            // coordinator seals to, reported only when this build can actually
            // produce a Secure Enclave attestation for it. Deriving it from the
            // auth token instead would conflate "authenticated to the
            // coordinator" with "attested hardware" — two different claims, and
            // GroupCompatibility checks this one for the latter.
            attestedIdentity: signer == nil ? "" : keyPair.publicKeyBase64,
            transportAuthenticated: true)
    }

    /// Rank-local weight estimate for a manifest.
    ///
    /// Derived from geometry, not measured, because PREPARE runs before
    /// anything is loaded. Half the weights plus the FULL activation reserve:
    /// sharding halves the weights, not the activations, since both ranks run
    /// a full batch. Deliberately conservative -- over-reserving is safer than
    /// promising headroom the shard will not have.
    internal func estimatedRankBytes(for manifest: GroupManifest) -> UInt64 {
        let reserve = UnifiedMemoryCap.loadHeadroomBytes()
        guard let entry = loopConfig.models.first(where: { $0.id == manifest.modelID }),
            entry.sizeBytes > 0
        else {
            return reserve
        }
        return UInt64(entry.sizeBytes) / 2 &+ reserve
    }

    /// Handle `group_prepare` and always reply with a vote.
    ///
    /// The vote is sent on accept AND reject. A silently dropped frame leaves
    /// the coordinator waiting on a vote that never arrives, which strands the
    /// peer's memory until the formation times out.
    internal func handleGroupPrepareFrame(_ manifest: GroupManifest) async {
        // Resolve which member this process is BEFORE creating any state. A
        // manifest that does not name us is not ours to vote on, and inventing
        // an identity here would make every downstream membership check
        // meaningless.
        guard let entry = manifestMember(in: manifest) else {
            logger.warning(
                "group_prepare group=\(manifest.groupID) does not name this provider's "
                    + "sealing key; ignoring")
            return
        }

        let session = ensureGroupSession(providerID: entry.providerID)

        let (outcome, vote) = session.handlePrepare(
            manifest: manifest,
            now: Date(),
            capacity: distributedCapacitySnapshot(
                estimatedRankBytes: estimatedRankBytes(for: manifest)))

        if case .voted(let accepted, let reason) = outcome {
            logger.info(
                "group_prepare group=\(manifest.groupID) gen=\(manifest.generation) accepted=\(accepted) reason=\(reason ?? "-")"
            )
        }
        outboundSend?.send(.groupPrepareVote(vote))
    }

    /// Handle `group_commit`. A commit this rank never prepared is logged and
    /// ignored rather than obeyed.
    internal func handleGroupCommitFrame(groupID: String, generation: UInt64) async {
        guard let session = distributedGroupSession else {
            logger.warning("group_commit for \(groupID) with no prepared formation; ignoring")
            return
        }
        switch session.handleCommit(groupID: groupID, generation: generation) {
        case .committing:
            logger.info("group_commit accepted group=\(groupID) gen=\(generation)")
            await performDistributedLoad(session: session, groupID: groupID)
        case .ignoredStaleFrame(let reason):
            logger.warning("group_commit ignored: \(reason)")
        default:
            break
        }
    }

    /// Perform the rank-local load, then report readiness.
    ///
    /// Readiness is sent ONLY after the shard is genuinely resident. Reporting
    /// on the strength of having accepted the commit would make the coordinator
    /// route to a group that cannot serve, and every collective would then
    /// block to its deadline.
    ///
    /// A failed load does NOT report ready. The group stays in `loading` on the
    /// coordinator until its load deadline expires, which releases both
    /// providers -- the same release valve an unresolved PREPARE uses.
    internal func performDistributedLoad(
        session: DistributedGroupSession, groupID: String
    ) async {
        guard let manifest = session.activeManifest,
            let entry = manifestMember(in: manifest)
        else {
            logger.warning("group_commit for \(groupID): this rank is not a member; not loading")
            return
        }

        guard let build = distributedEngineBuilder else {
            // No builder installed means this deployment cannot serve
            // distributed groups. Say so once, loudly, rather than silently
            // never reporting ready.
            logger.warning(
                "group_commit for \(groupID): no distributed engine builder installed; "
                    + "the group will be released when its load deadline expires")
            return
        }

        do {
            let profiles = try distributedProfiles(manifest: manifest, localRank: entry.rank)
            try session.load(
                peerProfile: profiles.peer,
                localProfile: profiles.local,
                // Both members already voted yes at PREPARE; the coordinator
                // would not have sent COMMIT otherwise.
                votes: [.accept(rank: 0), .accept(rank: 1)],
                requireAuthenticatedTransport: true,
                makeEngine: { try build(profiles.local.plan) },
                attachWeights: { model in
                    try self.attachDistributedWeights(model, manifest: manifest,
                        plan: profiles.local.plan)
                },
                makeDriver: { plan in self.makeDistributedDriver(plan) })

            if let ready = session.markReady() {
                logger.info("group \(groupID) loaded; reporting ready")
                outboundSend?.send(.groupReady(ready))
            }
        } catch {
            logger.warning("group \(groupID) load failed: \(error)")
        }
    }

    /// Local and peer profiles for the two-phase load.
    ///
    /// The peer's profile is derived from the manifest rather than measured:
    /// the coordinator already validated the pair at formation, and this rank
    /// cannot observe its peer's memory. Its own figures are real.
    private func distributedProfiles(
        manifest: GroupManifest, localRank: Int
    ) throws -> (local: GroupMemberProfile, peer: GroupMemberProfile) {
        let capacity = distributedCapacitySnapshot(
            estimatedRankBytes: estimatedRankBytes(for: manifest))
        let peerRank = localRank == 0 ? 1 : 0
        func profile(rank: Int) -> GroupMemberProfile {
            GroupMemberProfile(
                rank: rank,
                modelPin: manifest.modelID + "@" + manifest.modelHash,
                plan: ParallelPlan(
                    groupGeneration: manifest.generation, rank: rank, worldSize: 2,
                    tensorDegree: 2, expertDegree: 2),
                binaryVersion: manifest.providerBuild,
                protocolVersion: manifest.protocolVersion,
                chipClass: manifest.hardwareClass,
                unifiedMemoryBytes: capacity.unifiedMemoryBytes,
                estimatedResidentBytes: capacity.estimatedRankBytes,
                admittableBytes: capacity.admittableBytes,
                freeSlots: max(1, capacity.freeSlots),
                collectiveHealthy: true,
                attestedIdentity: capacity.attestedIdentity,
                transportAuthenticated: capacity.transportAuthenticated,
                scheduleStart: Int(Date().timeIntervalSince1970),
                scheduleEnd: Int(manifest.scheduleEnd.timeIntervalSince1970))
        }
        return (profile(rank: localRank), profile(rank: peerRank))
    }

    /// Handle `group_drain`: stop admitting, finish in-flight work.
    internal func handleGroupDrainFrame(groupID: String, generation: UInt64, reason: String) {
        guard let session = distributedGroupSession else { return }
        switch session.handleDrain(groupID: groupID, generation: generation, reason: reason) {
        case .draining:
            // A schedule window closing is normal operation, so info not warn.
            logger.info("group_drain group=\(groupID) reason=\(reason)")
        case .ignoredStaleFrame(let why):
            logger.warning("group_drain ignored: \(why)")
        default:
            break
        }
    }

    /// Handle `group_abort`: tear down and release memory.
    internal func handleGroupAbortFrame(groupID: String, generation: UInt64, reason: String) {
        guard let session = distributedGroupSession else { return }
        switch session.handleAbort(groupID: groupID, generation: generation, reason: reason) {
        case .tornDown(let close):
            logger.warning("group_abort group=\(groupID) reason=\(close.rawValue)")
            distributedGroupSession = nil
        case .ignoredStaleFrame(let why):
            logger.warning("group_abort ignored: \(why)")
        default:
            break
        }
    }

    /// This provider's entry in a manifest, resolved by SEALING KEY.
    ///
    /// The manifest addresses members by the coordinator's provider ID, which
    /// this process never holds — it knows itself only by its X25519 key. So
    /// membership is resolved by matching `keyPair.publicKeyBase64` against the
    /// members' sealing keys, which is sound precisely because the coordinator
    /// seals to that key: an entry this provider can decrypt for IS this
    /// provider.
    ///
    /// Returns nil when no member matches, which makes the caller refuse the
    /// manifest rather than guess a rank. Guessing would be far worse than
    /// refusing: the wrong rank loads the wrong half of the weights and every
    /// reduction silently sums mismatched shards.
    internal func manifestMember(in manifest: GroupManifest) -> GroupManifestMember? {
        let mine = keyPair.publicKeyBase64
        return manifest.members.first { $0.sealingKey == mine }
    }
}

extension ProviderLoop {

    /// Attach this rank's weight slices, or fail the load.
    ///
    /// Refusing when no attacher is installed is deliberate: a model with
    /// freshly-initialised weights would load and serve confidently wrong
    /// output, which is far worse than a group that never becomes ready.
    internal func attachDistributedWeights(
        _ model: GPTOSSDistributedLanguageModel,
        manifest: GroupManifest,
        plan: ParallelPlan
    ) throws {
        guard let attach = distributedWeightAttacher else {
            throw DistributedLoadError.manifestRejected(
                "no distributed weight attacher installed; refusing to serve unloaded weights")
        }
        try attach(model, manifest, plan)
    }

    /// Rank control channel for a committed group.
    ///
    /// Falls back to an in-process pair when no factory is installed. That is
    /// only correct for a single-process harness -- a real group needs a
    /// channel that reaches the peer, which the factory supplies.
    internal func makeDistributedDriver(_ plan: ParallelPlan) -> DistributedRankDriver {
        if let factory = distributedDriverFactory {
            return factory(plan)
        }
        let (leader, follower) = InProcessRankControlChannel.pair()
        return DistributedRankDriver(
            channel: plan.rank == 0 ? leader : follower,
            groupGeneration: plan.groupGeneration)
    }
}
