//
//  DistributedGroupFrameTests.swift
//  ProviderCoreTests
//
//  Stage 7/9: the provider decodes group_* frames off the coordinator socket
//  and reacts to them correctly, including refusing stale ones.
//

import Foundation
import MLXLMCommon
import XCTest

@testable import ProviderCore

final class DistributedGroupFrameTests: XCTestCase {

    private let now = Date(timeIntervalSince1970: 1_800_000_000)

    private func manifest(
        groupID: String = "grp-1", generation: UInt64 = 1, provider: String = "p1"
    ) -> GroupManifest {
        GroupManifest(
            groupID: groupID, generation: generation,
            modelID: "gpt-oss-120b", modelHash: "abc123", modelQuantization: "mxfp4",
            members: [
                GroupManifestMember(
                    providerID: "p0", rank: 0, sealingKey: "k0", codeIdentity: "c0",
                    trustLevel: "hardware"),
                GroupManifestMember(
                    providerID: provider, rank: 1, sealingKey: "k1", codeIdentity: "c1",
                    trustLevel: "hardware"),
            ],
            providerBuild: "0.8.10", protocolVersion: 2, mlxRevisions: "mlx=abc",
            hardwareClass: "M5 Max", osVersion: "26.5.2",
            transportCapability: "authenticated",
            scheduleEnd: now.addingTimeInterval(4 * 3600),
            issuedAt: now,
            expiresAt: now.addingTimeInterval(GroupManifestPolicy.lifetime),
            nonce: "nonce-1", signature: "sig")
    }

    private func capacity(
        admittable: UInt64 = 60_000_000_000, needed: UInt64 = 40_000_000_000
    ) -> DistributedGroupCapacitySnapshot {
        DistributedGroupCapacitySnapshot(
            admittableBytes: admittable, estimatedRankBytes: needed, freeSlots: 1,
            collectiveHealthy: true, chipClass: "M5 Max", binaryVersion: "0.8.10",
            protocolVersion: 2, unifiedMemoryBytes: 64_000_000_000,
            attestedIdentity: "attested", transportAuthenticated: true)
    }

    // MARK: - Wire decoding

    /// The coordinator's frames must decode into the provider's enum. A type
    /// the provider cannot parse is a formation it silently never joins.
    func testGroupFramesDecodeFromCoordinatorJSON() throws {
        let cases: [(String, String)] = [
            (
                #"{"type":"group_commit","group_id":"g1","generation":3}"#,
                "group_commit"
            ),
            (
                #"{"type":"group_abort","group_id":"g1","generation":3,"reason":"peer_lost"}"#,
                "group_abort"
            ),
            (
                #"{"type":"group_drain","group_id":"g1","generation":3,"reason":"schedule_window_ended"}"#,
                "group_drain"
            ),
        ]
        for (json, label) in cases {
            let decoded = try JSONDecoder().decode(
                CoordinatorMessage.self, from: Data(json.utf8))
            switch (decoded, label) {
            case (.groupCommit(let g), "group_commit"):
                XCTAssertEqual(g.groupID, "g1")
                XCTAssertEqual(g.generation, 3)
            case (.groupAbort(let g), "group_abort"):
                XCTAssertEqual(g.reason, "peer_lost")
            case (.groupDrain(let g), "group_drain"):
                XCTAssertEqual(g.reason, "schedule_window_ended")
            default:
                XCTFail("\(label) decoded to the wrong case")
            }
        }
    }

    func testGroupPrepareFrameCarriesTheWholeManifest() throws {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601

        let original = CoordinatorMessage.groupPrepare(
            GroupPrepareMessage(manifest: manifest()))
        let round = try decoder.decode(
            CoordinatorMessage.self, from: try encoder.encode(original))

        guard case .groupPrepare(let g) = round else {
            return XCTFail("expected groupPrepare")
        }
        XCTAssertEqual(g.manifest.groupID, "grp-1")
        XCTAssertEqual(g.manifest.members.count, 2)
        XCTAssertEqual(g.manifest.members[1].sealingKey, "k1")
        XCTAssertEqual(g.manifest.nonce, "nonce-1")
    }

    // MARK: - PREPARE

    func testPrepareVotesYesWhenTheRankCanServe() {
        let loader = DistributedModelLoader(providerID: "p1")
        let (outcome, vote) = DistributedGroupFrameHandler.handleGroupPrepare(
            manifest: manifest(), loader: loader, now: now, capacity: capacity())

        XCTAssertEqual(outcome, .voted(accepted: true, reason: nil))
        XCTAssertTrue(vote.accepted)
        XCTAssertEqual(vote.providerID, "p1")
        XCTAssertEqual(vote.estimatedResidentBytes, 40_000_000_000)
    }

    /// PREPARE must not allocate, and a rank that cannot admit its shard must
    /// say so with a reason rather than failing later at COMMIT.
    func testPrepareVotesNoWithAReasonWhenItCannotAdmit() {
        let loader = DistributedModelLoader(providerID: "p1")
        let (outcome, vote) = DistributedGroupFrameHandler.handleGroupPrepare(
            manifest: manifest(), loader: loader, now: now,
            capacity: capacity(admittable: 10_000_000_000, needed: 40_000_000_000))

        guard case .voted(let accepted, let reason) = outcome else {
            return XCTFail("expected a vote, got \(outcome)")
        }
        XCTAssertFalse(accepted)
        XCTAssertNotNil(reason)
        XCTAssertFalse(vote.accepted)
        XCTAssertNotNil(vote.reason)
        XCTAssertEqual(loader.state, .idle, "PREPARE must not move the lifecycle")
    }

    /// Local enforcement: an expired manifest is refused even though the
    /// coordinator signed and sent it.
    func testPrepareRefusesAnExpiredManifest() {
        let loader = DistributedModelLoader(providerID: "p1")
        let m = manifest()
        let (outcome, vote) = DistributedGroupFrameHandler.handleGroupPrepare(
            manifest: m, loader: loader, now: m.expiresAt.addingTimeInterval(120),
            capacity: capacity())

        guard case .voted(let accepted, _) = outcome, !accepted else {
            return XCTFail("an expired manifest must be refused")
        }
        XCTAssertFalse(vote.accepted)
    }

    func testPrepareRefusesAManifestThatDoesNotNameThisRank() {
        let loader = DistributedModelLoader(providerID: "stranger")
        let (outcome, _) = DistributedGroupFrameHandler.handleGroupPrepare(
            manifest: manifest(), loader: loader, now: now, capacity: capacity())
        guard case .voted(let accepted, _) = outcome, !accepted else {
            return XCTFail("a manifest that does not name this rank must be refused")
        }
    }

    // MARK: - COMMIT

    func testCommitProceedsOnlyForThePreparedGeneration() {
        let prepared = manifest(groupID: "grp-1", generation: 7)

        XCTAssertEqual(
            DistributedGroupFrameHandler.handleGroupCommit(groupID: "grp-1", generation: 7, preparedManifest: prepared),
            .committing)

        // A commit for a generation this rank never prepared would load
        // weights for a formation it never agreed to.
        guard case .ignoredStaleFrame = DistributedGroupFrameHandler.handleGroupCommit(
            groupID: "grp-1", generation: 8, preparedManifest: prepared)
        else { return XCTFail("a mismatched generation must be ignored") }

        guard case .ignoredStaleFrame = DistributedGroupFrameHandler.handleGroupCommit(
            groupID: "other", generation: 7, preparedManifest: prepared)
        else { return XCTFail("a commit for another group must be ignored") }

        guard case .ignoredStaleFrame = DistributedGroupFrameHandler.handleGroupCommit(
            groupID: "grp-1", generation: 7, preparedManifest: nil)
        else { return XCTFail("a commit with no prepared manifest must be ignored") }
    }

    // MARK: - DRAIN

    /// Draining stops admission but must NOT unload: in-flight requests finish.
    func testDrainStopsAdmissionWithoutUnloading() throws {
        let lifecycle = GroupLifecycle()
        for s: GroupState in [.forming, .preparing, .loading, .warming, .ready] {
            try lifecycle.transition(to: s)
        }
        let active = manifest()

        let outcome = DistributedGroupFrameHandler.handleGroupDrain(
            groupID: "grp-1", generation: 1,
            reason: GroupCloseReason.scheduleWindowEnded.rawValue,
            lifecycle: lifecycle, activeManifest: active)

        guard case .draining = outcome else {
            return XCTFail("expected draining, got \(outcome)")
        }
        XCTAssertEqual(lifecycle.state, .draining)
        XCTAssertFalse(lifecycle.acceptsRequests, "a draining group admits nothing")
        XCTAssertTrue(lifecycle.isResident, "draining must not release weights yet")
        XCTAssertEqual(lifecycle.closeReason, .scheduleWindowEnded)
    }

    /// A late frame from a previous formation must not tear down a healthy
    /// group.
    func testStaleDrainIsIgnored() throws {
        let lifecycle = GroupLifecycle()
        for s: GroupState in [.forming, .preparing, .loading, .warming, .ready] {
            try lifecycle.transition(to: s)
        }
        let active = manifest(groupID: "grp-1", generation: 5)

        for (id, gen) in [("grp-1", UInt64(4)), ("other", UInt64(5))] {
            let outcome = DistributedGroupFrameHandler.handleGroupDrain(
                groupID: id, generation: gen, reason: "operator",
                lifecycle: lifecycle, activeManifest: active)
            guard case .ignoredStaleFrame = outcome else {
                return XCTFail("stale drain (\(id),\(gen)) must be ignored, got \(outcome)")
            }
        }
        XCTAssertEqual(lifecycle.state, .ready, "a healthy group must survive stale frames")
    }

    // MARK: - ABORT

    func testAbortTearsDownAndReturnsToIdle() throws {
        let lifecycle = GroupLifecycle()
        let loader = DistributedModelLoader(providerID: "p1", lifecycle: lifecycle)
        for s: GroupState in [.forming, .preparing, .loading] {
            try lifecycle.transition(to: s)
        }

        let outcome = DistributedGroupFrameHandler.handleGroupAbort(
            groupID: "grp-1", generation: 1,
            reason: GroupCloseReason.peerLost.rawValue,
            loader: loader, activeManifest: manifest())

        XCTAssertEqual(outcome, .tornDown(reason: .peerLost))
        XCTAssertEqual(lifecycle.state, .idle)
        XCTAssertFalse(lifecycle.isResident, "abort must release memory")
    }

    func testStaleAbortIsIgnored() throws {
        let lifecycle = GroupLifecycle()
        let loader = DistributedModelLoader(providerID: "p1", lifecycle: lifecycle)
        for s: GroupState in [.forming, .preparing, .loading, .warming, .ready] {
            try lifecycle.transition(to: s)
        }

        let outcome = DistributedGroupFrameHandler.handleGroupAbort(
            groupID: "grp-1", generation: 99, reason: "peer_lost",
            loader: loader, activeManifest: manifest(generation: 1))

        guard case .ignoredStaleFrame = outcome else {
            return XCTFail("a stale abort must be ignored, got \(outcome)")
        }
        XCTAssertEqual(lifecycle.state, .ready, "a healthy group must survive a stale abort")
    }
}

// MARK: - Session load path

extension DistributedGroupFrameTests {

    private func capacitySnapshot() -> DistributedGroupCapacitySnapshot {
        DistributedGroupCapacitySnapshot(
            admittableBytes: 60_000_000_000, estimatedRankBytes: 40_000_000_000,
            freeSlots: 1, collectiveHealthy: true, chipClass: "M5 Max",
            binaryVersion: "0.8.10", protocolVersion: 2,
            unifiedMemoryBytes: 64_000_000_000, attestedIdentity: "attested",
            transportAuthenticated: true)
    }

    private func profile(rank: Int) -> GroupMemberProfile {
        GroupMemberProfile(
            rank: rank, modelPin: "gpt-oss-120b@abc123",
            plan: ParallelPlan(
                groupGeneration: 1, rank: rank, worldSize: 2, tensorDegree: 2,
                expertDegree: 2),
            binaryVersion: "0.8.10", protocolVersion: 2, chipClass: "M5 Max",
            unifiedMemoryBytes: 64_000_000_000, estimatedResidentBytes: 40_000_000_000,
            admittableBytes: 60_000_000_000, freeSlots: 1, collectiveHealthy: true,
            attestedIdentity: "attested", transportAuthenticated: true,
            scheduleStart: 0, scheduleEnd: 100_000)
    }

    /// PREPARE then COMMIT promotes the manifest to active, which is what
    /// authorizes the load.
    func testCommitPromotesThePreparedManifestToActive() {
        let session = DistributedGroupSession(providerID: "p1")
        let m = manifest()

        _ = session.handlePrepare(manifest: m, now: now, capacity: capacitySnapshot())
        XCTAssertEqual(session.preparedManifest?.groupID, "grp-1")
        XCTAssertNil(session.activeManifest, "PREPARE must not activate anything")

        let outcome = session.handleCommit(groupID: "grp-1", generation: 1)
        XCTAssertEqual(outcome, .committing)
        XCTAssertEqual(session.activeManifest?.groupID, "grp-1")
        XCTAssertNil(session.preparedManifest, "the prepared manifest is consumed")
    }

    /// Loading without a committed group is refused: there is nothing to load.
    func testLoadWithoutACommittedGroupIsRefused() {
        let session = DistributedGroupSession(providerID: "p1")
        XCTAssertThrowsError(
            try session.load(
                peerProfile: profile(rank: 0), localProfile: profile(rank: 1),
                votes: [.accept(rank: 0), .accept(rank: 1)],
                requireAuthenticatedTransport: true,
                makeEngine: { throw LoadStub() },
                attachWeights: { _ in },
                makeDriver: { _ in self.stubDriver() })
        )
    }

    /// A load that fails must leave the member IDLE, not half-resident, and
    /// must not report ready.
    func testFailedLoadLeavesTheMemberIdle() {
        let session = DistributedGroupSession(providerID: "p1")
        let m = manifest()
        _ = session.handlePrepare(manifest: m, now: now, capacity: capacitySnapshot())
        _ = session.handleCommit(groupID: "grp-1", generation: 1)

        XCTAssertThrowsError(
            try session.load(
                peerProfile: profile(rank: 0), localProfile: profile(rank: 1),
                votes: [.accept(rank: 0), .accept(rank: 1)],
                requireAuthenticatedTransport: true,
                makeEngine: { throw LoadStub() },
                attachWeights: { _ in },
                makeDriver: { _ in self.stubDriver() })
        )
        XCTAssertEqual(session.state, .idle)
        XCTAssertFalse(session.isResident, "a failed load must release everything")
        XCTAssertNil(session.shard)
    }

    /// A rejected PREPARE must not leave a manifest a later COMMIT could use.
    func testRejectedPrepareLeavesNothingForACommitToUse() {
        let session = DistributedGroupSession(providerID: "p1")
        let m = manifest()

        // Cannot admit: rejected.
        _ = session.handlePrepare(
            manifest: m, now: now,
            capacity: DistributedGroupCapacitySnapshot(
                admittableBytes: 1_000, estimatedRankBytes: 40_000_000_000,
                freeSlots: 1, collectiveHealthy: true, chipClass: "M5 Max",
                binaryVersion: "0.8.10", protocolVersion: 2,
                unifiedMemoryBytes: 64_000_000_000, attestedIdentity: "attested",
                transportAuthenticated: true))
        XCTAssertNil(session.preparedManifest)

        guard case .ignoredStaleFrame = session.handleCommit(groupID: "grp-1", generation: 1)
        else { return XCTFail("a commit after a rejected prepare must be ignored") }
        XCTAssertNil(session.activeManifest)
    }

    /// A provider already holding a shard must refuse a second group: its
    /// memory is committed and accepting would promise it twice.
    func testResidentProviderRefusesANewFormation() throws {
        let lifecycle = GroupLifecycle()
        let loader = DistributedModelLoader(providerID: "p1", lifecycle: lifecycle)
        let session = DistributedGroupSession(providerID: "p1", loader: loader)
        for s: GroupState in [.forming, .preparing, .loading, .warming, .ready] {
            try lifecycle.transition(to: s)
        }
        XCTAssertTrue(session.isResident)

        let (outcome, vote) = session.handlePrepare(
            manifest: manifest(groupID: "grp-2", generation: 2), now: now,
            capacity: capacitySnapshot())
        guard case .voted(let accepted, _) = outcome, !accepted else {
            return XCTFail("a resident provider must refuse a new group")
        }
        XCTAssertFalse(vote.accepted)
    }

    /// Abort clears the shard as well as the manifests, so a re-formation
    /// starts from scratch rather than resuming stale state.
    func testAbortClearsEverything() {
        let session = DistributedGroupSession(providerID: "p1")
        let m = manifest()
        _ = session.handlePrepare(manifest: m, now: now, capacity: capacitySnapshot())
        _ = session.handleCommit(groupID: "grp-1", generation: 1)
        XCTAssertNotNil(session.activeManifest)

        _ = session.handleAbort(groupID: "grp-1", generation: 1, reason: "peer_lost")
        XCTAssertNil(session.activeManifest)
        XCTAssertNil(session.preparedManifest)
        XCTAssertNil(session.shard)
    }

    /// Readiness cannot be reported for a group that was never committed.
    func testMarkReadyRequiresACommittedGroup() {
        let session = DistributedGroupSession(providerID: "p1")
        XCTAssertNil(session.markReady())

        _ = session.handlePrepare(manifest: manifest(), now: now, capacity: capacitySnapshot())
        XCTAssertNil(session.markReady(), "a prepared-but-uncommitted group is not ready")

        _ = session.handleCommit(groupID: "grp-1", generation: 1)
        let ready = session.markReady()
        XCTAssertEqual(ready?.groupID, "grp-1")
        XCTAssertEqual(ready?.providerID, "p1")
    }

    private func stubDriver() -> DistributedRankDriver {
        let (leader, _) = InProcessRankControlChannel.pair()
        return DistributedRankDriver(channel: leader, groupGeneration: 1)
    }
}

private struct LoadStub: Error {}

// MARK: - Identity resolution (regression)

extension DistributedGroupFrameTests {

    /// Regression for the bug this suite previously missed: the provider knows
    /// itself only by its X25519 key, never by the coordinator's provider ID,
    /// so membership MUST be resolved by matching the sealing key.
    ///
    /// The earlier tests all constructed the session with an explicit provider
    /// ID, so they exercised a path ProviderLoop never takes.
    func testManifestMemberIsResolvedBySealingKeyNotProviderID() {
        let mine = "my-sealing-key"
        let m = GroupManifest(
            groupID: "grp-1", generation: 1, modelID: "gpt-oss-120b",
            modelHash: "abc", modelQuantization: "mxfp4",
            members: [
                GroupManifestMember(
                    providerID: "coordinator-side-id-0", rank: 0, sealingKey: "someone-else",
                    codeIdentity: "c0", trustLevel: "hardware"),
                GroupManifestMember(
                    providerID: "coordinator-side-id-1", rank: 1, sealingKey: mine,
                    codeIdentity: "c1", trustLevel: "hardware"),
            ],
            providerBuild: "0.8.10", protocolVersion: 2, mlxRevisions: "m",
            hardwareClass: "M5 Max", osVersion: "26.5.2",
            transportCapability: "authenticated",
            scheduleEnd: now.addingTimeInterval(3600), issuedAt: now,
            expiresAt: now.addingTimeInterval(GroupManifestPolicy.lifetime),
            nonce: "n", signature: "sig")

        // Matching by sealing key finds rank 1, with the coordinator's own ID.
        let matched = m.members.first { $0.sealingKey == mine }
        XCTAssertEqual(matched?.rank, 1)
        XCTAssertEqual(matched?.providerID, "coordinator-side-id-1")

        // The group ID must never be mistaken for a provider ID: that was the
        // bug, and it silently made every membership check fail.
        XCTAssertNil(m.member(m.groupID))
        XCTAssertNil(m.member(""))
    }

    /// A manifest naming neither of this provider's keys is not ours to act on.
    func testManifestWithNoMatchingSealingKeyIsNotOurs() {
        let m = manifest()  // sealing keys k0 / k1
        XCTAssertNil(m.members.first { $0.sealingKey == "a-key-we-do-not-hold" })
    }

    /// A session built with the resolved provider ID accepts the manifest —
    /// the end state the broken resolution could never reach.
    func testSessionBuiltFromResolvedIdentityAcceptsThePrepare() {
        let m = manifest(provider: "resolved-id")
        let resolved = m.members.first { $0.sealingKey == "k1" }
        let session = DistributedGroupSession(
            providerID: try! XCTUnwrap(resolved).providerID)

        let (outcome, vote) = session.handlePrepare(
            manifest: m, now: now, capacity: capacitySnapshot())
        guard case .voted(let accepted, let reason) = outcome, accepted else {
            return XCTFail("resolved identity must accept; got \(outcome)")
        }
        XCTAssertNil(reason)
        XCTAssertTrue(vote.accepted)
        XCTAssertEqual(vote.providerID, "resolved-id")
    }
}
