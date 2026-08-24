//
//  DistributedModelLoadingTests.swift
//  ProviderCoreTests
//
//  Stage 7: a provider accepts a manifest, votes before allocating, loads its
//  own shard atomically, and returns to idle on any failure.
//

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import XCTest

@testable import ProviderCore

final class DistributedModelLoadingTests: XCTestCase {

    private let now = Date(timeIntervalSince1970: 1_800_000_000)

    private func manifest(
        generation: UInt64 = 1,
        members: [(id: String, rank: Int)] = [("p0", 0), ("p1", 1)],
        issued: Date? = nil,
        scheduleHours: Double = 4
    ) -> GroupManifest {
        let issuedAt = issued ?? now
        return GroupManifest(
            groupID: "grp-1",
            generation: generation,
            modelID: "gpt-oss-120b",
            modelHash: "abc123",
            modelQuantization: "mxfp4",
            members: members.map {
                GroupManifestMember(
                    providerID: $0.id, rank: $0.rank, sealingKey: "key-" + $0.id,
                    codeIdentity: "code-" + $0.id, trustLevel: "hardware")
            },
            providerBuild: "0.8.10",
            protocolVersion: 2,
            mlxRevisions: "mlx=abc",
            hardwareClass: "M5 Max",
            osVersion: "26.5.2",
            transportCapability: "authenticated",
            scheduleEnd: issuedAt.addingTimeInterval(scheduleHours * 3600),
            issuedAt: issuedAt,
            expiresAt: issuedAt.addingTimeInterval(GroupManifestPolicy.lifetime),
            nonce: "nonce-1",
            signature: "sig")
    }

    private func evaluate(
        _ loader: DistributedModelLoader,
        manifest m: GroupManifest,
        admittable: UInt64 = 60_000_000_000,
        needed: UInt64 = 40_000_000_000,
        at when: Date? = nil
    ) throws -> GroupMemberProfile {
        try loader.evaluate(
            manifest: m,
            now: when ?? now,
            admittableBytes: admittable,
            estimatedRankBytes: needed,
            freeSlots: 1,
            collectiveHealthy: true,
            chipClass: "M5 Max",
            binaryVersion: "0.8.10",
            protocolVersion: 2,
            unifiedMemoryBytes: 64_000_000_000,
            attestedIdentity: "attested",
            transportAuthenticated: true)
    }

    // MARK: - Manifest evaluation

    func testAcceptsAValidManifestAndDerivesTheRankPlan() throws {
        let loader = DistributedModelLoader(providerID: "p1")
        let profile = try evaluate(loader, manifest: manifest())

        XCTAssertEqual(profile.rank, 1)
        XCTAssertEqual(profile.plan.rank, 1)
        XCTAssertEqual(profile.plan.groupGeneration, 1)
        XCTAssertEqual(profile.modelPin, "gpt-oss-120b@abc123")
        XCTAssertNoThrow(try profile.plan.validateV1())
    }

    /// A member enforces the manifest itself. Trusting it because it arrived
    /// over an authenticated channel would defeat the point of signing it.
    func testRefusesAnExpiredManifest(  ) throws {
        let loader = DistributedModelLoader(providerID: "p1")
        let m = manifest()
        let late = m.expiresAt.addingTimeInterval(GroupManifestPolicy.clockSkew + 60)

        XCTAssertThrowsError(try evaluate(loader, manifest: m, at: late)) { error in
            guard case DistributedLoadError.manifestRejected = error else {
                return XCTFail("expected manifestRejected, got \(error)")
            }
        }
    }

    /// Joining a group it was never named in is exactly what the binding
    /// exists to prevent.
    func testRefusesAManifestThatDoesNotNameThisProvider() throws {
        let loader = DistributedModelLoader(providerID: "stranger")
        XCTAssertThrowsError(try evaluate(loader, manifest: manifest()))
    }

    /// Admission is checked BEFORE any allocation, so an impossible load never
    /// starts.
    func testRefusesWhenTheRankCannotAdmitItsShard() throws {
        let loader = DistributedModelLoader(providerID: "p0")
        XCTAssertThrowsError(
            try evaluate(
                loader, manifest: manifest(), admittable: 20_000_000_000,
                needed: 40_000_000_000)
        ) { error in
            guard case DistributedLoadError.admissionRefused(let needed, let admittable) = error
            else { return XCTFail("expected admissionRefused, got \(error)") }
            XCTAssertEqual(needed, 40_000_000_000)
            XCTAssertEqual(admittable, 20_000_000_000)
        }
        XCTAssertEqual(loader.state, .idle, "a refused evaluation must not move the lifecycle")
    }

    func testVotesCarryTheEstimateAndTheRejectionReason() throws {
        let loader = DistributedModelLoader(providerID: "p1")
        let m = manifest()
        let profile = try evaluate(loader, manifest: m)

        let accept = loader.prepareVote(manifest: m, profile: profile)
        XCTAssertTrue(accept.accepted)
        XCTAssertEqual(accept.providerID, "p1")
        XCTAssertEqual(accept.estimatedResidentBytes, 40_000_000_000)
        XCTAssertEqual(accept.type, DistributedGroupMessageType.prepareVote)

        let reject = loader.rejectionVote(manifest: m, reason: "collective unhealthy")
        XCTAssertFalse(reject.accepted)
        XCTAssertEqual(reject.reason, "collective unhealthy")
    }

    // MARK: - Two-phase load

    /// Helper producing a build without touching real weights or a tokenizer.
    private func stubBuild() throws -> EngineV2Factory.DistributedEngineBuild {
        throw StubEngineUnavailable()
    }

    /// The atomicity property: PREPARE must not allocate, and a rejection must
    /// leave the member idle.
    func testRejectedPrepareNeverReachesTheEngineBuild() throws {
        let loader = DistributedModelLoader(providerID: "p0")
        let m = manifest()
        let local = try evaluate(loader, manifest: m)
        var peer = try DistributedModelLoader(providerID: "p1")
            .evaluate(
                manifest: m, now: now, admittableBytes: 60_000_000_000,
                estimatedRankBytes: 40_000_000_000, freeSlots: 1, collectiveHealthy: true,
                chipClass: "M5 Max", binaryVersion: "0.8.10", protocolVersion: 2,
                unifiedMemoryBytes: 64_000_000_000, attestedIdentity: "attested",
                transportAuthenticated: true)
        _ = peer

        var engineBuilt = false
        XCTAssertThrowsError(
            try loader.load(
                manifest: m, localProfile: local, peerProfile: peer,
                votes: [.accept(rank: 0), .reject(rank: 1, "insufficient memory")],
                requireAuthenticatedTransport: true,
                makeEngine: {
                    engineBuilt = true
                    return try self.stubBuild()
                },
                attachWeights: { _ in },
                makeDriver: { _ in self.makeDriver() })
        )
        XCTAssertFalse(engineBuilt, "a rejected PREPARE must not build an engine")
        XCTAssertEqual(loader.state, .idle)
        XCTAssertFalse(loader.groupLifecycle.isResident)
    }

    /// An engine build that fails inside COMMIT must unwind to idle rather
    /// than leaving the member half-resident.
    func testFailedCommitUnwindsToIdle() throws {
        let loader = DistributedModelLoader(providerID: "p0")
        let m = manifest()
        let local = try evaluate(loader, manifest: m)
        let peer = try DistributedModelLoader(providerID: "p1")
            .evaluate(
                manifest: m, now: now, admittableBytes: 60_000_000_000,
                estimatedRankBytes: 40_000_000_000, freeSlots: 1, collectiveHealthy: true,
                chipClass: "M5 Max", binaryVersion: "0.8.10", protocolVersion: 2,
                unifiedMemoryBytes: 64_000_000_000, attestedIdentity: "attested",
                transportAuthenticated: true)

        XCTAssertThrowsError(
            try loader.load(
                manifest: m, localProfile: local, peerProfile: peer,
                votes: [.accept(rank: 0), .accept(rank: 1)],
                requireAuthenticatedTransport: true,
                makeEngine: { try self.stubBuild() },
                attachWeights: { _ in },
                makeDriver: { _ in self.makeDriver() })
        )
        XCTAssertEqual(loader.state, .idle)
        XCTAssertFalse(loader.groupLifecycle.isResident)
    }

    /// Incompatible members must be caught at PREPARE, before allocation.
    func testIncompatiblePeerIsRejectedAtPrepare() throws {
        let loader = DistributedModelLoader(providerID: "p0")
        let m = manifest()
        let local = try evaluate(loader, manifest: m)

        // Peer on a different chip class: one rank would be a permanent
        // straggler and the whole step would run at its pace.
        var mismatched = local
        mismatched = GroupMemberProfile(
            rank: 1, modelPin: local.modelPin,
            plan: ParallelPlan(
                groupGeneration: 1, rank: 1, worldSize: 2, tensorDegree: 2, expertDegree: 2),
            binaryVersion: "0.8.10", protocolVersion: 2, chipClass: "M3 Max",
            unifiedMemoryBytes: 64_000_000_000, estimatedResidentBytes: 40_000_000_000,
            admittableBytes: 60_000_000_000, freeSlots: 1, collectiveHealthy: true,
            attestedIdentity: "attested", transportAuthenticated: true,
            scheduleStart: local.scheduleStart, scheduleEnd: local.scheduleEnd)

        var engineBuilt = false
        XCTAssertThrowsError(
            try loader.load(
                manifest: m, localProfile: local, peerProfile: mismatched,
                votes: [.accept(rank: 0), .accept(rank: 1)],
                requireAuthenticatedTransport: true,
                makeEngine: {
                    engineBuilt = true
                    return try self.stubBuild()
                },
                attachWeights: { _ in },
                makeDriver: { _ in self.makeDriver() })
        )
        XCTAssertFalse(engineBuilt)
        XCTAssertEqual(loader.state, .idle)
    }

    // MARK: - Teardown

    func testUnloadReturnsToIdleWithTheGivenReason() throws {
        let lifecycle = GroupLifecycle()
        let loader = DistributedModelLoader(providerID: "p0", lifecycle: lifecycle)
        for s: GroupState in [.forming, .preparing, .loading, .warming, .ready] {
            try lifecycle.transition(to: s)
        }
        XCTAssertTrue(lifecycle.isResident)

        try loader.unload(reason: .scheduleWindowEnded)
        XCTAssertEqual(loader.state, .idle)
        XCTAssertFalse(lifecycle.isResident)
    }

    /// A failed group must release memory by the same route a healthy drain
    /// uses, so the teardown path is exercised on every failure.
    func testAbortReleasesMemoryThroughTheNormalTeardown() throws {
        let lifecycle = GroupLifecycle()
        let loader = DistributedModelLoader(providerID: "p0", lifecycle: lifecycle)
        for s: GroupState in [.forming, .preparing, .loading] {
            try lifecycle.transition(to: s)
        }
        loader.abort(reason: .collectiveFailure)
        XCTAssertEqual(loader.state, .idle)
        XCTAssertFalse(lifecycle.isResident)
    }

    // MARK: - Capacity arithmetic

    /// Sharding halves the WEIGHTS, not the activation reserve.
    func testRankKVCapacityLeavesRoomForWeightsAndReserve() {
        let capacity = EngineV2Factory.distributedKVBytesCapacity(
            admittableBytes: 60_000_000_000,
            rankWeightBytes: 31_500_000_000,
            activationReserveBytes: 5_900_000_000)
        XCTAssertEqual(capacity, 22_600_000_000)

        // A rank that cannot even hold its weights has no KV budget, not a
        // negative one.
        XCTAssertEqual(
            EngineV2Factory.distributedKVBytesCapacity(
                admittableBytes: 10_000_000_000,
                rankWeightBytes: 31_500_000_000,
                activationReserveBytes: 5_900_000_000),
            0)
    }

    /// Counting both members would tell the coordinator the pair can run twice
    /// the work it can.
    func testOnlyTheLeaderAdvertisesGroupCapacity() {
        XCTAssertEqual(
            EngineV2Factory.distributedAdvertisedCapacity(
                rank: 0, groupCapacity: 8, groupIsReady: true), 8)
        XCTAssertEqual(
            EngineV2Factory.distributedAdvertisedCapacity(
                rank: 1, groupCapacity: 8, groupIsReady: true), 0)
        XCTAssertEqual(
            EngineV2Factory.distributedAdvertisedCapacity(
                rank: 0, groupCapacity: 8, groupIsReady: false), 0)
    }

    // MARK: - Helpers

    private func makeDriver() -> DistributedRankDriver {
        let (leader, _) = InProcessRankControlChannel.pair()
        return DistributedRankDriver(channel: leader, groupGeneration: 1)
    }
}

private struct StubEngineUnavailable: Error {}
