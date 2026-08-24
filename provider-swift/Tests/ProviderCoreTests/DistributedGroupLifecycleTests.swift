//
//  DistributedGroupLifecycleTests.swift
//  ProviderCoreTests
//
//  Stage 7: a group loads, serves, drains and unloads atomically, and no local
//  policy can independently evict or over-admit one member.
//

import Foundation
import MLXLMCommon
import XCTest

@testable import ProviderCore

final class DistributedGroupLifecycleTests: XCTestCase {

    private func profile(
        rank: Int,
        modelPin: String = "gpt-oss-120b@abc123",
        generation: UInt64 = 1,
        binary: String = "0.8.10",
        proto: Int = 2,
        chip: String = "M5 Max",
        needed: UInt64 = 40_000_000_000,
        admittable: UInt64 = 60_000_000_000,
        slots: Int = 1,
        healthy: Bool = true,
        identity: String = "attested",
        authenticated: Bool = true,
        scheduleStart: Int = 0,
        scheduleEnd: Int = 7200
    ) -> GroupMemberProfile {
        GroupMemberProfile(
            rank: rank, modelPin: modelPin,
            plan: ParallelPlan(
                groupGeneration: generation, rank: rank, worldSize: 2,
                tensorDegree: 2, expertDegree: 2),
            binaryVersion: binary, protocolVersion: proto, chipClass: chip,
            unifiedMemoryBytes: 64_000_000_000,
            estimatedResidentBytes: needed, admittableBytes: admittable,
            freeSlots: slots, collectiveHealthy: healthy,
            attestedIdentity: identity, transportAuthenticated: authenticated,
            scheduleStart: scheduleStart, scheduleEnd: scheduleEnd)
    }

    // MARK: - Lifecycle transitions

    func testHappyPathReachesReadyAndBackToIdle() throws {
        let l = GroupLifecycle()
        XCTAssertEqual(l.state, .idle)
        for s: GroupState in [.forming, .preparing, .loading, .warming, .ready] {
            try l.transition(to: s)
        }
        XCTAssertTrue(l.acceptsRequests)
        XCTAssertTrue(l.isResident)

        try l.transition(to: .draining)
        XCTAssertFalse(l.acceptsRequests, "a draining group must stop accepting work")
        try l.transition(to: .unloading)
        try l.transition(to: .idle)
        XCTAssertEqual(l.state, .idle)
        XCTAssertFalse(l.isResident)
    }

    /// Only a fully ready group may take traffic. Anything else accepting work
    /// is the half-formed-group failure this stage exists to prevent.
    func testOnlyReadyAcceptsRequests() {
        for state in GroupState.allCases {
            XCTAssertEqual(
                state.acceptsRequests, state == .ready,
                "\(state.rawValue) acceptsRequests should be \(state == .ready)")
        }
    }

    func testCannotSkipStraightFromPreparingToReady() throws {
        let l = GroupLifecycle()
        try l.transition(to: .forming)
        try l.transition(to: .preparing)
        XCTAssertThrowsError(try l.transition(to: .ready)) { error in
            guard case GroupLifecycleError.illegalTransition = error else {
                return XCTFail("expected illegalTransition, got \(error)")
            }
        }
    }

    func testFormingBumpsGenerationSoStalePeersCannotRejoin() throws {
        let l = GroupLifecycle(generation: 7)
        try l.transition(to: .forming)
        XCTAssertEqual(l.generation, 8)
        try l.teardown(reason: .operatorRequested)
        try l.transition(to: .forming)
        XCTAssertEqual(l.generation, 9)
    }

    func testFailureFromAnyActiveStateThenTeardown() throws {
        for state: GroupState in [.forming, .preparing, .loading, .warming, .ready] {
            let l = GroupLifecycle()
            for s: GroupState in [.forming, .preparing, .loading, .warming, .ready] {
                try l.transition(to: s)
                if s == state { break }
            }
            l.fail(.peerLost)
            XCTAssertEqual(l.state, .failed)
            XCTAssertEqual(l.closeReason, .peerLost)
            // A failed group must still release memory by the normal route.
            try l.teardown(reason: .peerLost)
            XCTAssertEqual(l.state, .idle)
            XCTAssertFalse(l.isResident)
        }
    }

    /// Schedule expiry is a normal close, not a fault.
    func testScheduleWindowEndedIsANormalCloseReason() throws {
        let l = GroupLifecycle()
        for s: GroupState in [.forming, .preparing, .loading, .warming, .ready] {
            try l.transition(to: s)
        }
        try l.transition(to: .draining, reason: .scheduleWindowEnded)
        XCTAssertEqual(l.closeReason, .scheduleWindowEnded)
        try l.teardown(reason: .scheduleWindowEnded)
        XCTAssertEqual(l.state, .idle)
    }

    // MARK: - Compatibility (PREPARE)

    func testCompatiblePairPasses() {
        XCTAssertTrue(GroupCompatibility.isCompatible(profile(rank: 0), profile(rank: 1)))
    }

    func testEveryIncompatibilityIsReported() {
        // Deliberately break several things at once: an operator should see the
        // whole picture, not just the first failure.
        let a = profile(rank: 0, modelPin: "model-a", binary: "0.8.10", chip: "M5 Max")
        let b = profile(
            rank: 0, modelPin: "model-b", binary: "0.8.9", proto: 1, chip: "M4 Max",
            needed: 90_000_000_000, slots: 0, healthy: false, identity: "",
            authenticated: false, scheduleStart: 100_000, scheduleEnd: 100_100)
        let problems = GroupCompatibility.evaluate(a, b)

        func contains(_ predicate: (GroupIncompatibility) -> Bool) -> Bool {
            problems.contains(where: predicate)
        }
        XCTAssertTrue(contains { if case .modelPinMismatch = $0 { return true }; return false })
        XCTAssertTrue(contains { if case .duplicateRank = $0 { return true }; return false })
        XCTAssertTrue(
            contains { if case .binaryVersionMismatch = $0 { return true }; return false })
        XCTAssertTrue(
            contains { if case .protocolVersionMismatch = $0 { return true }; return false })
        XCTAssertTrue(contains { if case .chipClassMismatch = $0 { return true }; return false })
        XCTAssertTrue(
            contains { if case .insufficientMemory = $0 { return true }; return false })
        XCTAssertTrue(contains { if case .noFreeSlot = $0 { return true }; return false })
        XCTAssertTrue(
            contains { if case .collectiveUnhealthy = $0 { return true }; return false })
        XCTAssertTrue(contains { if case .unattested = $0 { return true }; return false })
        XCTAssertTrue(
            contains { if case .transportNotAuthenticated = $0 { return true }; return false })
        XCTAssertTrue(
            contains { if case .noScheduleOverlap = $0 { return true }; return false })
    }

    /// Collective traffic carries activations and route plans. Without
    /// authenticated encryption a multi-operator group is not permitted.
    func testUnauthenticatedTransportIsRejectedButCanBeWaivedForLabUse() {
        let a = profile(rank: 0, authenticated: false)
        let b = profile(rank: 1, authenticated: false)
        XCTAssertFalse(GroupCompatibility.isCompatible(a, b))
        XCTAssertTrue(
            GroupCompatibility.isCompatible(a, b, requireAuthenticatedTransport: false))
    }

    func testInsufficientMemoryOnOneMemberBlocksTheGroup() {
        let a = profile(rank: 0)
        let b = profile(rank: 1, needed: 70_000_000_000, admittable: 60_000_000_000)
        let problems = GroupCompatibility.evaluate(a, b)
        XCTAssertTrue(
            problems.contains {
                if case .insufficientMemory(let rank, _, _) = $0 { return rank == 1 }
                return false
            })
    }

    func testMismatchedGenerationIsRejected() {
        let problems = GroupCompatibility.evaluate(
            profile(rank: 0, generation: 1), profile(rank: 1, generation: 2))
        XCTAssertTrue(problems.contains { if case .incompletePlan = $0 { return true }; return false })
    }

    // MARK: - Two-phase load

    func testTwoPhaseLoadReachesReady() throws {
        let lifecycle = GroupLifecycle()
        let coordinator = GroupLoadCoordinator(lifecycle: lifecycle)
        var committed = false

        try coordinator.prepare(
            local: profile(rank: 0), peer: profile(rank: 1),
            votes: [.accept(rank: 0), .accept(rank: 1)])
        XCTAssertEqual(coordinator.phase, .prepare)
        XCTAssertFalse(lifecycle.isResident, "PREPARE must not commit memory")

        try coordinator.commit { committed = true }
        XCTAssertTrue(committed)
        try coordinator.markReady(warm: {})
        XCTAssertEqual(coordinator.phase, .ready)
        XCTAssertTrue(lifecycle.acceptsRequests)
    }

    /// The core atomicity property: one rejection means NOBODY loads.
    func testASingleRejectionAbortsBeforeAnyMemoryIsCommitted() throws {
        let lifecycle = GroupLifecycle()
        let coordinator = GroupLoadCoordinator(lifecycle: lifecycle)

        XCTAssertThrowsError(
            try coordinator.prepare(
                local: profile(rank: 0), peer: profile(rank: 1),
                votes: [.accept(rank: 0), .reject(rank: 1, "insufficient memory")])
        ) { error in
            guard case GroupLoadError.peerRejected(let rank, _) = error else {
                return XCTFail("expected peerRejected, got \(error)")
            }
            XCTAssertEqual(rank, 1)
        }
        XCTAssertEqual(coordinator.phase, .aborted)
        XCTAssertEqual(lifecycle.state, .idle)
        XCTAssertFalse(lifecycle.isResident)
    }

    func testMissingVoteIsNotConsent() throws {
        let coordinator = GroupLoadCoordinator(lifecycle: GroupLifecycle())
        XCTAssertThrowsError(
            try coordinator.prepare(
                local: profile(rank: 0), peer: profile(rank: 1),
                votes: [.accept(rank: 0)])  // rank 1 never voted
        )
        XCTAssertEqual(coordinator.phase, .aborted)
    }

    func testIncompatiblePairNeverReachesCommit() throws {
        let lifecycle = GroupLifecycle()
        let coordinator = GroupLoadCoordinator(lifecycle: lifecycle)
        XCTAssertThrowsError(
            try coordinator.prepare(
                local: profile(rank: 0, modelPin: "a"),
                peer: profile(rank: 1, modelPin: "b"),
                votes: [.accept(rank: 0), .accept(rank: 1)])
        )
        XCTAssertThrowsError(try coordinator.commit {})
        XCTAssertEqual(lifecycle.state, .idle)
    }

    /// A commit that throws must unwind to idle, not leave a half-loaded group.
    func testFailedCommitUnwindsToIdle() throws {
        struct Boom: Error {}
        let lifecycle = GroupLifecycle()
        let coordinator = GroupLoadCoordinator(lifecycle: lifecycle)
        try coordinator.prepare(
            local: profile(rank: 0), peer: profile(rank: 1),
            votes: [.accept(rank: 0), .accept(rank: 1)])
        XCTAssertThrowsError(try coordinator.commit { throw Boom() })
        XCTAssertEqual(coordinator.phase, .aborted)
        XCTAssertEqual(lifecycle.state, .idle)
        XCTAssertFalse(lifecycle.isResident)
    }

    func testPhasesCannotBeSkipped() throws {
        let coordinator = GroupLoadCoordinator(lifecycle: GroupLifecycle())
        XCTAssertThrowsError(try coordinator.commit {}) { error in
            guard case GroupLoadError.phaseOutOfOrder = error else {
                return XCTFail("expected phaseOutOfOrder, got \(error)")
            }
        }
    }

    // MARK: - Slot policy

    /// A resident shard consumes the provider: no co-residency, no LRU
    /// eviction, because releasing it is a group decision.
    func testResidentShardTakesTheWholeProvider() {
        let resident = DistributedSlotPolicy(
            rank: 0, isResident: true, groupAcceptsRequests: true)
        XCTAssertEqual(resident.effectiveMaxModelSlots(configured: 4), 1)
        XCTAssertFalse(resident.allowsLoading(unrelatedModel: true))
        XCTAssertTrue(resident.allowsLoading(unrelatedModel: false))
        XCTAssertFalse(resident.allowsLocalEviction(ofShard: true))

        let free = DistributedSlotPolicy(
            rank: 0, isResident: false, groupAcceptsRequests: false)
        XCTAssertEqual(free.effectiveMaxModelSlots(configured: 4), 4)
        XCTAssertTrue(free.allowsLoading(unrelatedModel: true))
    }

    /// Counting both members would let the coordinator over-admit by 2x.
    func testOnlyRankZeroAdvertisesCapacity() {
        let r0 = DistributedSlotPolicy(rank: 0, isResident: true, groupAcceptsRequests: true)
        let r1 = DistributedSlotPolicy(rank: 1, isResident: true, groupAcceptsRequests: true)
        XCTAssertEqual(r0.advertisedCapacity(groupCapacity: 8), 8)
        XCTAssertEqual(r1.advertisedCapacity(groupCapacity: 8), 0)
        XCTAssertTrue(r0.ownsIdleTimeout)
        XCTAssertFalse(r1.ownsIdleTimeout, "two idle timers would race")
    }

    func testNotReadyGroupAdvertisesNoCapacity() {
        let r0 = DistributedSlotPolicy(rank: 0, isResident: true, groupAcceptsRequests: false)
        XCTAssertEqual(r0.advertisedCapacity(groupCapacity: 8), 0)
    }

    // MARK: - Schedule lease

    func testDrainBeginsBeforeTheWindowCloses() {
        let lease = DistributedScheduleLease(
            startEpochSeconds: 0, endEpochSeconds: 1000, drainLeadSeconds: 120)
        XCTAssertTrue(lease.isInsideWindow(at: 500))
        XCTAssertFalse(lease.shouldBeginDrain(at: 500))
        XCTAssertTrue(lease.shouldBeginDrain(at: 880))
        XCTAssertFalse(lease.isInsideWindow(at: 1000))
        XCTAssertEqual(lease.closeReason, .scheduleWindowEnded)
    }

    func testScheduleOverlapComputation() {
        let a = DistributedScheduleLease(startEpochSeconds: 0, endEpochSeconds: 1000)
        let b = DistributedScheduleLease(startEpochSeconds: 800, endEpochSeconds: 2000)
        XCTAssertEqual(a.overlapSeconds(with: b), 200)
        let disjoint = DistributedScheduleLease(
            startEpochSeconds: 5000, endEpochSeconds: 6000)
        XCTAssertEqual(a.overlapSeconds(with: disjoint), 0)
    }
}
