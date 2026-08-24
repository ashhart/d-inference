//
//  DistributedRankDriverTests.swift
//  ProviderCoreTests
//
//  Stage 6: one authoritative execution order across two ranks, with rank 0
//  owning sampling and external output.
//

import Foundation
import MLXLMCommon
import XCTest

@testable import ProviderCore

final class DistributedRankDriverTests: XCTestCase {

    private let generation: UInt64 = 42
    private let timeout: UInt64 = 2_000_000_000

    private func plan(
        step: UInt64, ids: [String] = ["r1", "r2"], generation: UInt64? = nil,
        mode: DistributedStepPlan.Mode = .decode
    ) -> DistributedStepPlan {
        DistributedStepPlan(
            groupGeneration: generation ?? self.generation,
            engineStep: step,
            mode: mode,
            orderedRequestIDs: ids,
            sequenceLengths: ids.map { _ in 1 },
            cachePositions: ids.enumerated().map { i, _ in i },
            inputLayoutSHA256: "layout-\(step)",
            batchDigest: "digest-\(step)")
    }

    private func makePair() -> (DistributedRankDriver, DistributedRankDriver) {
        let (l, f) = InProcessRankControlChannel.pair()
        return (
            DistributedRankDriver(channel: l, groupGeneration: generation),
            DistributedRankDriver(channel: f, groupGeneration: generation)
        )
    }

    /// Runs the follower on a background thread so leader and follower can
    /// rendezvous the way they do in a real group.
    private func runFollower(
        _ follower: DistributedRankDriver,
        steps: Int,
        verifyLayout: @escaping (DistributedStepPlan) -> Bool = { _ in true },
        onStep: @escaping (DistributedStepPlan, DistributedSampledTokens) -> Void = { _, _ in }
    ) -> (thread: DispatchGroup, error: () -> Error?) {
        let group = DispatchGroup()
        let box = ErrorBox()
        group.enter()
        DispatchQueue.global().async {
            defer { group.leave() }
            do {
                for _ in 0 ..< steps {
                    let (p, t) = try follower.followStep(
                        timeoutNanoseconds: self.timeout,
                        verifyLayout: { verifyLayout($0) },
                        execute: { _ in })
                    onStep(p, t)
                }
            } catch {
                box.value = error
            }
        }
        return (group, { box.value })
    }

    // MARK: - Roles

    func testRolesDeriveFromRank() {
        XCTAssertEqual(RankRole(rank: 0), .leader)
        XCTAssertEqual(RankRole(rank: 1), .follower)
    }

    /// A follower must never sample or publish a plan -- that is the whole
    /// point of a single authority.
    func testFollowerCannotLeadAndLeaderCannotFollow() throws {
        let (leader, follower) = makePair()

        XCTAssertThrowsError(
            try follower.leadStep(plan: plan(step: 0), execute: { _ in }, sample: { _ in [1, 2] })
        ) { error in
            guard case RankControlError.wrongRole(let expected, let actual) = error else {
                return XCTFail("expected wrongRole, got \(error)")
            }
            XCTAssertEqual(expected, .leader)
            XCTAssertEqual(actual, .follower)
        }

        XCTAssertThrowsError(
            try leader.followStep(
                timeoutNanoseconds: 1_000_000, verifyLayout: { _ in true }, execute: { _ in })
        )
    }

    // MARK: - Happy path

    func testLeaderAndFollowerAdvanceTheSameSteps() throws {
        let (leader, follower) = makePair()
        let received = ReceivedBox()

        let (group, followerError) = runFollower(follower, steps: 4, onStep: { p, t in
            received.append(step: p.engineStep, tokens: t.tokenIDs)
        })

        var executed: [UInt64] = []
        for i in UInt64(0) ..< 4 {
            try leader.leadStep(
                plan: plan(step: i),
                execute: { executed.append($0.engineStep) },
                sample: { _ in [Int32(100 + Int(i)), Int32(200 + Int(i))] })
        }

        XCTAssertEqual(group.wait(timeout: .now() + 5), DispatchTimeoutResult.success)
        XCTAssertNil(followerError())
        XCTAssertEqual(executed, [0, 1, 2, 3])
        XCTAssertEqual(received.steps, [0, 1, 2, 3])
        XCTAssertEqual(received.tokens, [[100, 200], [101, 201], [102, 202], [103, 203]])
        XCTAssertEqual(leader.lastAcceptedStep, 3)
        XCTAssertEqual(follower.lastAcceptedStep, 3)
    }

    /// The follower's tokens must be the leader's, not independently derived.
    func testFollowerReceivesLeaderTokensVerbatim() throws {
        let (leader, follower) = makePair()
        let received = ReceivedBox()
        let (group, followerError) = runFollower(follower, steps: 1, onStep: { _, t in
            received.append(step: 0, tokens: t.tokenIDs)
        })

        try leader.leadStep(
            plan: plan(step: 0), execute: { _ in }, sample: { _ in [7, 9] })

        XCTAssertEqual(group.wait(timeout: .now() + 5), DispatchTimeoutResult.success)
        XCTAssertNil(followerError())
        XCTAssertEqual(received.tokens, [[7, 9]])
    }

    // MARK: - Divergence detection

    /// A follower that composed a different batch must refuse BEFORE executing.
    func testFollowerRefusesAPlanItCannotMatch() throws {
        let (leader, follower) = makePair()
        let executedOnFollower = FlagBox()

        let group = DispatchGroup()
        let box = ErrorBox()
        let waitFor = timeout
        group.enter()
        DispatchQueue.global().async {
            defer { group.leave() }
            do {
                _ = try follower.followStep(
                    timeoutNanoseconds: waitFor,
                    verifyLayout: { _ in false },  // local batch disagrees
                    execute: { _ in executedOnFollower.set() })
            } catch {
                box.value = error
            }
        }

        try leader.leadStep(plan: plan(step: 0), execute: { _ in }, sample: { _ in [1, 2] })
        XCTAssertEqual(group.wait(timeout: .now() + 5), DispatchTimeoutResult.success)

        guard let raised = box.value as? DistributedStepError,
            case .layoutMismatch = raised
        else {
            return XCTFail("expected layoutMismatch, got \(String(describing: box.value))")
        }
        XCTAssertFalse(executedOnFollower.isSet, "must refuse before issuing any collective")
        XCTAssertTrue(follower.isAborted)
    }

    /// A leader that skips a step poisons itself rather than publishing a plan
    /// the follower could never reconcile.
    func testLeaderCannotSkipAStep() throws {
        let (leader, _) = makePair()
        try leader.leadStep(plan: plan(step: 0), execute: { _ in }, sample: { _ in [1, 2] })
        XCTAssertThrowsError(
            try leader.leadStep(plan: plan(step: 2), execute: { _ in }, sample: { _ in [1, 2] })
        ) { error in
            guard case DistributedStepError.stepOutOfOrder = error else {
                return XCTFail("expected stepOutOfOrder, got \(error)")
            }
        }
        XCTAssertTrue(leader.isAborted)
    }

    func testStalePlanGenerationIsRejectedByFollower() throws {
        let (leaderChannel, followerChannel) = InProcessRankControlChannel.pair()
        let follower = DistributedRankDriver(
            channel: followerChannel, groupGeneration: generation)

        // A plan from a previous group formation.
        try leaderChannel.publish(plan: plan(step: 0, generation: generation - 1))

        XCTAssertThrowsError(
            try follower.followStep(
                timeoutNanoseconds: timeout, verifyLayout: { _ in true }, execute: { _ in })
        ) { error in
            guard case DistributedStepError.staleGeneration = error else {
                return XCTFail("expected staleGeneration, got \(error)")
            }
        }
        XCTAssertTrue(follower.isAborted)
    }

    /// Sampling that does not cover the plan's rows must be caught on the
    /// leader, before it reaches the follower.
    func testLeaderRejectsSampledTokenCountMismatch() throws {
        let (leader, _) = makePair()
        XCTAssertThrowsError(
            try leader.leadStep(
                plan: plan(step: 0, ids: ["a", "b", "c"]),
                execute: { _ in },
                sample: { _ in [1, 2] })  // three rows, two tokens
        )
    }

    // MARK: - Liveness

    /// The failure this design exists to prevent: a rank waiting forever.
    func testFollowerTimesOutRatherThanHangingWhenLeaderIsSilent() throws {
        let (_, follower) = makePair()
        let started = Date()
        XCTAssertThrowsError(
            try follower.followStep(
                timeoutNanoseconds: 200_000_000,  // 200ms
                verifyLayout: { _ in true }, execute: { _ in })
        ) { error in
            guard case RankControlError.timedOut = error else {
                return XCTFail("expected timedOut, got \(error)")
            }
        }
        XCTAssertLessThan(Date().timeIntervalSince(started), 3.0)
    }

    func testClosedChannelFailsPendingWaitsPromptly() throws {
        let (leaderChannel, followerChannel) = InProcessRankControlChannel.pair()
        let follower = DistributedRankDriver(
            channel: followerChannel, groupGeneration: generation)

        DispatchQueue.global().asyncAfter(deadline: .now() + 0.1) {
            leaderChannel.close()
        }

        let started = Date()
        XCTAssertThrowsError(
            try follower.followStep(
                timeoutNanoseconds: 10_000_000_000,  // 10s; close must win
                verifyLayout: { _ in true }, execute: { _ in })
        ) { error in
            guard case RankControlError.channelClosed = error else {
                return XCTFail("expected channelClosed, got \(error)")
            }
        }
        XCTAssertLessThan(Date().timeIntervalSince(started), 3.0)
    }

    // MARK: - Lifecycle

    func testLifecycleCommandsMirrorToPeer() throws {
        let (leader, follower) = makePair()
        try leader.issue(.admit)
        try leader.issue(.prefill)
        XCTAssertNoThrow(try follower.drainPeerCommands())
        XCTAssertFalse(follower.isAborted)
    }

    func testIllegalLifecycleTransitionAborts() throws {
        let (leader, _) = makePair()
        try leader.issue(.admit)
        try leader.issue(.drain)
        XCTAssertThrowsError(try leader.issue(.admit))
        XCTAssertTrue(leader.isAborted)
    }

    func testAbortStopsFurtherSteps() throws {
        let (leader, _) = makePair()
        try leader.leadStep(plan: plan(step: 0), execute: { _ in }, sample: { _ in [1, 2] })
        leader.abort()
        XCTAssertThrowsError(
            try leader.leadStep(plan: plan(step: 1), execute: { _ in }, sample: { _ in [1, 2] })
        )
    }
}

// MARK: - Helpers

private final class FlagBox: @unchecked Sendable {
    private let lock = NSLock()
    private var flag = false
    var isSet: Bool { lock.withLock { flag } }
    func set() { lock.withLock { flag = true } }
}

private final class ErrorBox: @unchecked Sendable {
    private let lock = NSLock()
    private var _value: Error?
    var value: Error? {
        get { lock.withLock { _value } }
        set { lock.withLock { _value = newValue } }
    }
}

private final class ReceivedBox: @unchecked Sendable {
    private let lock = NSLock()
    private var _steps: [UInt64] = []
    private var _tokens: [[Int32]] = []
    var steps: [UInt64] { lock.withLock { _steps } }
    var tokens: [[Int32]] { lock.withLock { _tokens } }
    func append(step: UInt64, tokens: [Int32]) {
        lock.withLock {
            _steps.append(step)
            _tokens.append(tokens)
        }
    }
}
