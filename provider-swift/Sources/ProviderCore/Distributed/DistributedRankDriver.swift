//
//  DistributedRankDriver.swift
//  ProviderCore
//
//  Stage 6: drives one rank through one engine step in the required order.
//
//      leader                              follower
//      ------                              --------
//      compose batch (CBv2)
//      publish plan            ------->    receive plan
//      verify own layout                   verify local layout matches
//      execute step                        execute step
//      sample                              (never samples)
//      publish tokens          ------->    receive tokens
//      apply tokens                        apply tokens
//      stream output                       (no external output)
//
//  There is no second scheduler here. The leader's batch decision comes from
//  ContinuousBatchingV2; this type only publishes it, enforces ordering, and
//  makes the follower refuse to execute anything it cannot match.
//

import Foundation
import MLXLMCommon

/// Drives a single rank through the step protocol.
///
/// Generic over the execution and sampling closures so it can be tested
/// without an engine, and so the engine integration stays a thin adapter
/// rather than an inheritance relationship.
public final class DistributedRankDriver: @unchecked Sendable {
    public let role: RankRole
    private let channel: any RankControlChannel
    private let sequencer: DistributedStepSequencer

    public init(
        channel: any RankControlChannel,
        groupGeneration: UInt64
    ) {
        self.role = channel.role
        self.channel = channel
        self.sequencer = DistributedStepSequencer(groupGeneration: groupGeneration)
    }

    public var isAborted: Bool { sequencer.isAborted }
    public var lastAcceptedStep: UInt64? { sequencer.acceptedStep }

    /// Leader: publish a plan, execute it, sample, and distribute the tokens.
    ///
    /// - Parameters:
    ///   - plan: the batch ContinuousBatchingV2 composed for this step.
    ///   - execute: runs the model forward for the step.
    ///   - sample: produces one token per row. Leader-only by construction.
    @discardableResult
    public func leadStep(
        plan: DistributedStepPlan,
        execute: (DistributedStepPlan) throws -> Void,
        sample: (DistributedStepPlan) throws -> [Int32]
    ) throws -> DistributedSampledTokens {
        guard role == .leader else {
            throw RankControlError.wrongRole(expected: .leader, actual: role)
        }
        // Ordering is enforced on the leader too: a leader that skipped a step
        // would publish a plan the follower must reject anyway.
        try sequencer.accept(plan)
        try channel.publish(plan: plan)

        try execute(plan)

        let ids = try sample(plan)
        let tokens = DistributedSampledTokens(
            groupGeneration: plan.groupGeneration,
            engineStep: plan.engineStep,
            tokenIDs: ids)
        try tokens.validate(against: plan)
        try channel.publish(tokens: tokens)
        return tokens
    }

    /// Follower: receive the next plan, verify it against locally composed
    /// state, execute it, and receive the authoritative tokens.
    ///
    /// - Parameter verifyLayout: returns the follower's own view of the batch
    ///   layout. If it disagrees with the leader's plan the step is refused
    ///   BEFORE any collective is issued -- afterwards the ranks are already
    ///   mismatched and the failure becomes a hang.
    @discardableResult
    public func followStep(
        timeoutNanoseconds: UInt64,
        verifyLayout: (DistributedStepPlan) throws -> Bool,
        execute: (DistributedStepPlan) throws -> Void
    ) throws -> (plan: DistributedStepPlan, tokens: DistributedSampledTokens) {
        guard role == .follower else {
            throw RankControlError.wrongRole(expected: .follower, actual: role)
        }
        let plan = try channel.nextPlan(timeoutNanoseconds: timeoutNanoseconds)
        try sequencer.accept(plan)

        guard try verifyLayout(plan) else {
            sequencer.abort()
            throw DistributedStepError.layoutMismatch(
                expected: plan.inputLayoutSHA256, local: "local layout differs")
        }

        try execute(plan)

        let tokens = try channel.tokens(
            forStep: plan.engineStep, timeoutNanoseconds: timeoutNanoseconds)
        do {
            try tokens.validate(against: plan)
        } catch {
            sequencer.abort()
            throw error
        }
        return (plan, tokens)
    }

    /// Record a lifecycle command locally and mirror it to the peer.
    public func issue(_ command: DistributedGroupCommand) throws {
        try sequencer.accept(command)
        try channel.publish(command: command)
    }

    /// Apply lifecycle commands received from the peer.
    public func drainPeerCommands() throws {
        for command in channel.pendingCommands() {
            try sequencer.accept(command)
        }
    }

    /// Poison this rank and tell the peer.
    public func abort() {
        sequencer.abort()
        try? channel.publish(command: .abort)
        channel.close()
    }
}
