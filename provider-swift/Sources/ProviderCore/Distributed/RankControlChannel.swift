//
//  RankControlChannel.swift
//  ProviderCore
//
//  Stage 6: the CONTROL plane between two ranks of a TP+EP group.
//
//  This is not the tensor path. Tensors move through the MLX collective layer
//  inside the model graph; what moves here is small, ordered, host-side
//  metadata -- which requests are in the batch, in what order, and which
//  tokens rank 0 sampled.
//
//  Keeping the two planes separate matters. The collective layer must stay
//  lazy and never host-sync; the control plane is inherently host-side and
//  ordered. Mixing them would drag a host readback into the step loop.
//
//  Every operation is deadline-bounded. A rank that waits forever for a peer
//  is the failure mode this whole design exists to prevent.
//

import Foundation
import MLXLMCommon

/// Which side of the group this process is.
public enum RankRole: String, Sendable, Equatable {
    /// Composes batches, samples, and streams output. Exactly one per group.
    case leader
    /// Executes the leader's plan. Produces no external output.
    case follower

    public init(rank: Int) { self = rank == 0 ? .leader : .follower }
}

public enum RankControlError: Error, Sendable, Equatable, CustomStringConvertible {
    case timedOut(waitingFor: String, afterNanoseconds: UInt64)
    case channelClosed
    case wrongRole(expected: RankRole, actual: RankRole)

    public var description: String {
        switch self {
        case .timedOut(let what, let ns):
            return "timed out waiting for \(what) after \(ns / 1_000_000) ms"
        case .channelClosed:
            return "rank control channel closed"
        case .wrongRole(let expected, let actual):
            return "operation requires \(expected.rawValue) rank, this rank is \(actual.rawValue)"
        }
    }
}

/// Ordered, deadline-bounded control transport between the ranks of a group.
///
/// Implementations must never block indefinitely: every receive takes a
/// deadline and throws ``RankControlError/timedOut(waitingFor:afterNanoseconds:)``
/// rather than parking a rank forever.
public protocol RankControlChannel: Sendable {
    var role: RankRole { get }

    /// Leader: publish the next step plan.
    func publish(plan: DistributedStepPlan) throws
    /// Follower: wait for the next step plan.
    func nextPlan(timeoutNanoseconds: UInt64) throws -> DistributedStepPlan

    /// Leader: publish the tokens it sampled for a step.
    func publish(tokens: DistributedSampledTokens) throws
    /// Follower: wait for the tokens belonging to `engineStep`.
    func tokens(forStep engineStep: UInt64, timeoutNanoseconds: UInt64) throws
        -> DistributedSampledTokens

    /// Either rank: publish a lifecycle command.
    func publish(command: DistributedGroupCommand) throws
    /// Either rank: drain any commands received since the last call.
    func pendingCommands() -> [DistributedGroupCommand]

    /// Stop the channel; every pending and future wait fails immediately.
    func close()
}

/// In-process paired channel.
///
/// Used by tests and by a single-process two-rank harness. A real deployment
/// carries the same messages over the provider's existing transport; the
/// protocol above is what the engine depends on, so swapping the carrier does
/// not touch the engine.
public final class InProcessRankControlChannel: RankControlChannel, @unchecked Sendable {
    /// Shared mailbox between the two endpoints.
    private final class Mailbox: @unchecked Sendable {
        let condition = NSCondition()
        var plans: [DistributedStepPlan] = []
        var tokens: [UInt64: DistributedSampledTokens] = [:]
        var commands: [DistributedGroupCommand] = []
        var closed = false
    }

    public let role: RankRole
    private let outbound: Mailbox
    private let inbound: Mailbox

    private init(role: RankRole, outbound: Mailbox, inbound: Mailbox) {
        self.role = role
        self.outbound = outbound
        self.inbound = inbound
    }

    /// Create a connected leader/follower pair.
    public static func pair() -> (leader: InProcessRankControlChannel, follower: InProcessRankControlChannel) {
        let leaderToFollower = Mailbox()
        let followerToLeader = Mailbox()
        return (
            InProcessRankControlChannel(
                role: .leader, outbound: leaderToFollower, inbound: followerToLeader),
            InProcessRankControlChannel(
                role: .follower, outbound: followerToLeader, inbound: leaderToFollower)
        )
    }

    public func publish(plan: DistributedStepPlan) throws {
        guard role == .leader else {
            throw RankControlError.wrongRole(expected: .leader, actual: role)
        }
        try send { $0.plans.append(plan) }
    }

    public func nextPlan(timeoutNanoseconds: UInt64) throws -> DistributedStepPlan {
        try receive(waitingFor: "step plan", timeoutNanoseconds: timeoutNanoseconds) { box in
            box.plans.isEmpty ? nil : box.plans.removeFirst()
        }
    }

    public func publish(tokens: DistributedSampledTokens) throws {
        guard role == .leader else {
            throw RankControlError.wrongRole(expected: .leader, actual: role)
        }
        try send { $0.tokens[tokens.engineStep] = tokens }
    }

    public func tokens(forStep engineStep: UInt64, timeoutNanoseconds: UInt64) throws
        -> DistributedSampledTokens
    {
        try receive(waitingFor: "tokens for step \(engineStep)",
            timeoutNanoseconds: timeoutNanoseconds)
        { box in
            box.tokens.removeValue(forKey: engineStep)
        }
    }

    public func publish(command: DistributedGroupCommand) throws {
        try send { $0.commands.append(command) }
    }

    public func pendingCommands() -> [DistributedGroupCommand] {
        inbound.condition.lock()
        defer { inbound.condition.unlock() }
        let drained = inbound.commands
        inbound.commands.removeAll()
        return drained
    }

    public func close() {
        for box in [outbound, inbound] {
            box.condition.lock()
            box.closed = true
            box.condition.broadcast()
            box.condition.unlock()
        }
    }

    // MARK: - Private

    private func send(_ mutate: (Mailbox) -> Void) throws {
        outbound.condition.lock()
        defer { outbound.condition.unlock() }
        guard !outbound.closed else { throw RankControlError.channelClosed }
        mutate(outbound)
        outbound.condition.broadcast()
    }

    private func receive<T>(
        waitingFor what: String,
        timeoutNanoseconds: UInt64,
        take: (Mailbox) -> T?
    ) throws -> T {
        inbound.condition.lock()
        defer { inbound.condition.unlock() }

        let deadline = Date().addingTimeInterval(Double(timeoutNanoseconds) / 1e9)
        while true {
            if inbound.closed { throw RankControlError.channelClosed }
            if let value = take(inbound) { return value }
            if !inbound.condition.wait(until: deadline) {
                throw RankControlError.timedOut(
                    waitingFor: what, afterNanoseconds: timeoutNanoseconds)
            }
        }
    }
}
