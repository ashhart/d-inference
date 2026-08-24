//
//  GroupLoadCoordinator.swift
//  ProviderCore
//
//  Stage 7: two-phase load, so a group is never half-resident.
//
//      PREFETCH -> PREPARE -> COMMIT -> READY
//                     |          |
//                     +--------- ABORT
//
//  PREFETCH may fetch bytes to disk on either member independently -- that is
//  cheap and reversible. PREPARE validates BOTH members before EITHER commits
//  memory. COMMIT is the only phase that allocates, and it only runs once both
//  have agreed. ABORT is reachable from PREPARE and COMMIT and always returns
//  both members to idle.
//
//  The failure this prevents: rank 0 loads 30 GB, rank 1 then discovers it
//  cannot, and the group sits holding half a model while advertising none.
//

import Foundation

/// Phases of a coordinated group load.
public enum GroupLoadPhase: String, Sendable, Equatable, CaseIterable {
    case prefetch
    case prepare
    case commit
    case ready
    case aborted
}

public enum GroupLoadError: Error, Sendable, Equatable, CustomStringConvertible {
    case incompatible([String])
    case peerRejected(rank: Int, reason: String)
    case phaseOutOfOrder(from: GroupLoadPhase, to: GroupLoadPhase)
    case commitFailed(rank: Int, reason: String)

    public var description: String {
        switch self {
        case .incompatible(let reasons):
            return "group incompatible: \(reasons.joined(separator: "; "))"
        case .peerRejected(let rank, let reason):
            return "rank \(rank) rejected the load: \(reason)"
        case .phaseOutOfOrder(let from, let to):
            return "illegal load phase \(from.rawValue) -> \(to.rawValue)"
        case .commitFailed(let rank, let reason):
            return "rank \(rank) failed to commit: \(reason)"
        }
    }
}

/// One member's vote in the PREPARE phase.
public struct GroupPrepareVote: Sendable, Equatable {
    public let rank: Int
    public let accepted: Bool
    public let reason: String?

    public init(rank: Int, accepted: Bool, reason: String? = nil) {
        self.rank = rank
        self.accepted = accepted
        self.reason = reason
    }

    public static func accept(rank: Int) -> GroupPrepareVote {
        GroupPrepareVote(rank: rank, accepted: true)
    }
    public static func reject(rank: Int, _ reason: String) -> GroupPrepareVote {
        GroupPrepareVote(rank: rank, accepted: false, reason: reason)
    }
}

/// Drives the two-phase load and keeps the lifecycle in step with it.
public final class GroupLoadCoordinator: @unchecked Sendable {
    private let lock = NSLock()
    private var _phase: GroupLoadPhase = .prefetch
    private let lifecycle: GroupLifecycle

    public init(lifecycle: GroupLifecycle) {
        self.lifecycle = lifecycle
    }

    public var phase: GroupLoadPhase { lock.withLock { _phase } }

    /// PREPARE: validate the pair and collect both votes.
    ///
    /// No memory is committed here. A single rejection aborts the whole load,
    /// because a group is only useful if both members can serve it.
    public func prepare(
        local: GroupMemberProfile,
        peer: GroupMemberProfile,
        votes: [GroupPrepareVote],
        requireAuthenticatedTransport: Bool = true
    ) throws {
        try lock.withLock {
            guard _phase == .prefetch else {
                throw GroupLoadError.phaseOutOfOrder(from: _phase, to: .prepare)
            }
            _phase = .prepare
        }
        try lifecycle.transition(to: .forming)
        try lifecycle.transition(to: .preparing)

        let problems = GroupCompatibility.evaluate(
            local, peer, requireAuthenticatedTransport: requireAuthenticatedTransport)
        if !problems.isEmpty {
            abort(reason: .compatibilityRejected)
            throw GroupLoadError.incompatible(problems.map(\.description))
        }
        if let rejection = votes.first(where: { !$0.accepted }) {
            abort(reason: .compatibilityRejected)
            throw GroupLoadError.peerRejected(
                rank: rejection.rank, reason: rejection.reason ?? "unspecified")
        }
        // Both ranks must actually have voted; a missing vote is not consent.
        let voted = Set(votes.map(\.rank))
        guard voted.contains(local.rank), voted.contains(peer.rank) else {
            abort(reason: .compatibilityRejected)
            throw GroupLoadError.peerRejected(
                rank: peer.rank, reason: "missing PREPARE vote")
        }
    }

    /// COMMIT: the only phase that allocates. Runs after both members agreed.
    public func commit(_ load: () throws -> Void) throws {
        try lock.withLock {
            guard _phase == .prepare else {
                throw GroupLoadError.phaseOutOfOrder(from: _phase, to: .commit)
            }
            _phase = .commit
        }
        try lifecycle.transition(to: .loading)
        do {
            try load()
        } catch {
            abort(reason: .loadFailed)
            throw error
        }
    }

    /// READY: warm, then open for traffic.
    public func markReady(warm: () throws -> Void) throws {
        try lock.withLock {
            guard _phase == .commit else {
                throw GroupLoadError.phaseOutOfOrder(from: _phase, to: .ready)
            }
        }
        try lifecycle.transition(to: .warming)
        do {
            try warm()
        } catch {
            abort(reason: .loadFailed)
            throw error
        }
        try lifecycle.transition(to: .ready)
        lock.withLock { _phase = .ready }
    }

    /// ABORT: always available, always returns the member to idle.
    ///
    /// Uses the same teardown path as a healthy drain so a failed load
    /// releases memory exactly the way a successful one does.
    public func abort(reason: GroupCloseReason) {
        lock.withLock { _phase = .aborted }
        lifecycle.fail(reason)
        try? lifecycle.teardown(reason: reason)
    }
}
