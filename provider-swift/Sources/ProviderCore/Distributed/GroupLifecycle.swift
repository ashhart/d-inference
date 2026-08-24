//
//  GroupLifecycle.swift
//  ProviderCore
//
//  Stage 7: a TP+EP pair behaves as ONE bounded provider resource.
//
//  The states are deliberately explicit rather than a set of booleans, because
//  the dangerous conditions are all "one member believes X while the other
//  believes Y". A group that is half-loaded, half-drained or half-evicted is
//  worse than one that is down: it accepts work it cannot finish.
//
//      idle -> forming -> preparing -> loading -> warming -> ready
//                                                              |
//                                             draining <-------+
//                                                 |
//                                            unloading -> idle
//
//      any active state -> failed -> unloading -> idle
//

import Foundation

/// Lifecycle state of one distributed serving group, as seen by one member.
public enum GroupState: String, Sendable, Equatable, CaseIterable {
    case idle
    case forming
    case preparing
    case loading
    case warming
    case ready
    case draining
    case unloading
    case failed
}

/// Why a group stopped serving.
///
/// `scheduleWindowEnded` is NOT an error: a provider leaving its advertised
/// schedule is normal and must not be reported or retried as a fault.
public enum GroupCloseReason: String, Sendable, Equatable {
    case scheduleWindowEnded
    case idleTimeout
    case operatorRequested
    case peerLost
    case loadFailed
    case collectiveFailure
    case compatibilityRejected
}

public enum GroupLifecycleError: Error, Sendable, Equatable, CustomStringConvertible {
    case illegalTransition(from: GroupState, to: GroupState)

    public var description: String {
        switch self {
        case .illegalTransition(let from, let to):
            return "illegal group transition \(from.rawValue) -> \(to.rawValue)"
        }
    }
}

extension GroupState {
    /// States in which the group holds model weights.
    public var isResident: Bool {
        switch self {
        case .loading, .warming, .ready, .draining, .unloading, .failed:
            return true
        case .idle, .forming, .preparing:
            return false
        }
    }

    /// Only a fully ready group may accept requests. Anything else accepting
    /// work is the half-formed-group failure this stage exists to prevent.
    public var acceptsRequests: Bool { self == .ready }

    /// Whether the group is doing something that a failure can interrupt.
    public var isActive: Bool {
        self != .idle && self != .failed
    }

    func canTransition(to next: GroupState) -> Bool {
        if next == .failed { return isActive }
        switch self {
        case .idle: return next == .forming
        case .forming: return next == .preparing || next == .unloading
        case .preparing: return next == .loading || next == .unloading
        case .loading: return next == .warming || next == .unloading
        case .warming: return next == .ready || next == .unloading
        case .ready: return next == .draining || next == .unloading
        case .draining: return next == .unloading
        case .unloading: return next == .idle
        case .failed: return next == .unloading
        }
    }
}

/// Tracks one member's view of the group lifecycle.
///
/// Transitions are validated rather than assigned, so a member cannot skip
/// from `preparing` straight to `ready` and start taking traffic against
/// weights that were never committed.
public final class GroupLifecycle: @unchecked Sendable {
    private let lock = NSLock()
    private var _state: GroupState = .idle
    private var _closeReason: GroupCloseReason?
    private var _generation: UInt64

    public init(generation: UInt64 = 0) {
        self._generation = generation
    }

    public var state: GroupState { lock.withLock { _state } }
    public var closeReason: GroupCloseReason? { lock.withLock { _closeReason } }
    public var generation: UInt64 { lock.withLock { _generation } }
    public var acceptsRequests: Bool { lock.withLock { _state.acceptsRequests } }
    public var isResident: Bool { lock.withLock { _state.isResident } }

    /// Move to `next`, or throw if that transition is not legal.
    public func transition(to next: GroupState, reason: GroupCloseReason? = nil) throws {
        try lock.withLock {
            guard _state.canTransition(to: next) else {
                throw GroupLifecycleError.illegalTransition(from: _state, to: next)
            }
            _state = next
            if let reason { _closeReason = reason }
            // A new formation is a new generation: every collective id and
            // step plan is scoped to it, so stale peers cannot rejoin.
            if next == .forming { _generation += 1 }
            if next == .idle { _closeReason = nil }
        }
    }

    /// Fail the group from any active state. Always legal while active.
    public func fail(_ reason: GroupCloseReason) {
        lock.withLock {
            guard _state.isActive else { return }
            _state = .failed
            _closeReason = reason
        }
    }

    /// Drive the group all the way back to idle, whatever state it is in.
    ///
    /// Used by both the normal drain path and fault cleanup, so a failed group
    /// releases memory by the same route as a healthy one.
    public func teardown(reason: GroupCloseReason) throws {
        try lock.withLock {
            if _closeReason == nil { _closeReason = reason }
            if _state == .idle { return }
            if _state != .unloading {
                if !_state.canTransition(to: .unloading) {
                    // ready -> draining -> unloading
                    if _state.canTransition(to: .draining) { _state = .draining }
                }
                guard _state.canTransition(to: .unloading) else {
                    throw GroupLifecycleError.illegalTransition(
                        from: _state, to: .unloading)
                }
                _state = .unloading
            }
            _state = .idle
            _closeReason = nil
        }
    }
}
