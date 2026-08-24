//
//  DistributedSlotPolicy.swift
//  ProviderCore
//
//  Stage 7: while a shard is resident, no LOCAL policy may act on it alone.
//
//  Single-node policy assumes a model is an independent tenant: LRU can evict
//  it, another model can load beside it, idle timeout can release it. Every
//  one of those assumptions is wrong for a shard. Evicting half a group does
//  not free a model, it breaks one -- and the peer keeps advertising capacity
//  for weights that no longer exist.
//
//  So while a shard is resident:
//    - effective max_model_slots is 1
//    - no unrelated model may load
//    - local LRU may not evict the shard
//    - rank 1 advertises NO independent capacity
//    - rank 0 alone owns the idle timeout
//

import Foundation

/// Capacity and eviction rules for a provider hosting a distributed shard.
public struct DistributedSlotPolicy: Sendable, Equatable {
    public let rank: Int
    public let isResident: Bool
    public let groupAcceptsRequests: Bool

    public init(rank: Int, isResident: Bool, groupAcceptsRequests: Bool) {
        self.rank = rank
        self.isResident = isResident
        self.groupAcceptsRequests = groupAcceptsRequests
    }

    /// Rank 0 speaks for the group; rank 1 is not independently schedulable.
    public var isCapacityAuthority: Bool { rank == 0 }

    /// Effective model-slot ceiling for this provider.
    ///
    /// A resident shard consumes the provider entirely -- co-residency would
    /// let an unrelated model's growth push the shard past the memory cap,
    /// and the group cannot renegotiate its footprint mid-serve.
    public func effectiveMaxModelSlots(configured: Int) -> Int {
        isResident ? 1 : configured
    }

    /// Whether an unrelated model may be loaded alongside.
    public func allowsLoading(unrelatedModel: Bool) -> Bool {
        !(isResident && unrelatedModel)
    }

    /// Whether local LRU may evict the given model.
    ///
    /// Never true for the shard itself: releasing it is a GROUP decision, made
    /// once, by the coordinated drain path.
    public func allowsLocalEviction(ofShard: Bool) -> Bool {
        !(isResident && ofShard)
    }

    /// Serving capacity this provider should advertise.
    ///
    /// Rank 1 advertises zero: the pair is ONE logical serving unit, and
    /// counting both members would double-count the group's real capacity and
    /// let the coordinator over-admit by 2x.
    public func advertisedCapacity(groupCapacity: Int) -> Int {
        guard isResident else { return 0 }
        guard isCapacityAuthority else { return 0 }
        return groupAcceptsRequests ? groupCapacity : 0
    }

    /// Whether this member may start the idle-timeout clock.
    ///
    /// Rank 0 only. Two independent idle timers race, and the loser tears down
    /// a group the winner still believes is serving.
    public var ownsIdleTimeout: Bool { isCapacityAuthority }
}

/// A provider's advertised serving window, and what leaving it means.
public struct DistributedScheduleLease: Sendable, Equatable {
    public let startEpochSeconds: Int
    public let endEpochSeconds: Int
    /// How long before the window closes to begin draining, so in-flight work
    /// finishes instead of being cancelled at the boundary.
    public let drainLeadSeconds: Int

    public init(
        startEpochSeconds: Int, endEpochSeconds: Int, drainLeadSeconds: Int = 120
    ) {
        self.startEpochSeconds = startEpochSeconds
        self.endEpochSeconds = endEpochSeconds
        self.drainLeadSeconds = drainLeadSeconds
    }

    public func isInsideWindow(at now: Int) -> Bool {
        now >= startEpochSeconds && now < endEpochSeconds
    }

    /// Whether the group should begin a coordinated drain.
    public func shouldBeginDrain(at now: Int) -> Bool {
        now >= endEpochSeconds - drainLeadSeconds
    }

    /// Overlap of two members' windows, in seconds; zero when disjoint.
    public func overlapSeconds(with other: DistributedScheduleLease) -> Int {
        max(0, min(endEpochSeconds, other.endEpochSeconds)
            - max(startEpochSeconds, other.startEpochSeconds))
    }

    /// Leaving the window is a normal close, never a fault.
    public var closeReason: GroupCloseReason { .scheduleWindowEnded }
}
