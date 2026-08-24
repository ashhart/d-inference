//
//  GroupCompatibility.swift
//  ProviderCore
//
//  Stage 7: PREPARE-phase validation.
//
//  Every check here runs on BOTH members before EITHER loads a byte. That
//  ordering is the point: a group that discovers a mismatch after one rank has
//  committed 30 GB of weights has to unwind a load that should never have
//  started, and in the meantime the other rank is advertising capacity it
//  cannot honour.
//

import Foundation
import MLXLMCommon

/// What one member asserts about itself during PREPARE.
public struct GroupMemberProfile: Codable, Sendable, Equatable {
    public let rank: Int
    /// Exact model build this member intends to load.
    public let modelPin: String
    /// Parallel plan this member will run.
    public let plan: ParallelPlan
    /// Provider binary version.
    public let binaryVersion: String
    /// Negotiated wire protocol version.
    public let protocolVersion: Int
    /// Apple Silicon chip class, e.g. "M5 Max".
    public let chipClass: String
    /// Physical unified memory in bytes.
    public let unifiedMemoryBytes: UInt64
    /// Estimated rank-local resident bytes for this model.
    public let estimatedResidentBytes: UInt64
    /// Bytes this member can actually admit right now.
    public let admittableBytes: UInt64
    /// Free model slots on this member.
    public let freeSlots: Int
    /// Collective transport reported healthy.
    public let collectiveHealthy: Bool
    /// Attested identity of this member.
    public let attestedIdentity: String
    /// Transport provides authenticated encryption.
    public let transportAuthenticated: Bool
    /// Advertised schedule window, as absolute epoch seconds.
    public let scheduleStart: Int
    public let scheduleEnd: Int

    public init(
        rank: Int, modelPin: String, plan: ParallelPlan, binaryVersion: String,
        protocolVersion: Int, chipClass: String, unifiedMemoryBytes: UInt64,
        estimatedResidentBytes: UInt64, admittableBytes: UInt64, freeSlots: Int,
        collectiveHealthy: Bool, attestedIdentity: String, transportAuthenticated: Bool,
        scheduleStart: Int, scheduleEnd: Int
    ) {
        self.rank = rank
        self.modelPin = modelPin
        self.plan = plan
        self.binaryVersion = binaryVersion
        self.protocolVersion = protocolVersion
        self.chipClass = chipClass
        self.unifiedMemoryBytes = unifiedMemoryBytes
        self.estimatedResidentBytes = estimatedResidentBytes
        self.admittableBytes = admittableBytes
        self.freeSlots = freeSlots
        self.collectiveHealthy = collectiveHealthy
        self.attestedIdentity = attestedIdentity
        self.transportAuthenticated = transportAuthenticated
        self.scheduleStart = scheduleStart
        self.scheduleEnd = scheduleEnd
    }
}

/// Why a candidate pair cannot form a group.
public enum GroupIncompatibility: Sendable, Equatable, CustomStringConvertible {
    case modelPinMismatch(String, String)
    case duplicateRank(Int)
    case incompletePlan(String)
    case binaryVersionMismatch(String, String)
    case protocolVersionMismatch(Int, Int)
    case chipClassMismatch(String, String)
    case insufficientMemory(rank: Int, needed: UInt64, admittable: UInt64)
    case noFreeSlot(rank: Int)
    case collectiveUnhealthy(rank: Int)
    case unattested(rank: Int)
    case transportNotAuthenticated(rank: Int)
    case noScheduleOverlap(minimumSeconds: Int, actualSeconds: Int)

    public var description: String {
        switch self {
        case .modelPinMismatch(let a, let b):
            return "model pin mismatch: \(a) vs \(b)"
        case .duplicateRank(let r):
            return "both members claim rank \(r)"
        case .incompletePlan(let why):
            return "invalid parallel plan: \(why)"
        case .binaryVersionMismatch(let a, let b):
            return "provider binary mismatch: \(a) vs \(b)"
        case .protocolVersionMismatch(let a, let b):
            return "protocol version mismatch: \(a) vs \(b)"
        case .chipClassMismatch(let a, let b):
            return "chip class mismatch: \(a) vs \(b)"
        case .insufficientMemory(let rank, let needed, let admittable):
            return
                "rank \(rank) needs \(needed) bytes but can admit \(admittable)"
        case .noFreeSlot(let rank):
            return "rank \(rank) has no free model slot"
        case .collectiveUnhealthy(let rank):
            return "rank \(rank) reports the collective transport unhealthy"
        case .unattested(let rank):
            return "rank \(rank) has no attested identity"
        case .transportNotAuthenticated(let rank):
            return "rank \(rank) transport lacks authenticated encryption"
        case .noScheduleOverlap(let minimum, let actual):
            return "schedule overlap \(actual)s is below the \(minimum)s minimum"
        }
    }
}

/// PREPARE-phase compatibility gate.
public enum GroupCompatibility {
    /// Minimum useful overlap between the two members' schedule windows.
    /// A group that would have to drain almost immediately is not worth the
    /// load cost.
    public static let minimumScheduleOverlapSeconds = 300

    /// Validate a candidate pair. Returns every reason it fails, not just the
    /// first, so an operator sees the whole picture in one report.
    ///
    /// - Parameter requireAuthenticatedTransport: when true, a transport
    ///   without authenticated encryption is rejected. Collective traffic
    ///   carries activations and router plans, which are sensitive
    ///   intermediate state, so this must be on for multi-operator groups.
    public static func evaluate(
        _ a: GroupMemberProfile,
        _ b: GroupMemberProfile,
        requireAuthenticatedTransport: Bool = true
    ) -> [GroupIncompatibility] {
        var problems: [GroupIncompatibility] = []

        if a.modelPin != b.modelPin {
            problems.append(.modelPinMismatch(a.modelPin, b.modelPin))
        }
        if a.rank == b.rank {
            problems.append(.duplicateRank(a.rank))
        }
        for member in [a, b] {
            do {
                try member.plan.validateV1()
            } catch {
                problems.append(.incompletePlan("rank \(member.rank): \(error)"))
            }
        }
        if a.plan.groupGeneration != b.plan.groupGeneration {
            problems.append(
                .incompletePlan(
                    "generation \(a.plan.groupGeneration) vs \(b.plan.groupGeneration)"))
        }
        if a.binaryVersion != b.binaryVersion {
            problems.append(.binaryVersionMismatch(a.binaryVersion, b.binaryVersion))
        }
        if a.protocolVersion != b.protocolVersion {
            problems.append(.protocolVersionMismatch(a.protocolVersion, b.protocolVersion))
        }
        // Heterogeneous chips would make one rank the permanent straggler; the
        // whole step runs at the slower member's pace.
        if a.chipClass != b.chipClass {
            problems.append(.chipClassMismatch(a.chipClass, b.chipClass))
        }
        for member in [a, b] {
            if member.estimatedResidentBytes > member.admittableBytes {
                problems.append(
                    .insufficientMemory(
                        rank: member.rank, needed: member.estimatedResidentBytes,
                        admittable: member.admittableBytes))
            }
            if member.freeSlots < 1 {
                problems.append(.noFreeSlot(rank: member.rank))
            }
            if !member.collectiveHealthy {
                problems.append(.collectiveUnhealthy(rank: member.rank))
            }
            if member.attestedIdentity.isEmpty {
                problems.append(.unattested(rank: member.rank))
            }
            if requireAuthenticatedTransport && !member.transportAuthenticated {
                problems.append(.transportNotAuthenticated(rank: member.rank))
            }
        }

        let overlap = min(a.scheduleEnd, b.scheduleEnd) - max(a.scheduleStart, b.scheduleStart)
        if overlap < minimumScheduleOverlapSeconds {
            problems.append(
                .noScheduleOverlap(
                    minimumSeconds: minimumScheduleOverlapSeconds,
                    actualSeconds: max(0, overlap)))
        }

        return problems
    }

    /// Whether a pair may proceed past PREPARE.
    public static func isCompatible(
        _ a: GroupMemberProfile, _ b: GroupMemberProfile,
        requireAuthenticatedTransport: Bool = true
    ) -> Bool {
        evaluate(a, b, requireAuthenticatedTransport: requireAuthenticatedTransport).isEmpty
    }
}
