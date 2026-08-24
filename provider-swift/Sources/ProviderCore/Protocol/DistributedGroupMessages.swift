//
//  DistributedGroupMessages.swift
//  ProviderCore
//
//  Swift mirror of coordinator/protocol/distributed_group_messages.go.
//
//  These two files are one wire contract expressed twice. A field added on one
//  side without the other is a silent protocol fork: the frame still decodes,
//  the missing field is simply absent, and the mismatch surfaces later as
//  behaviour nobody can trace back to a schema change. Every JSON key here is
//  pinned by an explicit CodingKey so a Swift-side rename cannot drift the wire
//  format, and DistributedGroupMessageSymmetryTests locks the key set.
//

import Foundation

/// Message type discriminators for group lifecycle frames.
public enum DistributedGroupMessageType {
    public static let prepare = "group_prepare"
    public static let prepareVote = "group_prepare_vote"
    public static let commit = "group_commit"
    public static let ready = "group_ready"
    public static let abort = "group_abort"
    public static let drain = "group_drain"
}

/// Manifest policy, mirroring the Go constants.
///
/// A member enforces these locally as well as trusting the coordinator: a
/// provider that accepted an expired or replayed manifest because "the
/// coordinator sent it" would defeat the point of signing it.
public enum GroupManifestPolicy {
    /// How long a manifest stays valid after issue.
    public static let lifetime: TimeInterval = 10 * 60
    /// Tolerance applied at both ends of the validity window for clock drift.
    public static let clockSkew: TimeInterval = 30
    /// How long a spent nonce is remembered PAST expiry.
    public static let replayRetention: TimeInterval = 60
}

/// One provider's binding into a group.
public struct GroupManifestMember: Codable, Sendable, Equatable {
    public let providerID: String
    public let rank: Int
    /// This member's attested X25519 public key. The coordinator seals an
    /// independent copy of every request to it.
    public let sealingKey: String
    /// Attested binary identity.
    public let codeIdentity: String
    public let trustLevel: String

    enum CodingKeys: String, CodingKey {
        case providerID = "provider_id"
        case rank
        case sealingKey = "sealing_key"
        case codeIdentity = "code_identity"
        case trustLevel = "trust_level"
    }

    public init(
        providerID: String, rank: Int, sealingKey: String, codeIdentity: String,
        trustLevel: String
    ) {
        self.providerID = providerID
        self.rank = rank
        self.sealingKey = sealingKey
        self.codeIdentity = codeIdentity
        self.trustLevel = trustLevel
    }
}

/// The coordinator's signed authorization for one group formation.
public struct GroupManifest: Codable, Sendable, Equatable {
    public let groupID: String
    public let generation: UInt64

    public let modelID: String
    public let modelHash: String
    public let modelQuantization: String

    public let members: [GroupManifestMember]

    public let providerBuild: String
    public let protocolVersion: Int
    public let mlxRevisions: String
    public let hardwareClass: String
    public let osVersion: String
    /// Whether the collective transport provides authenticated encryption.
    /// Collective traffic carries activations and route plans, so a group
    /// without it may not serve multi-operator traffic.
    public let transportCapability: String

    public let scheduleEnd: Date
    public let issuedAt: Date
    public let expiresAt: Date
    /// Single-use across the whole coordinator.
    public let nonce: String
    /// Signature over every other field.
    public let signature: String

    enum CodingKeys: String, CodingKey {
        case groupID = "group_id"
        case generation
        case modelID = "model_id"
        case modelHash = "model_hash"
        case modelQuantization = "model_quantization"
        case members
        case providerBuild = "provider_build"
        case protocolVersion = "protocol_version"
        case mlxRevisions = "mlx_revisions"
        case hardwareClass = "hardware_class"
        case osVersion = "os_version"
        case transportCapability = "transport_capability"
        case scheduleEnd = "schedule_end"
        case issuedAt = "issued_at"
        case expiresAt = "expires_at"
        case nonce
        case signature
    }

    public init(
        groupID: String, generation: UInt64, modelID: String, modelHash: String,
        modelQuantization: String, members: [GroupManifestMember], providerBuild: String,
        protocolVersion: Int, mlxRevisions: String, hardwareClass: String, osVersion: String,
        transportCapability: String, scheduleEnd: Date, issuedAt: Date, expiresAt: Date,
        nonce: String, signature: String
    ) {
        self.groupID = groupID
        self.generation = generation
        self.modelID = modelID
        self.modelHash = modelHash
        self.modelQuantization = modelQuantization
        self.members = members
        self.providerBuild = providerBuild
        self.protocolVersion = protocolVersion
        self.mlxRevisions = mlxRevisions
        self.hardwareClass = hardwareClass
        self.osVersion = osVersion
        self.transportCapability = transportCapability
        self.scheduleEnd = scheduleEnd
        self.issuedAt = issuedAt
        self.expiresAt = expiresAt
        self.nonce = nonce
        self.signature = signature
    }

    /// This member's entry, if present.
    public func member(_ providerID: String) -> GroupManifestMember? {
        members.first { $0.providerID == providerID }
    }

    /// Structural and time-window validation, mirroring the Go side.
    ///
    /// The signature and the nonce are not checked here: signature
    /// verification needs the coordinator's public key, and replay detection
    /// needs coordinator-held state.
    public func validate(at now: Date, providerID: String? = nil) throws {
        guard !groupID.isEmpty, !nonce.isEmpty else {
            throw GroupManifestError.malformed("missing group id or nonce")
        }
        guard !signature.isEmpty else { throw GroupManifestError.unsigned }
        guard members.count == 2 else {
            throw GroupManifestError.malformed("expected 2 members, got \(members.count)")
        }
        var seenRanks = Set<Int>()
        for member in members {
            guard !member.sealingKey.isEmpty else {
                throw GroupManifestError.malformed(
                    "member \(member.providerID) has no sealing key")
            }
            guard seenRanks.insert(member.rank).inserted else {
                throw GroupManifestError.malformed("duplicate rank \(member.rank)")
            }
        }
        guard seenRanks.contains(0) else {
            throw GroupManifestError.malformed("no rank 0")
        }
        if let providerID, member(providerID) == nil {
            throw GroupManifestError.memberUnknown(providerID)
        }
        if now < issuedAt.addingTimeInterval(-GroupManifestPolicy.clockSkew) {
            throw GroupManifestError.notYetValid
        }
        if now > expiresAt.addingTimeInterval(GroupManifestPolicy.clockSkew) {
            throw GroupManifestError.expired
        }
    }
}

public enum GroupManifestError: Error, Sendable, Equatable, CustomStringConvertible {
    case expired
    case notYetValid
    case unsigned
    case malformed(String)
    case memberUnknown(String)

    public var description: String {
        switch self {
        case .expired: return "group manifest expired"
        case .notYetValid: return "group manifest not yet valid"
        case .unsigned: return "group manifest is not signed"
        case .malformed(let why): return "group manifest malformed: \(why)"
        case .memberUnknown(let id): return "provider \(id) is not a member of this group"
        }
    }
}

// MARK: - Frames

/// Coordinator -> member: validate this formation without loading.
public struct GroupPrepareMessage: Codable, Sendable, Equatable {
    public let type: String
    public let manifest: GroupManifest

    public init(type: String = DistributedGroupMessageType.prepare, manifest: GroupManifest) {
        self.type = type
        self.manifest = manifest
    }
}

/// Member -> coordinator: the PREPARE answer.
public struct GroupPrepareVoteMessage: Codable, Sendable, Equatable {
    public let type: String
    public let groupID: String
    public let generation: UInt64
    public let providerID: String
    public let accepted: Bool
    public let reason: String?
    /// What this member expects to hold resident, for comparison against the
    /// Stage 0 estimate.
    public let estimatedResidentBytes: UInt64?

    enum CodingKeys: String, CodingKey {
        case type
        case groupID = "group_id"
        case generation
        case providerID = "provider_id"
        case accepted
        case reason
        case estimatedResidentBytes = "estimated_resident_bytes"
    }

    public init(
        type: String = DistributedGroupMessageType.prepareVote, groupID: String,
        generation: UInt64, providerID: String, accepted: Bool, reason: String? = nil,
        estimatedResidentBytes: UInt64? = nil
    ) {
        self.type = type
        self.groupID = groupID
        self.generation = generation
        self.providerID = providerID
        self.accepted = accepted
        self.reason = reason
        self.estimatedResidentBytes = estimatedResidentBytes
    }
}

/// Coordinator -> member: both ranks agreed; you may load.
public struct GroupCommitMessage: Codable, Sendable, Equatable {
    public let type: String
    public let groupID: String
    public let generation: UInt64

    enum CodingKeys: String, CodingKey {
        case type
        case groupID = "group_id"
        case generation
    }

    public init(
        type: String = DistributedGroupMessageType.commit, groupID: String, generation: UInt64
    ) {
        self.type = type
        self.groupID = groupID
        self.generation = generation
    }
}

/// Member -> coordinator: I am serving.
public struct GroupReadyMessage: Codable, Sendable, Equatable {
    public let type: String
    public let groupID: String
    public let generation: UInt64
    public let providerID: String

    enum CodingKeys: String, CodingKey {
        case type
        case groupID = "group_id"
        case generation
        case providerID = "provider_id"
    }

    public init(
        type: String = DistributedGroupMessageType.ready, groupID: String, generation: UInt64,
        providerID: String
    ) {
        self.type = type
        self.groupID = groupID
        self.generation = generation
        self.providerID = providerID
    }
}

/// Coordinator -> member: tear this formation down.
public struct GroupAbortMessage: Codable, Sendable, Equatable {
    public let type: String
    public let groupID: String
    public let generation: UInt64
    public let reason: String

    enum CodingKeys: String, CodingKey {
        case type
        case groupID = "group_id"
        case generation
        case reason
    }

    public init(
        type: String = DistributedGroupMessageType.abort, groupID: String, generation: UInt64,
        reason: String
    ) {
        self.type = type
        self.groupID = groupID
        self.generation = generation
        self.reason = reason
    }
}

/// Coordinator -> member: finish in-flight work, admit nothing new.
public struct GroupDrainMessage: Codable, Sendable, Equatable {
    public let type: String
    public let groupID: String
    public let generation: UInt64
    public let reason: String

    enum CodingKeys: String, CodingKey {
        case type
        case groupID = "group_id"
        case generation
        case reason
    }

    public init(
        type: String = DistributedGroupMessageType.drain, groupID: String, generation: UInt64,
        reason: String
    ) {
        self.type = type
        self.groupID = groupID
        self.generation = generation
        self.reason = reason
    }
}
