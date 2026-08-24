//
//  DistributedGroupMessageSymmetryTests.swift
//  ProviderCoreTests
//
//  Locks the wire contract against coordinator/protocol/distributed_group_messages.go.
//
//  The JSON literals below are written to match the Go struct tags exactly. If
//  either side renames a key, adds a required field, or changes a type, these
//  tests fail here rather than in production as a field that silently decodes
//  to its zero value.
//

import Foundation
import XCTest

@testable import ProviderCore

final class DistributedGroupMessageSymmetryTests: XCTestCase {

    /// Matches the Go encoder: RFC3339 timestamps.
    private func decoder() -> JSONDecoder {
        let d = JSONDecoder()
        d.dateDecodingStrategy = .iso8601
        return d
    }

    private func encoder() -> JSONEncoder {
        let e = JSONEncoder()
        e.dateEncodingStrategy = .iso8601
        return e
    }

    /// A manifest exactly as the Go side marshals it.
    private let manifestJSON = """
        {
          "group_id": "grp-1",
          "generation": 3,
          "model_id": "gpt-oss-120b",
          "model_hash": "abc123",
          "model_quantization": "mxfp4",
          "members": [
            {
              "provider_id": "p0", "rank": 0, "sealing_key": "key0",
              "code_identity": "id0", "trust_level": "hardware"
            },
            {
              "provider_id": "p1", "rank": 1, "sealing_key": "key1",
              "code_identity": "id1", "trust_level": "hardware"
            }
          ],
          "provider_build": "0.8.10",
          "protocol_version": 2,
          "mlx_revisions": "mlx=abc,mlx-swift=def",
          "hardware_class": "M5 Max",
          "os_version": "26.5.2",
          "transport_capability": "authenticated",
          "schedule_end": "2026-08-24T18:00:00Z",
          "issued_at": "2026-08-24T12:00:00Z",
          "expires_at": "2026-08-24T12:10:00Z",
          "nonce": "nonce-1",
          "signature": "sig"
        }
        """

    private func decodedManifest() throws -> GroupManifest {
        try decoder().decode(GroupManifest.self, from: Data(manifestJSON.utf8))
    }

    // MARK: - Wire shape

    func testManifestDecodesFromGoJSON() throws {
        let m = try decodedManifest()
        XCTAssertEqual(m.groupID, "grp-1")
        XCTAssertEqual(m.generation, 3)
        XCTAssertEqual(m.modelID, "gpt-oss-120b")
        XCTAssertEqual(m.modelQuantization, "mxfp4")
        XCTAssertEqual(m.providerBuild, "0.8.10")
        XCTAssertEqual(m.protocolVersion, 2)
        XCTAssertEqual(m.hardwareClass, "M5 Max")
        XCTAssertEqual(m.transportCapability, "authenticated")
        XCTAssertEqual(m.nonce, "nonce-1")
        XCTAssertEqual(m.members.count, 2)
        XCTAssertEqual(m.members[0].sealingKey, "key0")
        XCTAssertEqual(m.members[1].codeIdentity, "id1")
    }

    /// Re-encoding must produce the same key set the Go side expects. A Swift
    /// property rename without a matching CodingKey would show up here.
    func testManifestReEncodesWithTheSameKeys() throws {
        let m = try decodedManifest()
        let data = try encoder().encode(m)
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: data) as? [String: Any])

        let expected: Set<String> = [
            "group_id", "generation", "model_id", "model_hash", "model_quantization",
            "members", "provider_build", "protocol_version", "mlx_revisions",
            "hardware_class", "os_version", "transport_capability", "schedule_end",
            "issued_at", "expires_at", "nonce", "signature",
        ]
        XCTAssertEqual(Set(object.keys), expected)

        let members = try XCTUnwrap(object["members"] as? [[String: Any]])
        XCTAssertEqual(
            Set(members[0].keys),
            ["provider_id", "rank", "sealing_key", "code_identity", "trust_level"])
    }

    func testMessageTypeDiscriminatorsMatchGoConstants() {
        XCTAssertEqual(DistributedGroupMessageType.prepare, "group_prepare")
        XCTAssertEqual(DistributedGroupMessageType.prepareVote, "group_prepare_vote")
        XCTAssertEqual(DistributedGroupMessageType.commit, "group_commit")
        XCTAssertEqual(DistributedGroupMessageType.ready, "group_ready")
        XCTAssertEqual(DistributedGroupMessageType.abort, "group_abort")
        XCTAssertEqual(DistributedGroupMessageType.drain, "group_drain")
    }

    func testManifestPolicyMatchesGoConstants() {
        XCTAssertEqual(GroupManifestPolicy.lifetime, 600)
        XCTAssertEqual(GroupManifestPolicy.clockSkew, 30)
        XCTAssertEqual(GroupManifestPolicy.replayRetention, 60)
    }

    func testEveryFrameRoundTripsThroughGoShapedJSON(  ) throws {
        let vote = GroupPrepareVoteMessage(
            groupID: "grp-1", generation: 3, providerID: "p1", accepted: false,
            reason: "insufficient memory", estimatedResidentBytes: 40_000_000_000)
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: try encoder().encode(vote))
                as? [String: Any])
        XCTAssertEqual(object["type"] as? String, "group_prepare_vote")
        XCTAssertEqual(object["group_id"] as? String, "grp-1")
        XCTAssertEqual(object["provider_id"] as? String, "p1")
        XCTAssertEqual(object["accepted"] as? Bool, false)
        XCTAssertNotNil(object["estimated_resident_bytes"])

        for (json, expectedType) in [
            (#"{"type":"group_commit","group_id":"g","generation":1}"#, "group_commit"),
            (#"{"type":"group_ready","group_id":"g","generation":1,"provider_id":"p0"}"#, "group_ready"),
            (#"{"type":"group_abort","group_id":"g","generation":1,"reason":"peer_lost"}"#, "group_abort"),
            (#"{"type":"group_drain","group_id":"g","generation":1,"reason":"schedule_window_ended"}"#, "group_drain"),
        ] {
            let data = Data(json.utf8)
            switch expectedType {
            case "group_commit":
                XCTAssertEqual(try decoder().decode(GroupCommitMessage.self, from: data).type, expectedType)
            case "group_ready":
                XCTAssertEqual(try decoder().decode(GroupReadyMessage.self, from: data).providerID, "p0")
            case "group_abort":
                XCTAssertEqual(try decoder().decode(GroupAbortMessage.self, from: data).reason, "peer_lost")
            default:
                XCTAssertEqual(
                    try decoder().decode(GroupDrainMessage.self, from: data).reason,
                    "schedule_window_ended")
            }
        }
    }

    // MARK: - Local enforcement

    /// A member enforces the manifest itself. Accepting an expired one because
    /// "the coordinator sent it" would defeat the point of signing it.
    func testMemberEnforcesTheTimeWindowLocally() throws {
        let m = try decodedManifest()
        let issued = m.issuedAt

        XCTAssertNoThrow(try m.validate(at: issued.addingTimeInterval(60)))
        // Inside the skew grace period.
        XCTAssertNoThrow(
            try m.validate(at: m.expiresAt.addingTimeInterval(GroupManifestPolicy.clockSkew - 1)))

        XCTAssertThrowsError(
            try m.validate(at: m.expiresAt.addingTimeInterval(GroupManifestPolicy.clockSkew + 1))
        ) { error in
            XCTAssertEqual(error as? GroupManifestError, .expired)
        }
        XCTAssertThrowsError(
            try m.validate(at: issued.addingTimeInterval(-GroupManifestPolicy.clockSkew - 1))
        ) { error in
            XCTAssertEqual(error as? GroupManifestError, .notYetValid)
        }
    }

    /// A member must refuse a manifest that does not name it: joining a group
    /// it was never authorized for is exactly what the binding prevents.
    func testMemberRefusesAManifestThatDoesNotNameIt() throws {
        let m = try decodedManifest()
        XCTAssertNoThrow(try m.validate(at: m.issuedAt, providerID: "p1"))
        XCTAssertThrowsError(try m.validate(at: m.issuedAt, providerID: "stranger")) { error in
            XCTAssertEqual(error as? GroupManifestError, .memberUnknown("stranger"))
        }
    }

    func testUnsignedManifestIsRefused() throws {
        let json = manifestJSON.replacingOccurrences(
            of: #""signature": "sig""#, with: #""signature": """#)
        let m = try decoder().decode(GroupManifest.self, from: Data(json.utf8))
        XCTAssertThrowsError(try m.validate(at: m.issuedAt)) { error in
            XCTAssertEqual(error as? GroupManifestError, .unsigned)
        }
    }

    func testManifestWithoutASealingKeyIsRefused() throws {
        let json = manifestJSON.replacingOccurrences(
            of: #""sealing_key": "key1""#, with: #""sealing_key": """#)
        let m = try decoder().decode(GroupManifest.self, from: Data(json.utf8))
        XCTAssertThrowsError(try m.validate(at: m.issuedAt)) { error in
            guard case .malformed = (error as? GroupManifestError) else {
                return XCTFail("expected malformed, got \(error)")
            }
        }
    }
}

// MARK: - Outbound replies

extension DistributedGroupMessageSymmetryTests {

    /// The provider's replies must serialize to the shape the coordinator's
    /// GroupPrepareVoteMessage / GroupReadyMessage expect. A field the Go side
    /// cannot read is a vote that never counts, which strands the peer until
    /// the formation times out.
    func testPrepareVoteSerializesForTheCoordinator() throws {
        let vote = ProviderMessage.groupPrepareVote(
            GroupPrepareVoteMessage(
                groupID: "grp-1", generation: 4, providerID: "p1", accepted: false,
                reason: "insufficient memory", estimatedResidentBytes: 40_000_000_000))

        let data = try ProviderProtocolCodec.encodeProviderMessage(vote)
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: data) as? [String: Any])

        XCTAssertEqual(object["type"] as? String, "group_prepare_vote")
        XCTAssertEqual(object["group_id"] as? String, "grp-1")
        XCTAssertEqual(object["generation"] as? Int, 4)
        XCTAssertEqual(object["provider_id"] as? String, "p1")
        XCTAssertEqual(object["accepted"] as? Bool, false)
        XCTAssertEqual(object["reason"] as? String, "insufficient memory")
        XCTAssertNotNil(object["estimated_resident_bytes"])
    }

    func testReadySerializesForTheCoordinator() throws {
        let ready = ProviderMessage.groupReady(
            GroupReadyMessage(groupID: "grp-1", generation: 4, providerID: "p0"))

        let data = try ProviderProtocolCodec.encodeProviderMessage(ready)
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: data) as? [String: Any])

        XCTAssertEqual(object["type"] as? String, "group_ready")
        XCTAssertEqual(object["group_id"] as? String, "grp-1")
        XCTAssertEqual(object["generation"] as? Int, 4)
        XCTAssertEqual(object["provider_id"] as? String, "p0")
    }

    /// An accepted vote omits the reason, matching the Go `omitempty` tag.
    func testAcceptedVoteOmitsTheReason() throws {
        let vote = ProviderMessage.groupPrepareVote(
            GroupPrepareVoteMessage(
                groupID: "g", generation: 1, providerID: "p1", accepted: true))
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(
                with: try ProviderProtocolCodec.encodeProviderMessage(vote))
                as? [String: Any])
        XCTAssertNil(object["reason"])
        XCTAssertEqual(object["accepted"] as? Bool, true)
    }

    func testProviderRepliesRoundTripThroughTheCodec() throws {
        for message in [
            ProviderMessage.groupPrepareVote(
                GroupPrepareVoteMessage(
                    groupID: "g", generation: 2, providerID: "p1", accepted: true)),
            ProviderMessage.groupReady(
                GroupReadyMessage(groupID: "g", generation: 2, providerID: "p1")),
        ] {
            let data = try ProviderProtocolCodec.encodeProviderMessage(message)
            let decoded = try JSONDecoder().decode(ProviderMessage.self, from: data)
            XCTAssertEqual(decoded, message)
        }
    }
}
