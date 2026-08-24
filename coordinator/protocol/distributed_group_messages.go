package protocol

// Stage 8: wire types for distributed serving groups.
//
// These must stay symmetric with the Swift side in
// provider-swift/Sources/ProviderCore/Distributed/. A field added here without
// its Swift counterpart is a silent protocol fork.
//
// The manifest is the security-critical object. It binds a group's identity,
// its members' attested keys and the exact model build into one
// coordinator-signed statement with a short lifetime and a single-use nonce.
// Without that binding, a member could be convinced to join a group it was
// never authorized for, or replay an old authorization after being removed.

import (
	"errors"
	"fmt"
	"time"
)

// Message type discriminators for group lifecycle frames.
const (
	TypeGroupPrepare     = "group_prepare"
	TypeGroupPrepareVote = "group_prepare_vote"
	TypeGroupCommit      = "group_commit"
	TypeGroupReady       = "group_ready"
	TypeGroupAbort       = "group_abort"
	TypeGroupDrain       = "group_drain"
)

// Manifest policy. Short lifetime plus a single-use nonce keeps a captured
// manifest from being replayed into a later formation.
const (
	// GroupManifestLifetime is how long a manifest stays valid after issue.
	GroupManifestLifetime = 10 * time.Minute
	// GroupManifestClockSkew is the tolerance applied at both ends of the
	// validity window, for honest clock drift between coordinator and members.
	GroupManifestClockSkew = 30 * time.Second
	// GroupReplayRetention is how long a spent nonce must be remembered PAST
	// expiry. Forgetting at expiry would leave a window where a manifest is
	// both expired-but-tolerated (via skew) and no longer known to be spent.
	GroupReplayRetention = 60 * time.Second
)

// Errors returned when validating a manifest.
var (
	ErrManifestExpired       = errors.New("protocol: group manifest expired")
	ErrManifestNotYetValid   = errors.New("protocol: group manifest not yet valid")
	ErrManifestReplayed      = errors.New("protocol: group manifest nonce already used")
	ErrManifestUnsigned      = errors.New("protocol: group manifest is not signed")
	ErrManifestMemberUnknown = errors.New("protocol: provider is not a member of this group")
	ErrManifestMalformed     = errors.New("protocol: group manifest malformed")
)

// GroupManifestMember binds one provider into a group.
type GroupManifestMember struct {
	ProviderID string `json:"provider_id"`
	Rank       int    `json:"rank"`
	// SealingKey is the member's attested X25519 public key. The coordinator
	// seals an independent copy of each request to this key.
	SealingKey string `json:"sealing_key"`
	// CodeIdentity is the attested binary identity (APNs code attestation).
	CodeIdentity string `json:"code_identity"`
	TrustLevel   string `json:"trust_level"`
}

// GroupManifest is the coordinator's signed authorization for one formation.
type GroupManifest struct {
	GroupID    string `json:"group_id"`
	Generation uint64 `json:"generation"`

	ModelID           string `json:"model_id"`
	ModelHash         string `json:"model_hash"`
	ModelQuantization string `json:"model_quantization"`

	Members []GroupManifestMember `json:"members"`

	ProviderBuild   string `json:"provider_build"`
	ProtocolVersion int    `json:"protocol_version"`
	MLXRevisions    string `json:"mlx_revisions"`
	HardwareClass   string `json:"hardware_class"`
	OSVersion       string `json:"os_version"`
	// TransportCapability records whether the collective transport provides
	// authenticated encryption. Collective traffic carries activations and
	// route plans, so a group without it may not serve multi-operator traffic.
	TransportCapability string `json:"transport_capability"`

	ScheduleEnd time.Time `json:"schedule_end"`
	IssuedAt    time.Time `json:"issued_at"`
	ExpiresAt   time.Time `json:"expires_at"`
	// Nonce is single-use across the whole coordinator.
	Nonce string `json:"nonce"`
	// Signature is over every other field.
	Signature string `json:"signature"`
}

// Member returns the manifest entry for a provider.
func (m *GroupManifest) Member(providerID string) (GroupManifestMember, bool) {
	for _, entry := range m.Members {
		if entry.ProviderID == providerID {
			return entry, true
		}
	}
	return GroupManifestMember{}, false
}

// Validate checks structure and the time window, but not the signature or the
// nonce, which need coordinator-held state (see GroupReplayGuard).
func (m *GroupManifest) Validate(now time.Time) error {
	if m.GroupID == "" || m.Nonce == "" {
		return fmt.Errorf("%w: missing group id or nonce", ErrManifestMalformed)
	}
	if m.Signature == "" {
		return ErrManifestUnsigned
	}
	if len(m.Members) != 2 {
		return fmt.Errorf("%w: expected 2 members, got %d", ErrManifestMalformed, len(m.Members))
	}
	seenRank := map[int]bool{}
	for _, entry := range m.Members {
		if entry.SealingKey == "" {
			return fmt.Errorf("%w: member %s has no sealing key", ErrManifestMalformed, entry.ProviderID)
		}
		if seenRank[entry.Rank] {
			return fmt.Errorf("%w: duplicate rank %d", ErrManifestMalformed, entry.Rank)
		}
		seenRank[entry.Rank] = true
	}
	if !seenRank[0] {
		return fmt.Errorf("%w: no rank 0", ErrManifestMalformed)
	}
	if now.Before(m.IssuedAt.Add(-GroupManifestClockSkew)) {
		return ErrManifestNotYetValid
	}
	if now.After(m.ExpiresAt.Add(GroupManifestClockSkew)) {
		return ErrManifestExpired
	}
	return nil
}

// GroupPrepareMessage asks a member to validate a formation without loading.
type GroupPrepareMessage struct {
	Type     string        `json:"type"`
	Manifest GroupManifest `json:"manifest"`
}

// GroupPrepareVoteMessage is a member's PREPARE answer.
type GroupPrepareVoteMessage struct {
	Type       string `json:"type"`
	GroupID    string `json:"group_id"`
	Generation uint64 `json:"generation"`
	ProviderID string `json:"provider_id"`
	Accepted   bool   `json:"accepted"`
	Reason     string `json:"reason,omitempty"`
	// EstimatedResidentBytes lets the coordinator record what the member
	// expected to use, for comparison against the Stage 0 estimate.
	EstimatedResidentBytes uint64 `json:"estimated_resident_bytes,omitempty"`
}

// GroupCommitMessage authorizes members to actually load.
type GroupCommitMessage struct {
	Type       string `json:"type"`
	GroupID    string `json:"group_id"`
	Generation uint64 `json:"generation"`
}

// GroupReadyMessage is a member confirming it is serving.
type GroupReadyMessage struct {
	Type       string `json:"type"`
	GroupID    string `json:"group_id"`
	Generation uint64 `json:"generation"`
	ProviderID string `json:"provider_id"`
}

// GroupAbortMessage tears a formation down.
type GroupAbortMessage struct {
	Type       string `json:"type"`
	GroupID    string `json:"group_id"`
	Generation uint64 `json:"generation"`
	Reason     string `json:"reason"`
}

// GroupDrainMessage asks a group to finish in-flight work and stop admitting.
type GroupDrainMessage struct {
	Type       string `json:"type"`
	GroupID    string `json:"group_id"`
	Generation uint64 `json:"generation"`
	Reason     string `json:"reason"`
}
