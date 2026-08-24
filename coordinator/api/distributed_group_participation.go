package api

// Stage 9: getting the follower rank its copy of a request.
//
// When a model is served by a group, the leader streams output and the
// follower does not -- but BOTH must execute the same steps, because every
// collective in the forward pass pairs one rank's operation with the other's.
// A leader running without its follower does not produce a degraded answer; it
// blocks on the first all-reduce until the deadline expires.
//
// The follower receives the SAME inference_request frame, sealed to its own
// attested key. There is deliberately no new field and no new message type:
// the follower already knows it is rank 1 of a formed group from the manifest
// it accepted at PREPARE, so role comes from group state rather than from the
// request. That keeps the wire protocol unchanged and keeps a request frame
// from being able to lie about a rank's role.
//
// If the follower cannot be reached, the dispatch MUST fail. Sending only to
// the leader would hang the request for the full collective deadline and then
// fail anyway, having burned a slot on both providers.

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"

	"github.com/eigeninference/d-inference/coordinator/internal/e2e"
	"github.com/eigeninference/d-inference/coordinator/registry"
)

// ErrGroupFollowerUnavailable means the follower could not be given its copy.
var ErrGroupFollowerUnavailable = errors.New("api: distributed group follower unavailable")

// groupFollowersFor returns the non-leader members of the group serving
// through `leaderID`, or nil when the provider is not a grouped leader.
//
// Returns nil for a follower too: a follower is never dispatched to directly,
// so if one somehow appears here the caller should not fan out again.
func (s *Server) groupFollowersFor(leaderID string) (*registry.DistributedGroup, []registry.GroupMember) {
	if s.registry == nil {
		return nil, nil
	}
	idx := s.registry.DistributedGroups()
	if idx == nil {
		return nil, nil
	}
	group, ok := idx.GroupForProvider(leaderID)
	if !ok || !group.IsServable() {
		return nil, nil
	}
	leader, ok := group.Leader()
	if !ok || leader.ProviderID != leaderID {
		// Not the leader; nothing to fan out.
		return nil, nil
	}
	var followers []registry.GroupMember
	for _, m := range group.Members {
		if m.ProviderID != leaderID {
			followers = append(followers, m)
		}
	}
	return group, followers
}

// dispatchGroupFollowers seals `body` independently to every follower and
// sends each its own copy of the request.
//
// `body` must be the SAME bytes sealed for the leader, so both ranks execute
// identical work. `lookupProvider` resolves a member to its live connection.
func (s *Server) dispatchGroupFollowers(
	ctx context.Context,
	leaderID string,
	requestID string,
	body []byte,
	wireFor func(requestID, ephemeralPublicKey, ciphertext string) any,
	lookupProvider func(providerID string) *registry.Provider,
) error {
	group, followers := s.groupFollowersFor(leaderID)
	if group == nil || len(followers) == 0 {
		// Not a grouped dispatch: the overwhelmingly common path, and it must
		// cost nothing.
		return nil
	}

	for _, member := range followers {
		provider := lookupProvider(member.ProviderID)
		if provider == nil || provider.Conn == nil {
			s.recordDistributedDispatch(group.ModelID, dispatchOutcomeNoGroup)
			return fmt.Errorf("%w: %s is not connected", ErrGroupFollowerUnavailable, member.ProviderID)
		}

		// Seal to the FOLLOWER's own key with a fresh session. Reusing the
		// leader's session or ciphertext would let one member's key material
		// speak for the other.
		key, err := e2e.ParsePublicKey(member.SealingKey)
		if err != nil {
			s.recordDistributedDispatch(group.ModelID, dispatchOutcomeSealFailed)
			return fmt.Errorf("%w: %s key: %v", ErrGroupFollowerUnavailable, member.ProviderID, err)
		}
		session, err := e2e.GenerateSessionKeys()
		if err != nil {
			s.recordDistributedDispatch(group.ModelID, dispatchOutcomeSealFailed)
			return fmt.Errorf("%w: %s session: %v", ErrGroupFollowerUnavailable, member.ProviderID, err)
		}
		encrypted, err := e2e.Encrypt(body, key, session)
		if err != nil {
			s.recordDistributedDispatch(group.ModelID, dispatchOutcomeSealFailed)
			return fmt.Errorf("%w: sealing for %s: %v", ErrGroupFollowerUnavailable, member.ProviderID, err)
		}

		data, err := json.Marshal(
			wireFor(requestID, encrypted.EphemeralPublicKey, encrypted.Ciphertext))
		if err != nil {
			return fmt.Errorf("%w: marshalling for %s: %v", ErrGroupFollowerUnavailable, member.ProviderID, err)
		}
		if err := writeProviderInferenceRequest(ctx, provider, data); err != nil {
			s.recordDistributedDispatch(group.ModelID, dispatchOutcomeNoGroup)
			return fmt.Errorf("%w: sending to %s: %v", ErrGroupFollowerUnavailable, member.ProviderID, err)
		}
	}

	s.recordDistributedDispatch(group.ModelID, dispatchOutcomeRoutedToGroup)
	return nil
}
