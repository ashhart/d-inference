package api

// Stage 8/9: dispatching a consumer request to a distributed group.
//
// The decision is deliberately a pure function of (gate, group index, trust
// floor) returning a decision object, rather than something that reaches into
// the streaming path. Dispatch is the most safety-critical branch in the
// coordinator, and a decision you can construct in a test is one you can
// actually reason about.
//
// The default answer is "no group". Until an operator opts a target in, this
// returns notRouted for everything and the caller falls through to ordinary
// single-provider routing unchanged.

import (
	"errors"
	"fmt"

	"github.com/eigeninference/d-inference/coordinator/registry"
)

// ErrNoServableGroup is returned when no group can serve a model right now.
var ErrNoServableGroup = errors.New("api: no servable distributed group")

// DistributedDispatch is the outcome of asking whether a request should go to
// a group.
type DistributedDispatch struct {
	// Routed is false when the caller should fall through to single-provider
	// routing. This is the default and the disabled-feature answer.
	Routed bool
	// GroupID identifies the chosen group.
	GroupID string
	// LeaderID is the rank-0 provider, which streams output.
	LeaderID string
	// Sealed carries one independently sealed request per member, ordered by
	// rank. Rank 1 is NOT reached by relaying through rank 0.
	Sealed []registry.SealedRequest
	// Trust is the group's effective trust, i.e. its weakest member's.
	Trust registry.TrustLevel
	// Reason explains a non-routed decision, for logs. Never used as a metric
	// tag: it embeds model IDs and versions.
	Reason string
}

// DistributedDispatchInput is everything the decision needs.
type DistributedDispatchInput struct {
	ModelID       string
	Quantization  string
	Backend       string
	ChipClass     string
	ProviderBuild string
	Protocol      int
	// Plaintext is the request body to seal. It is sealed once per member and
	// never logged or relayed between providers.
	Plaintext []byte
	// RequestDigest lets each member confirm it decrypted the same request.
	RequestDigest string
	// MinTrust is the trust floor the request must satisfy.
	MinTrust registry.TrustLevel
}

// notRouted is the fall-through answer.
func notRouted(reason string) DistributedDispatch {
	return DistributedDispatch{Routed: false, Reason: reason}
}

// DispatchToDistributedGroup decides whether a request goes to a group, and if
// so seals it for both members.
//
// seal is injected so the decision is testable without real crypto;
// production passes the coordinator's NaCl box sealer.
func (s *Server) DispatchToDistributedGroup(
	gate *registry.DistributedFeatureGate,
	in DistributedDispatchInput,
	seal func(plaintext []byte, sealingKey string) ([]byte, error),
) DistributedDispatch {
	// Feature off, or no index attached: fall through silently. This is the
	// default state and must cost nothing and say nothing.
	if gate == nil || s.registry == nil {
		return notRouted("distributed serving not configured")
	}

	decision := gate.Evaluate(registry.DistributedGateRequest{
		ModelID:         in.ModelID,
		Quantization:    in.Quantization,
		WorldSize:       registry.DistributedWorldSizeV1,
		Backend:         in.Backend,
		ChipClass:       in.ChipClass,
		ProviderBuild:   in.ProviderBuild,
		ProtocolVersion: in.Protocol,
	})
	if !decision.Allowed {
		// Only counted when the flag is actually on; otherwise every request
		// on every deployment would emit a denial.
		if gate.IsEnabled() {
			s.recordDistributedDispatch(in.ModelID, dispatchOutcomeGateDenied)
		}
		return notRouted(decision.Reason)
	}

	groups := s.registry.ServableDistributedGroups(in.ModelID)
	if len(groups) == 0 {
		s.recordDistributedDispatch(in.ModelID, dispatchOutcomeNoGroup)
		return notRouted("no servable group for " + in.ModelID)
	}

	// Pick the highest-trust group, then the one with the most capacity. Trust
	// dominates: routing a request to a weaker group to gain a slot trades a
	// privacy property for throughput, which is never the right default.
	best := groups[0]
	for _, g := range groups[1:] {
		if betterGroup(g, best) {
			best = g
		}
	}

	if trustBelow(best.Trust, in.MinTrust) {
		s.recordDistributedDispatch(in.ModelID, dispatchOutcomeTrustTooLow)
		return notRouted(fmt.Sprintf(
			"group trust %s below required %s", best.Trust, in.MinTrust))
	}

	group, ok := s.registry.DistributedGroups().Get(best.GroupID)
	if !ok || !group.IsServable() {
		// Raced with a drain or a member loss between listing and sealing.
		s.recordDistributedDispatch(in.ModelID, dispatchOutcomeNoGroup)
		return notRouted("group became unservable during dispatch")
	}

	sealed, err := registry.SealRequestForGroup(group, in.Plaintext, in.RequestDigest, seal)
	if err != nil {
		s.recordDistributedDispatch(in.ModelID, dispatchOutcomeSealFailed)
		return notRouted("sealing failed: " + err.Error())
	}

	s.recordDistributedDispatch(in.ModelID, dispatchOutcomeRoutedToGroup)
	return DistributedDispatch{
		Routed:   true,
		GroupID:  group.GroupID,
		LeaderID: best.LeaderID,
		Sealed:   sealed,
		Trust:    group.GroupTrust(),
	}
}

// betterGroup ranks candidate groups: trust first, then capacity.
func betterGroup(candidate, incumbent registry.GroupCapacityView) bool {
	byTrust := distributedTrustRank(candidate.Trust) - distributedTrustRank(incumbent.Trust)
	if byTrust != 0 {
		return byTrust > 0
	}
	return candidate.LogicalSlots > incumbent.LogicalSlots
}

// distributedTrustRank orders trust levels. Kept local to avoid exporting the
// registry's internal ranking.
func distributedTrustRank(t registry.TrustLevel) int {
	switch t {
	case registry.TrustHardware:
		return 2
	case registry.TrustSelfSigned:
		return 1
	case registry.TrustNone:
		return 0
	default:
		return -1
	}
}

// trustBelow reports whether actual fails to meet minimum. An empty minimum
// imposes no floor.
func trustBelow(actual, minimum registry.TrustLevel) bool {
	if minimum == "" {
		return false
	}
	return distributedTrustRank(actual) < distributedTrustRank(minimum)
}
