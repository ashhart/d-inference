package registry

// Stage 9: turning live providers into formation candidates.
//
// This is the feed the formation loop runs on. It is deliberately strict:
// every provider it returns is one the coordinator is willing to take OUT of
// single-node rotation and commit to a group. A candidate that turns out to be
// unsuitable does not merely waste a formation — it strands a healthy provider
// for the length of a PREPARE round.
//
// So the filters here are the cheap, certain ones: online, trusted, idle,
// advertising the model, not already grouped. Everything expensive or
// uncertain (memory headroom, collective health) is the member's own call at
// PREPARE, where it can answer from its actual state rather than from what the
// coordinator last heard.

import (
	"time"

	"github.com/eigeninference/d-inference/coordinator/protocol"
)

// DistributedCandidateFilter narrows which providers may be grouped.
type DistributedCandidateFilter struct {
	// ModelID the group would serve. Required.
	ModelID string
	// MinTrust a member must meet on its own before the group's minimum is
	// even considered.
	MinTrust TrustLevel
	// RequireIdle skips providers currently serving. Grouping a busy provider
	// would strand its in-flight requests when it commits memory to a shard.
	RequireIdle bool
	// FormationHorizon is how long a formed group is assumed to be worth
	// keeping, and is the ONLY schedule input the coordinator has.
	//
	// Providers do not report their advertised serving window on the wire
	// today, so this is a fixed horizon applied uniformly rather than a
	// per-provider schedule. That means FormCompatiblePairs' overlap check
	// gates the horizon itself, not one provider against another — it will
	// not spot a member that is minutes from leaving its window.
	//
	// Real schedule-end handling lives PROVIDER-side: each member drains on
	// its own DistributedScheduleLease and the coordinator reacts to the
	// resulting group_drain. Wiring a reported schedule into registration
	// would let this gate do the job its name suggests.
	FormationHorizon time.Duration
}

// DistributedFormationCandidates returns providers eligible to be grouped.
//
// Ordered by provider ID so a formation pass is deterministic: the same fleet
// state produces the same pairing, which makes an unexpected grouping
// reproducible instead of a race.
func (r *Registry) DistributedFormationCandidates(
	filter DistributedCandidateFilter, now time.Time,
) []FormationCandidate {
	if filter.ModelID == "" {
		return nil
	}
	window := filter.FormationHorizon
	if window <= 0 {
		window = time.Hour
	}

	grouped := map[string]struct{}{}
	if idx := r.DistributedGroups(); idx != nil {
		grouped = idx.ExcludedProviders()
	}

	r.mu.RLock()
	defer r.mu.RUnlock()

	var out []FormationCandidate
	for _, p := range r.providers {
		if p == nil || p.Conn == nil {
			continue
		}
		// Already committed to a group: its memory is spoken for.
		if _, busy := grouped[p.ID]; busy {
			continue
		}
		// Only an online, non-serving provider may be grouped. Committing a
		// serving provider's memory to a shard would strand its in-flight
		// requests.
		if p.Status != StatusOnline {
			continue
		}
		if filter.RequireIdle && p.Status == StatusServing {
			continue
		}
		if filter.MinTrust != "" && trustRank(p.TrustLevel) < trustRank(filter.MinTrust) {
			continue
		}
		// A member must be able to seal for itself; without a key the
		// coordinator would have to relay through the leader, which is exactly
		// what the two-endpoint model forbids.
		if p.PublicKey == "" {
			continue
		}
		model, ok := providerModel(p, filter.ModelID)
		if !ok {
			continue
		}

		out = append(out, FormationCandidate{
			ProviderID: p.ID,
			TrustLevel: p.TrustLevel,
			SealingKey: p.PublicKey,
			ModelID:    filter.ModelID,
			ModelHash:  model.WeightHash,
			Build:      p.Version,
			Protocol:   p.PrefixCacheProtocol,
			ChipClass:  p.Hardware.ChipName,
			// The fixed horizon, not a provider schedule — see FormationHorizon.
			ScheduleEnd: now.Add(window),
			FreeSlots:   1,
			Grouped:     false,
		})
	}

	sortCandidatesByID(out)
	return out
}

// providerModel finds a provider's advertised entry for a model.
func providerModel(p *Provider, modelID string) (protocol.ModelInfo, bool) {
	for _, m := range p.Models {
		if m.ID == modelID {
			return m, true
		}
	}
	return protocol.ModelInfo{}, false
}

// sortCandidatesByID gives formation a deterministic order.
func sortCandidatesByID(candidates []FormationCandidate) {
	for i := 1; i < len(candidates); i++ {
		for j := i; j > 0 && candidates[j].ProviderID < candidates[j-1].ProviderID; j-- {
			candidates[j], candidates[j-1] = candidates[j-1], candidates[j]
		}
	}
}
