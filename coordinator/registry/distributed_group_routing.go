package registry

// Stage 8/9: wiring distributed groups into routing.
//
// The Registry holds an optional group index. When it is nil -- which is the
// default, and the state of every deployment until an operator opts in --
// every function here is a no-op and single-node routing behaves exactly as it
// did before. That is the property Stage 9 requires: the capability must be
// disable-able without affecting ordinary serving.

import "time"

// SetDistributedGroups attaches a group index to the registry.
//
// Passing nil detaches it, which is the rollback path: candidate scanning
// immediately stops excluding anyone and grouped providers become ordinary
// single-node candidates again once their groups unload.
func (r *Registry) SetDistributedGroups(idx *DistributedGroupIndex) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.distributedGroups = idx
}

// DistributedGroups returns the attached index, or nil.
func (r *Registry) DistributedGroups() *DistributedGroupIndex {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.distributedGroups
}

// groupedProviderIDsLocked returns providers bound into a distributed group.
//
// Callers must hold r.mu. Returns nil when the feature is off, so the hot
// candidate-scan path pays nothing for a capability that is not enabled.
func (r *Registry) groupedProviderIDsLocked() map[string]struct{} {
	if r.distributedGroups == nil {
		return nil
	}
	return r.distributedGroups.ExcludedProviders()
}

// DistributedCapacityFor reports the logical capacity groups contribute for a
// model, counted once per group rather than once per member.
func (r *Registry) DistributedCapacityFor(model string) int {
	idx := r.DistributedGroups()
	if idx == nil {
		return 0
	}
	return idx.LogicalCapacity(model)
}

// ServableDistributedGroups lists the groups that may serve a model now.
func (r *Registry) ServableDistributedGroups(model string) []GroupCapacityView {
	idx := r.DistributedGroups()
	if idx == nil {
		return nil
	}
	return idx.ServableGroups(model)
}

// HandleProviderLostForGroups fails whatever group a departing provider
// belonged to, returning it so the caller can drain in-flight work.
func (r *Registry) HandleProviderLostForGroups(providerID string, now time.Time) (*DistributedGroup, bool) {
	idx := r.DistributedGroups()
	if idx == nil {
		return nil, false
	}
	return idx.HandleProviderLost(providerID, now)
}

// ExpireDistributedSchedules drains groups whose schedule window has closed.
//
// Schedule expiry is a normal close, so callers must not treat the returned
// groups as faults.
func (r *Registry) ExpireDistributedSchedules(now time.Time) []*DistributedGroup {
	idx := r.DistributedGroups()
	if idx == nil {
		return nil
	}
	return idx.ExpireSchedules(now)
}
