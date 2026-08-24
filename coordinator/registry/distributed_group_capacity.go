package registry

// Stage 8: a ready TP2+EP2 pair is ONE logical slot.
//
// The whole point of this file is to stop the scheduler from seeing two
// providers. Every existing capacity path counts providers independently,
// which for a group would double-count capacity and let the coordinator admit
// twice the work the pair can actually run. Worse, it would let a single
// request be dispatched to rank 1 alone, which cannot serve anything.

import (
	"sync"
	"time"
)

// GroupCapacityView is what routing sees for one distributed group.
type GroupCapacityView struct {
	GroupID      string
	ModelID      string
	LeaderID     string
	LogicalSlots int
	Trust        TrustLevel
	Servable     bool
}

// DistributedGroupIndex tracks groups and the providers bound into them.
//
// It answers the two questions the scheduler needs on every dispatch:
// "is this provider grouped?" (so it must not be scheduled alone) and
// "which groups can serve this model right now?".
type DistributedGroupIndex struct {
	mu       sync.RWMutex
	groups   map[string]*DistributedGroup // group ID -> group
	byMember map[string]string            // provider ID -> group ID
	observer GroupObserver
}

// NewDistributedGroupIndex creates an empty index.
func NewDistributedGroupIndex() *DistributedGroupIndex {
	return &DistributedGroupIndex{
		groups:   make(map[string]*DistributedGroup),
		byMember: make(map[string]string),
	}
}

// Upsert stores a group and binds its members.
func (idx *DistributedGroupIndex) Upsert(g *DistributedGroup) error {
	if err := g.Validate(); err != nil {
		return err
	}
	g.SortMembers()

	idx.mu.Lock()
	defer idx.mu.Unlock()

	// Rebind members, clearing any stale mapping from a previous generation.
	previouslyServable := false
	if prev, ok := idx.groups[g.GroupID]; ok {
		for _, m := range prev.Members {
			delete(idx.byMember, m.ProviderID)
		}
		previouslyServable = prev.IsServable()
	} else {
		idx.emitLocked(GroupEventFormed, g)
	}
	idx.groups[g.GroupID] = g
	for _, m := range g.Members {
		idx.byMember[m.ProviderID] = g.GroupID
	}
	// Readiness is reported on the TRANSITION, not on every upsert, so a
	// heartbeat-driven refresh does not inflate the counter.
	if g.IsServable() && !previouslyServable {
		idx.emitLocked(GroupEventReady, g)
	}
	return nil
}

// Remove drops a group and unbinds its members.
func (idx *DistributedGroupIndex) Remove(groupID string) {
	idx.mu.Lock()
	defer idx.mu.Unlock()
	g, ok := idx.groups[groupID]
	if !ok {
		return
	}
	for _, m := range g.Members {
		delete(idx.byMember, m.ProviderID)
	}
	delete(idx.groups, groupID)
}

// Get returns a group by ID.
func (idx *DistributedGroupIndex) Get(groupID string) (*DistributedGroup, bool) {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	g, ok := idx.groups[groupID]
	return g, ok
}

// GroupForProvider returns the group a provider belongs to, if any.
func (idx *DistributedGroupIndex) GroupForProvider(providerID string) (*DistributedGroup, bool) {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	groupID, ok := idx.byMember[providerID]
	if !ok {
		return nil, false
	}
	g, ok := idx.groups[groupID]
	return g, ok
}

// IsGrouped reports whether a provider is bound into a distributed group.
//
// A grouped provider must be excluded from ordinary single-provider
// scheduling for as long as it holds a shard, even while the group is still
// loading or already draining. Its memory is committed to the group.
func (idx *DistributedGroupIndex) IsGrouped(providerID string) bool {
	_, ok := idx.GroupForProvider(providerID)
	return ok
}

// ServableGroups returns the groups that may currently serve modelID.
func (idx *DistributedGroupIndex) ServableGroups(modelID string) []GroupCapacityView {
	idx.mu.RLock()
	defer idx.mu.RUnlock()

	var out []GroupCapacityView
	for _, g := range idx.groups {
		if g.ModelID != modelID || !g.IsServable() {
			continue
		}
		leader, ok := g.Leader()
		if !ok {
			continue
		}
		out = append(out, GroupCapacityView{
			GroupID:      g.GroupID,
			ModelID:      g.ModelID,
			LeaderID:     leader.ProviderID,
			LogicalSlots: g.LogicalSlots,
			Trust:        g.GroupTrust(),
			Servable:     true,
		})
	}
	return out
}

// LogicalCapacity is the total capacity groups contribute for a model.
//
// Counted once per GROUP. Summing member capacity would report 2x what the
// pair can run, because both members serve the same request.
func (idx *DistributedGroupIndex) LogicalCapacity(modelID string) int {
	total := 0
	for _, v := range idx.ServableGroups(modelID) {
		total += v.LogicalSlots
	}
	return total
}

// ExcludedProviders lists every provider bound into a group.
//
// The scheduler subtracts these from its single-provider candidate set so a
// grouped rank is never dispatched to on its own.
func (idx *DistributedGroupIndex) ExcludedProviders() map[string]struct{} {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	out := make(map[string]struct{}, len(idx.byMember))
	for providerID := range idx.byMember {
		out[providerID] = struct{}{}
	}
	return out
}

// HandleProviderLost fails whatever group the provider belonged to.
//
// Returns the affected group so the caller can drain in-flight requests.
func (idx *DistributedGroupIndex) HandleProviderLost(providerID string, now time.Time) (*DistributedGroup, bool) {
	idx.mu.Lock()
	defer idx.mu.Unlock()
	groupID, ok := idx.byMember[providerID]
	if !ok {
		return nil, false
	}
	g, ok := idx.groups[groupID]
	if !ok {
		return nil, false
	}
	_ = g.MarkMemberLost(providerID, now)
	idx.emitLocked(GroupEventFailed, g)
	return g, true
}

// ExpireSchedules drains groups whose schedule window has closed.
//
// Returns the groups moved to draining. Schedule expiry is a normal close, so
// callers must not treat these as faults.
func (idx *DistributedGroupIndex) ExpireSchedules(now time.Time) []*DistributedGroup {
	idx.mu.Lock()
	defer idx.mu.Unlock()

	var drained []*DistributedGroup
	for _, g := range idx.groups {
		if g.State != GroupReady || g.ScheduleEnd.IsZero() {
			continue
		}
		if now.Before(g.ScheduleEnd) {
			continue
		}
		if err := g.Transition(GroupDraining, GroupCloseScheduleWindowEnded, now); err == nil {
			drained = append(drained, g)
			idx.emitLocked(GroupEventClosed, g)
		}
	}
	return drained
}

// --- Observation -----------------------------------------------------------

// GroupEvent is something worth reporting about a group's life.
//
// Emitted from the index rather than the call sites so every path that changes
// group state -- formation, readiness, member loss, schedule expiry -- reports
// through one place. Metrics that are only emitted from the happy path are how
// a silent failure mode stays silent.
type GroupEvent struct {
	Kind    GroupEventKind
	GroupID string
	ModelID string
	Reason  GroupCloseReason
}

// GroupEventKind is a closed set, so it is safe as a bounded metric tag.
type GroupEventKind string

const (
	GroupEventFormed GroupEventKind = "formed"
	GroupEventReady  GroupEventKind = "ready"
	GroupEventClosed GroupEventKind = "closed"
	GroupEventFailed GroupEventKind = "failed"
)

// GroupObserver receives group events. Implementations must not block: they
// run on the paths that change group state.
type GroupObserver interface {
	OnGroupEvent(GroupEvent)
}

// GroupObserverFunc adapts a closure to GroupObserver.
type GroupObserverFunc func(GroupEvent)

// OnGroupEvent calls the closure.
func (f GroupObserverFunc) OnGroupEvent(e GroupEvent) { f(e) }

// SetObserver attaches an observer. Nil detaches it.
func (idx *DistributedGroupIndex) SetObserver(observer GroupObserver) {
	idx.mu.Lock()
	defer idx.mu.Unlock()
	idx.observer = observer
}

// emitLocked reports an event. Callers must hold idx.mu.
func (idx *DistributedGroupIndex) emitLocked(kind GroupEventKind, g *DistributedGroup) {
	if idx.observer == nil {
		return
	}
	idx.observer.OnGroupEvent(GroupEvent{
		Kind:    kind,
		GroupID: g.GroupID,
		ModelID: g.ModelID,
		Reason:  g.CloseReason,
	})
}

// ExpireLoading fails groups that never finished loading.
//
// The counterpart to ExpireSchedules, and the one that actually matters for
// safety: `loading` is only exited by every member reporting ready, so a
// member that loads slowly, crashes mid-load, or never calls back would
// otherwise pin BOTH providers out of single-node scheduling indefinitely.
// A stalled formation must release its members the same way an unresolved
// PREPARE does.
//
// Returns the groups moved to failed so the caller can tell the members.
func (idx *DistributedGroupIndex) ExpireLoading(now time.Time) []*DistributedGroup {
	idx.mu.Lock()
	defer idx.mu.Unlock()

	var stalled []*DistributedGroup
	for _, g := range idx.groups {
		if g.State != GroupLoading || g.LoadDeadline.IsZero() {
			continue
		}
		if now.Before(g.LoadDeadline) {
			continue
		}
		if err := g.Transition(GroupFailed, GroupCloseLoadFailed, now); err == nil {
			stalled = append(stalled, g)
			idx.emitLocked(GroupEventFailed, g)
		}
	}
	return stalled
}
