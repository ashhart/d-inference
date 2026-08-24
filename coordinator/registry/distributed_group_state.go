// Package registry: distributed serving groups.
//
// Stage 8. A TP2+EP2 pair is exposed to routing as ONE logical serving unit.
// The states here mirror the provider-side GroupLifecycle in
// provider-swift/Sources/ProviderCore/Distributed/GroupLifecycle.swift; the two
// must stay symmetric or the coordinator will route to a group the members do
// not believe is ready.
//
// The single most important rule in this file: a group is servable only when
// EVERY member is ready. Anything less and the coordinator is dispatching to a
// pair that cannot complete the request.
package registry

import (
	"errors"
	"fmt"
	"sort"
	"time"
)

// GroupState is the coordinator's view of a distributed serving group.
type GroupState string

const (
	GroupForming   GroupState = "forming"   // members selected, not yet validated
	GroupPreparing GroupState = "preparing" // PREPARE issued, awaiting votes
	GroupLoading   GroupState = "loading"   // members committing weights
	GroupReady     GroupState = "ready"     // servable
	GroupDraining  GroupState = "draining"  // finishing in-flight work only
	GroupUnloading GroupState = "unloading" // releasing weights
	GroupFailed    GroupState = "failed"    // terminal until torn down
)

// GroupCloseReason records why a group stopped serving.
//
// ScheduleWindowEnded is deliberately not an error: a provider leaving its
// advertised window is normal operation and must not be alerted on or retried.
type GroupCloseReason string

const (
	GroupCloseScheduleWindowEnded GroupCloseReason = "schedule_window_ended"
	GroupCloseIdleTimeout         GroupCloseReason = "idle_timeout"
	GroupCloseOperatorRequested   GroupCloseReason = "operator_requested"
	GroupCloseMemberLost          GroupCloseReason = "member_lost"
	GroupCloseLoadFailed          GroupCloseReason = "load_failed"
	GroupCloseCollectiveFailure   GroupCloseReason = "collective_failure"
)

// Errors returned by group state handling.
var (
	ErrGroupNotFound        = errors.New("registry: distributed group not found")
	ErrGroupNotReady        = errors.New("registry: distributed group not ready")
	ErrGroupMemberMissing   = errors.New("registry: distributed group member missing")
	ErrGroupIllegalMove     = errors.New("registry: illegal distributed group transition")
	ErrGroupDuplicateRank   = errors.New("registry: duplicate rank in distributed group")
	ErrGroupWrongMemberSize = errors.New("registry: distributed group must have exactly 2 members")
)

// GroupMember is one provider's role in a group.
type GroupMember struct {
	ProviderID string     `json:"provider_id"`
	Rank       int        `json:"rank"`
	TrustLevel TrustLevel `json:"trust_level"`
	// SealingKey is the member's attested X25519 public key. The coordinator
	// seals a SEPARATE copy of every request to each member's key; there is no
	// relay through rank 0.
	SealingKey string `json:"sealing_key"`
	// Ready is this member's own confirmation that it is serving.
	Ready bool `json:"ready"`
}

// DistributedGroup is one logical serving unit backed by two providers.
type DistributedGroup struct {
	GroupID    string     `json:"group_id"`
	Generation uint64     `json:"generation"`
	ModelID    string     `json:"model_id"`
	ModelHash  string     `json:"model_hash"`
	State      GroupState `json:"state"`
	// Members sorted by rank; rank 0 is the leader and capacity authority.
	Members []GroupMember `json:"members"`
	// LogicalSlots is the capacity of the GROUP, not the sum of its members.
	LogicalSlots int       `json:"logical_slots"`
	ScheduleEnd  time.Time `json:"schedule_end"`
	// LoadDeadline bounds how long the group may sit in `loading`.
	//
	// A group whose members never report ready would otherwise hold BOTH
	// providers out of single-node scheduling forever: readiness is the only
	// exit from `loading`, and nothing else times it out. Zero disables the
	// bound, which is only appropriate in tests.
	LoadDeadline time.Time        `json:"load_deadline,omitempty"`
	CloseReason  GroupCloseReason `json:"close_reason,omitempty"`
	CreatedAt    time.Time        `json:"created_at"`
	UpdatedAt    time.Time        `json:"updated_at"`
}

// Leader returns the rank-0 member, which owns sampling, capacity reporting
// and the idle timeout.
func (g *DistributedGroup) Leader() (GroupMember, bool) {
	for _, m := range g.Members {
		if m.Rank == 0 {
			return m, true
		}
	}
	return GroupMember{}, false
}

// Member returns the member with the given provider ID.
func (g *DistributedGroup) Member(providerID string) (GroupMember, bool) {
	for _, m := range g.Members {
		if m.ProviderID == providerID {
			return m, true
		}
	}
	return GroupMember{}, false
}

// Contains reports whether a provider belongs to this group.
func (g *DistributedGroup) Contains(providerID string) bool {
	_, ok := g.Member(providerID)
	return ok
}

// AllMembersReady reports whether every member confirmed readiness.
//
// Partial readiness is never servable: dispatching to a pair where one member
// has not loaded produces a request that cannot complete, and the collective
// will block until its deadline rather than fail fast.
func (g *DistributedGroup) AllMembersReady() bool {
	if len(g.Members) == 0 {
		return false
	}
	for _, m := range g.Members {
		if !m.Ready {
			return false
		}
	}
	return true
}

// IsServable reports whether the coordinator may route to this group.
func (g *DistributedGroup) IsServable() bool {
	return g.State == GroupReady && g.AllMembersReady()
}

// GroupTrust is the MINIMUM trust across members.
//
// A group is exactly as trustworthy as its weakest member: plaintext reaches
// every rank, so pairing a hardware-attested provider with a self-signed one
// gives self-signed handling of the prompt.
func (g *DistributedGroup) GroupTrust() TrustLevel {
	if len(g.Members) == 0 {
		return TrustNone
	}
	lowest := g.Members[0].TrustLevel
	for _, m := range g.Members[1:] {
		if trustRank(m.TrustLevel) < trustRank(lowest) {
			lowest = m.TrustLevel
		}
	}
	return lowest
}

// Validate checks structural invariants that must hold for any group.
func (g *DistributedGroup) Validate() error {
	if len(g.Members) != 2 {
		return fmt.Errorf("%w: got %d", ErrGroupWrongMemberSize, len(g.Members))
	}
	seenRank := map[int]bool{}
	seenProvider := map[string]bool{}
	for _, m := range g.Members {
		if seenRank[m.Rank] {
			return fmt.Errorf("%w: rank %d", ErrGroupDuplicateRank, m.Rank)
		}
		seenRank[m.Rank] = true
		if seenProvider[m.ProviderID] {
			return fmt.Errorf("registry: provider %s appears twice in group", m.ProviderID)
		}
		seenProvider[m.ProviderID] = true
		if m.Rank != 0 && m.Rank != 1 {
			return fmt.Errorf("registry: rank %d outside the v1 two-rank group", m.Rank)
		}
		if m.SealingKey == "" {
			return fmt.Errorf("registry: member %s has no sealing key", m.ProviderID)
		}
	}
	if !seenRank[0] {
		return fmt.Errorf("%w: no rank 0", ErrGroupMemberMissing)
	}
	return nil
}

// SortMembers orders members by rank so downstream code can rely on index 0
// being the leader.
func (g *DistributedGroup) SortMembers() {
	sort.Slice(g.Members, func(i, j int) bool { return g.Members[i].Rank < g.Members[j].Rank })
}

// groupTransitions is the legal state graph, mirroring the provider side.
var groupTransitions = map[GroupState][]GroupState{
	GroupForming:   {GroupPreparing, GroupFailed, GroupUnloading},
	GroupPreparing: {GroupLoading, GroupFailed, GroupUnloading},
	GroupLoading:   {GroupReady, GroupFailed, GroupUnloading},
	GroupReady:     {GroupDraining, GroupFailed, GroupUnloading},
	GroupDraining:  {GroupUnloading, GroupFailed},
	GroupUnloading: {},
	GroupFailed:    {GroupUnloading},
}

// CanTransition reports whether the group may move to next.
func (g *DistributedGroup) CanTransition(next GroupState) bool {
	for _, allowed := range groupTransitions[g.State] {
		if allowed == next {
			return true
		}
	}
	return false
}

// Transition moves the group to next, or returns ErrGroupIllegalMove.
func (g *DistributedGroup) Transition(next GroupState, reason GroupCloseReason, now time.Time) error {
	if !g.CanTransition(next) {
		return fmt.Errorf("%w: %s -> %s", ErrGroupIllegalMove, g.State, next)
	}
	g.State = next
	if reason != "" {
		g.CloseReason = reason
	}
	g.UpdatedAt = now
	return nil
}

// MarkMemberReady records one member's readiness confirmation.
//
// A group only becomes ready when the LAST member confirms; the coordinator
// never infers readiness from one member's word about another.
func (g *DistributedGroup) MarkMemberReady(providerID string, now time.Time) error {
	found := false
	for i := range g.Members {
		if g.Members[i].ProviderID == providerID {
			g.Members[i].Ready = true
			found = true
			break
		}
	}
	if !found {
		return fmt.Errorf("%w: %s", ErrGroupMemberMissing, providerID)
	}
	g.UpdatedAt = now
	if g.State == GroupLoading && g.AllMembersReady() {
		g.State = GroupReady
	}
	return nil
}

// MarkMemberLost fails the group when any member drops.
//
// There is no degraded mode: half a group cannot serve, so losing one member
// takes the whole group out of rotation immediately rather than leaving
// requests to time out against a missing peer.
func (g *DistributedGroup) MarkMemberLost(providerID string, now time.Time) error {
	if !g.Contains(providerID) {
		return fmt.Errorf("%w: %s", ErrGroupMemberMissing, providerID)
	}
	for i := range g.Members {
		if g.Members[i].ProviderID == providerID {
			g.Members[i].Ready = false
		}
	}
	if g.State != GroupUnloading {
		g.State = GroupFailed
		g.CloseReason = GroupCloseMemberLost
	}
	g.UpdatedAt = now
	return nil
}
