package api

// Stage 9: the follower rank gets its own sealed copy of every request, and a
// dispatch that cannot reach it fails rather than hanging the leader.

import (
	"context"
	"encoding/base64"
	"errors"
	"io"
	"log/slog"
	"testing"
	"time"

	"github.com/eigeninference/d-inference/coordinator/registry"
)

// A key the coordinator can actually seal to.
func testSealingKey(t *testing.T, seed byte) string {
	t.Helper()
	raw := make([]byte, 32)
	for i := range raw {
		raw[i] = seed + byte(i)
	}
	return base64.StdEncoding.EncodeToString(raw)
}

func participationGroup(t *testing.T, servable bool) *registry.DistributedGroup {
	t.Helper()
	now := time.Now()
	state := registry.GroupReady
	if !servable {
		state = registry.GroupLoading
	}
	return &registry.DistributedGroup{
		GroupID:    "grp-1",
		Generation: 1,
		ModelID:    "gpt-oss-120b",
		State:      state,
		Members: []registry.GroupMember{
			{ProviderID: "leader", Rank: 0, TrustLevel: registry.TrustHardware,
				SealingKey: testSealingKey(t, 1), Ready: servable},
			{ProviderID: "follower", Rank: 1, TrustLevel: registry.TrustHardware,
				SealingKey: testSealingKey(t, 90), Ready: servable},
		},
		LogicalSlots: 4,
		CreatedAt:    now,
		UpdatedAt:    now,
	}
}

func participationServer(t *testing.T, groups ...*registry.DistributedGroup) *Server {
	t.Helper()
	reg := registry.New(slog.New(slog.NewTextHandler(io.Discard, nil)))
	if len(groups) > 0 {
		idx := registry.NewDistributedGroupIndex()
		for _, g := range groups {
			if err := idx.Upsert(g); err != nil {
				t.Fatalf("Upsert: %v", err)
			}
		}
		reg.SetDistributedGroups(idx)
	}
	return &Server{registry: reg}
}

func noopWire(requestID, ephemeralPublicKey, ciphertext string) any {
	return map[string]string{
		"type":       "inference_request",
		"request_id": requestID,
		"epk":        ephemeralPublicKey,
		"ciphertext": ciphertext,
	}
}

// The default path. Distributed serving off, or provider ungrouped: no fan-out
// and no cost.
func TestNoFanOutWhenProviderIsNotGrouped(t *testing.T) {
	s := participationServer(t)
	called := false
	err := s.dispatchGroupFollowers(
		context.Background(), "solo-provider", "req-1", []byte("body"), noopWire,
		func(string) *registry.Provider {
			called = true
			return nil
		})
	if err != nil {
		t.Fatalf("ungrouped dispatch must be a no-op, got %v", err)
	}
	if called {
		t.Fatal("must not look up providers when nothing is grouped")
	}
}

// A group that is not yet servable must not have work fanned out to it.
func TestNoFanOutForANotYetServableGroup(t *testing.T) {
	s := participationServer(t, participationGroup(t, false))
	called := false
	err := s.dispatchGroupFollowers(
		context.Background(), "leader", "req-1", []byte("body"), noopWire,
		func(string) *registry.Provider {
			called = true
			return nil
		})
	if err != nil {
		t.Fatalf("expected no-op, got %v", err)
	}
	if called {
		t.Fatal("a loading group must not receive requests")
	}
}

// A follower is never dispatched to directly, so it must not fan out again and
// send itself a second copy.
func TestFollowerDoesNotFanOut(t *testing.T) {
	s := participationServer(t, participationGroup(t, true))
	called := false
	err := s.dispatchGroupFollowers(
		context.Background(), "follower", "req-1", []byte("body"), noopWire,
		func(string) *registry.Provider {
			called = true
			return nil
		})
	if err != nil {
		t.Fatalf("expected no-op, got %v", err)
	}
	if called {
		t.Fatal("a follower must not fan out")
	}
}

// The core failure mode this exists to prevent: a leader running without its
// follower blocks on the first all-reduce until the deadline.
func TestDispatchFailsWhenTheFollowerIsNotConnected(t *testing.T) {
	s := participationServer(t, participationGroup(t, true))

	err := s.dispatchGroupFollowers(
		context.Background(), "leader", "req-1", []byte("body"), noopWire,
		func(id string) *registry.Provider {
			return nil // follower offline
		})
	if !errors.Is(err, ErrGroupFollowerUnavailable) {
		t.Fatalf("expected ErrGroupFollowerUnavailable, got %v", err)
	}
}

// A follower present but with no live websocket is equally unusable.
func TestDispatchFailsWhenTheFollowerHasNoConnection(t *testing.T) {
	s := participationServer(t, participationGroup(t, true))

	err := s.dispatchGroupFollowers(
		context.Background(), "leader", "req-1", []byte("body"), noopWire,
		func(id string) *registry.Provider {
			return &registry.Provider{ID: id} // Conn is nil
		})
	if !errors.Is(err, ErrGroupFollowerUnavailable) {
		t.Fatalf("expected ErrGroupFollowerUnavailable, got %v", err)
	}
}

// A malformed member key must fail the dispatch rather than silently skipping
// the follower.
func TestDispatchFailsOnAnUnusableFollowerKey(t *testing.T) {
	g := participationGroup(t, true)
	g.Members[1].SealingKey = "not-base64!!"
	s := participationServer(t, g)

	err := s.dispatchGroupFollowers(
		context.Background(), "leader", "req-1", []byte("body"), noopWire,
		func(id string) *registry.Provider {
			return &registry.Provider{ID: id}
		})
	if err == nil {
		t.Fatal("an unusable follower key must fail the dispatch")
	}
}

// groupFollowersFor is the lookup the fan-out is built on.
func TestGroupFollowersForIdentifiesTheNonLeaderMembers(t *testing.T) {
	s := participationServer(t, participationGroup(t, true))

	group, followers := s.groupFollowersFor("leader")
	if group == nil {
		t.Fatal("expected the leader's group")
	}
	if len(followers) != 1 || followers[0].ProviderID != "follower" {
		t.Fatalf("expected exactly the follower, got %+v", followers)
	}

	if g, f := s.groupFollowersFor("unknown"); g != nil || f != nil {
		t.Fatal("an ungrouped provider must yield nothing")
	}
}

// Detaching the index is the rollback path and must restore ordinary dispatch.
func TestDetachingTheIndexStopsFanOut(t *testing.T) {
	s := participationServer(t, participationGroup(t, true))
	if g, _ := s.groupFollowersFor("leader"); g == nil {
		t.Fatal("precondition: leader should be grouped")
	}

	s.registry.SetDistributedGroups(nil)

	if g, f := s.groupFollowersFor("leader"); g != nil || f != nil {
		t.Fatal("detaching must stop fan-out immediately")
	}
	called := false
	if err := s.dispatchGroupFollowers(
		context.Background(), "leader", "req-1", []byte("body"), noopWire,
		func(string) *registry.Provider { called = true; return nil },
	); err != nil {
		t.Fatalf("expected no-op after detach, got %v", err)
	}
	if called {
		t.Fatal("no lookups after detach")
	}
}
