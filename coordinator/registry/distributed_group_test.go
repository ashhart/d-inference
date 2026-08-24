package registry

// Stage 8: the coordinator routes only to fully ready groups, seals to both
// attested members independently, and never counts grouped ranks as
// independent capacity.

import (
	"errors"
	"fmt"
	"testing"
	"time"

	"github.com/eigeninference/d-inference/coordinator/protocol"
)

func testGroup(state GroupState, ready bool) *DistributedGroup {
	now := time.Now()
	return &DistributedGroup{
		GroupID:    "grp-1",
		Generation: 1,
		ModelID:    "gpt-oss-120b",
		ModelHash:  "abc123",
		State:      state,
		Members: []GroupMember{
			{ProviderID: "p0", Rank: 0, TrustLevel: TrustHardware, SealingKey: "key0", Ready: ready},
			{ProviderID: "p1", Rank: 1, TrustLevel: TrustHardware, SealingKey: "key1", Ready: ready},
		},
		LogicalSlots: 4,
		CreatedAt:    now,
		UpdatedAt:    now,
	}
}

// --- Servability -----------------------------------------------------------

// A group is servable only when EVERY member is ready. Dispatching to a pair
// where one member has not loaded produces a request that cannot complete.
func TestGroupIsServableOnlyWhenAllMembersReady(t *testing.T) {
	g := testGroup(GroupReady, true)
	if !g.IsServable() {
		t.Fatal("fully ready group must be servable")
	}

	g.Members[1].Ready = false
	if g.IsServable() {
		t.Fatal("group with one unready member must NOT be servable")
	}

	partial := testGroup(GroupLoading, true)
	if partial.IsServable() {
		t.Fatal("a loading group must not be servable even with members ready")
	}
}

func TestGroupBecomesReadyOnlyWhenLastMemberConfirms(t *testing.T) {
	g := testGroup(GroupLoading, false)
	now := time.Now()

	if err := g.MarkMemberReady("p0", now); err != nil {
		t.Fatalf("MarkMemberReady(p0): %v", err)
	}
	if g.State == GroupReady {
		t.Fatal("group must not be ready after only one member confirms")
	}

	if err := g.MarkMemberReady("p1", now); err != nil {
		t.Fatalf("MarkMemberReady(p1): %v", err)
	}
	if g.State != GroupReady || !g.IsServable() {
		t.Fatalf("group should be ready after both confirm, got %s", g.State)
	}
}

func TestUnknownMemberCannotConfirmReadiness(t *testing.T) {
	g := testGroup(GroupLoading, false)
	if err := g.MarkMemberReady("stranger", time.Now()); !errors.Is(err, ErrGroupMemberMissing) {
		t.Fatalf("expected ErrGroupMemberMissing, got %v", err)
	}
}

// Losing one member takes the whole group out immediately; there is no
// degraded mode, and leaving it listed would strand requests on a missing peer.
func TestLosingOneMemberFailsTheGroup(t *testing.T) {
	g := testGroup(GroupReady, true)
	if err := g.MarkMemberLost("p1", time.Now()); err != nil {
		t.Fatalf("MarkMemberLost: %v", err)
	}
	if g.State != GroupFailed {
		t.Fatalf("expected failed, got %s", g.State)
	}
	if g.CloseReason != GroupCloseMemberLost {
		t.Fatalf("expected member_lost, got %s", g.CloseReason)
	}
	if g.IsServable() {
		t.Fatal("a failed group must not be servable")
	}
}

// --- Trust -----------------------------------------------------------------

// Plaintext reaches every rank, so a group is exactly as trustworthy as its
// weakest member.
func TestGroupTrustIsTheMinimumOfItsMembers(t *testing.T) {
	g := testGroup(GroupReady, true)
	g.Members[1].TrustLevel = TrustSelfSigned
	if got := g.GroupTrust(); got != TrustSelfSigned {
		t.Fatalf("expected self_signed, got %s", got)
	}

	if err := EnforceGroupTrust(g, TrustHardware); !errors.Is(err, ErrGroupTrustBelowMinimum) {
		t.Fatalf("expected ErrGroupTrustBelowMinimum, got %v", err)
	}
	if err := EnforceGroupTrust(g, TrustSelfSigned); err != nil {
		t.Fatalf("self_signed floor should pass: %v", err)
	}
}

// --- Structural validation -------------------------------------------------

func TestGroupValidationRejectsMalformedGroups(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(*DistributedGroup)
		want   error
	}{
		{"one member", func(g *DistributedGroup) { g.Members = g.Members[:1] }, ErrGroupWrongMemberSize},
		{"duplicate rank", func(g *DistributedGroup) { g.Members[1].Rank = 0 }, ErrGroupDuplicateRank},
		{"no rank 0", func(g *DistributedGroup) {
			g.Members[0].Rank = 1
			g.Members[1].Rank = 0
			g.Members[0].Rank = 1
			g.Members[1].Rank = 1
		}, ErrGroupDuplicateRank},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			g := testGroup(GroupReady, true)
			tc.mutate(g)
			err := g.Validate()
			if err == nil {
				t.Fatal("expected validation failure")
			}
			if tc.want != nil && !errors.Is(err, tc.want) {
				t.Fatalf("expected %v, got %v", tc.want, err)
			}
		})
	}
}

func TestGroupRejectsMemberWithoutSealingKey(t *testing.T) {
	g := testGroup(GroupReady, true)
	g.Members[1].SealingKey = ""
	if err := g.Validate(); err == nil {
		t.Fatal("a member without a sealing key must be rejected")
	}
}

// --- Transitions -----------------------------------------------------------

func TestGroupTransitionsFollowTheLifecycle(t *testing.T) {
	now := time.Now()
	g := testGroup(GroupForming, false)
	for _, next := range []GroupState{GroupPreparing, GroupLoading, GroupReady, GroupDraining, GroupUnloading} {
		if err := g.Transition(next, "", now); err != nil {
			t.Fatalf("transition to %s: %v", next, err)
		}
	}

	bad := testGroup(GroupPreparing, false)
	if err := bad.Transition(GroupReady, "", now); !errors.Is(err, ErrGroupIllegalMove) {
		t.Fatalf("preparing -> ready must be illegal, got %v", err)
	}
}

// Schedule expiry is normal operation, not a fault.
func TestScheduleExpiryDrainsWithNonErrorReason(t *testing.T) {
	idx := NewDistributedGroupIndex()
	g := testGroup(GroupReady, true)
	g.ScheduleEnd = time.Now().Add(-time.Minute)
	if err := idx.Upsert(g); err != nil {
		t.Fatalf("Upsert: %v", err)
	}

	drained := idx.ExpireSchedules(time.Now())
	if len(drained) != 1 {
		t.Fatalf("expected 1 drained group, got %d", len(drained))
	}
	if drained[0].CloseReason != GroupCloseScheduleWindowEnded {
		t.Fatalf("expected schedule_window_ended, got %s", drained[0].CloseReason)
	}
	if drained[0].IsServable() {
		t.Fatal("a draining group must stop being servable")
	}
}

// --- Capacity --------------------------------------------------------------

// The core capacity invariant: a ready pair is ONE logical slot, not two
// providers' worth.
func TestGroupCountsAsOneLogicalUnitNotTwoProviders(t *testing.T) {
	idx := NewDistributedGroupIndex()
	g := testGroup(GroupReady, true)
	if err := idx.Upsert(g); err != nil {
		t.Fatalf("Upsert: %v", err)
	}

	views := idx.ServableGroups("gpt-oss-120b")
	if len(views) != 1 {
		t.Fatalf("expected exactly 1 servable unit, got %d", len(views))
	}
	if views[0].LeaderID != "p0" {
		t.Fatalf("expected leader p0, got %s", views[0].LeaderID)
	}
	if got := idx.LogicalCapacity("gpt-oss-120b"); got != 4 {
		t.Fatalf("expected group capacity 4 counted once, got %d", got)
	}
}

// Both ranks must be excluded from ordinary single-provider scheduling: their
// memory is committed to the group.
func TestGroupedProvidersAreExcludedFromSoloScheduling(t *testing.T) {
	idx := NewDistributedGroupIndex()
	if err := idx.Upsert(testGroup(GroupReady, true)); err != nil {
		t.Fatalf("Upsert: %v", err)
	}
	excluded := idx.ExcludedProviders()
	for _, id := range []string{"p0", "p1"} {
		if _, ok := excluded[id]; !ok {
			t.Fatalf("%s must be excluded from solo scheduling", id)
		}
	}
	if !idx.IsGrouped("p1") {
		t.Fatal("rank 1 must report as grouped")
	}
	if idx.IsGrouped("unrelated") {
		t.Fatal("ungrouped provider must not report as grouped")
	}
}

// Even a loading or draining group holds both providers' memory.
func TestProvidersStayExcludedWhileGroupIsNotYetReady(t *testing.T) {
	idx := NewDistributedGroupIndex()
	if err := idx.Upsert(testGroup(GroupLoading, false)); err != nil {
		t.Fatalf("Upsert: %v", err)
	}
	if !idx.IsGrouped("p0") || !idx.IsGrouped("p1") {
		t.Fatal("members of a loading group must still be excluded")
	}
	if len(idx.ServableGroups("gpt-oss-120b")) != 0 {
		t.Fatal("a loading group must contribute no capacity")
	}
}

func TestLosingAProviderFailsItsGroupThroughTheIndex(t *testing.T) {
	idx := NewDistributedGroupIndex()
	if err := idx.Upsert(testGroup(GroupReady, true)); err != nil {
		t.Fatalf("Upsert: %v", err)
	}
	g, ok := idx.HandleProviderLost("p1", time.Now())
	if !ok {
		t.Fatal("expected the group to be found")
	}
	if g.State != GroupFailed {
		t.Fatalf("expected failed, got %s", g.State)
	}
	if idx.LogicalCapacity("gpt-oss-120b") != 0 {
		t.Fatal("a failed group must contribute no capacity")
	}
}

// --- Manifest and replay ---------------------------------------------------

func testManifest(now time.Time) *protocol.GroupManifest {
	return &protocol.GroupManifest{
		GroupID:    "grp-1",
		Generation: 1,
		ModelID:    "gpt-oss-120b",
		ModelHash:  "abc123",
		Members: []protocol.GroupManifestMember{
			{ProviderID: "p0", Rank: 0, SealingKey: "key0", CodeIdentity: "id0", TrustLevel: "hardware"},
			{ProviderID: "p1", Rank: 1, SealingKey: "key1", CodeIdentity: "id1", TrustLevel: "hardware"},
		},
		IssuedAt:  now,
		ExpiresAt: now.Add(protocol.GroupManifestLifetime),
		Nonce:     "nonce-1",
		Signature: "sig",
	}
}

func TestManifestNonceIsSingleUse(t *testing.T) {
	now := time.Now()
	guard := NewGroupReplayGuard(NewMemoryNonceStore())
	m := testManifest(now)

	if err := guard.Admit(m, now); err != nil {
		t.Fatalf("first use should succeed: %v", err)
	}
	if err := guard.Admit(m, now); !errors.Is(err, protocol.ErrManifestReplayed) {
		t.Fatalf("replay must be rejected, got %v", err)
	}
}

// A spent nonce must stay remembered past expiry, or the clock-skew grace
// period reopens the replay window it was meant to close.
func TestSpentNonceIsRetainedPastExpiry(t *testing.T) {
	now := time.Now()
	store := NewMemoryNonceStore()
	guard := NewGroupReplayGuard(store)
	m := testManifest(now)

	if err := guard.Admit(m, now); err != nil {
		t.Fatalf("Admit: %v", err)
	}

	// Just past expiry but inside the retention window: still remembered.
	store.Purge(m.ExpiresAt.Add(time.Second))
	if store.Len() != 1 {
		t.Fatal("nonce must still be retained just after expiry")
	}

	// Past retention: safe to forget, and the manifest is expired anyway.
	store.Purge(m.ExpiresAt.Add(protocol.GroupReplayRetention).Add(time.Second))
	if store.Len() != 0 {
		t.Fatal("nonce should be purged after the retention window")
	}
}

func TestManifestTimeWindowIsEnforcedWithSkewTolerance(t *testing.T) {
	now := time.Now()
	m := testManifest(now)

	if err := m.Validate(now.Add(protocol.GroupManifestLifetime + 5*time.Second)); err != nil {
		t.Fatalf("within clock skew should be tolerated: %v", err)
	}
	if err := m.Validate(now.Add(protocol.GroupManifestLifetime + 2*protocol.GroupManifestClockSkew)); !errors.Is(err, protocol.ErrManifestExpired) {
		t.Fatalf("expected expired, got %v", err)
	}
	if err := m.Validate(now.Add(-2 * protocol.GroupManifestClockSkew)); !errors.Is(err, protocol.ErrManifestNotYetValid) {
		t.Fatalf("expected not-yet-valid, got %v", err)
	}
}

func TestUnsignedOrMalformedManifestIsRejected(t *testing.T) {
	now := time.Now()

	unsigned := testManifest(now)
	unsigned.Signature = ""
	if err := unsigned.Validate(now); !errors.Is(err, protocol.ErrManifestUnsigned) {
		t.Fatalf("expected unsigned error, got %v", err)
	}

	noKey := testManifest(now)
	noKey.Members[1].SealingKey = ""
	if err := noKey.Validate(now); !errors.Is(err, protocol.ErrManifestMalformed) {
		t.Fatalf("expected malformed error, got %v", err)
	}

	oneMember := testManifest(now)
	oneMember.Members = oneMember.Members[:1]
	if err := oneMember.Validate(now); !errors.Is(err, protocol.ErrManifestMalformed) {
		t.Fatalf("expected malformed error, got %v", err)
	}
}

// A replacement group must carry a fresh nonce, so the old authorization
// cannot be reused to rejoin.
func TestReplacementGroupNeedsAFreshNonce(t *testing.T) {
	now := time.Now()
	guard := NewGroupReplayGuard(NewMemoryNonceStore())

	first := testManifest(now)
	if err := guard.Admit(first, now); err != nil {
		t.Fatalf("first formation: %v", err)
	}

	replacement := testManifest(now)
	replacement.Generation = 2
	replacement.Nonce = "nonce-2"
	if err := guard.Admit(replacement, now); err != nil {
		t.Fatalf("replacement with fresh nonce should succeed: %v", err)
	}

	reused := testManifest(now)
	reused.Generation = 3
	if err := guard.Admit(reused, now); !errors.Is(err, protocol.ErrManifestReplayed) {
		t.Fatalf("reusing an old nonce must fail, got %v", err)
	}
}

// --- Sealing ---------------------------------------------------------------

// Each member is a final decryption endpoint and must be sealed to
// independently against its OWN attested key. Relaying via rank 0 would put
// plaintext on the wire between providers.
func TestEveryMemberGetsItsOwnIndependentlySealedRequest(t *testing.T) {
	g := testGroup(GroupReady, true)
	seal := func(plaintext []byte, key string) ([]byte, error) {
		return []byte(fmt.Sprintf("sealed(%s|%s)", key, plaintext)), nil
	}

	sealed, err := SealRequestForGroup(g, []byte("prompt"), "digest-1", seal)
	if err != nil {
		t.Fatalf("SealRequestForGroup: %v", err)
	}
	if len(sealed) != 2 {
		t.Fatalf("expected 2 sealed copies, got %d", len(sealed))
	}

	keys := map[string]bool{}
	for _, s := range sealed {
		if s.RequestDigest != "digest-1" {
			t.Fatal("every member must verify the same request digest")
		}
		if keys[s.SealingKey] {
			t.Fatal("two members sealed to the same key")
		}
		keys[s.SealingKey] = true
	}
	if string(sealed[0].Ciphertext) == string(sealed[1].Ciphertext) {
		t.Fatal("ciphertexts must differ; they are sealed to different keys")
	}
	if sealed[0].Rank != 0 || sealed[1].Rank != 1 {
		t.Fatal("sealed requests must be ordered by rank")
	}
}

func TestSealingRefusesGroupsThatAreNotServable(t *testing.T) {
	seal := func(p []byte, k string) ([]byte, error) { return p, nil }
	notReady := testGroup(GroupLoading, false)
	if _, err := SealRequestForGroup(notReady, []byte("x"), "d", seal); !errors.Is(err, ErrGroupNotReady) {
		t.Fatalf("expected ErrGroupNotReady, got %v", err)
	}
}

// --- Formation -------------------------------------------------------------

func TestFormationPairsOnlyCompatibleCandidates(t *testing.T) {
	now := time.Now()
	end := now.Add(2 * time.Hour)
	base := FormationCandidate{
		ModelID: "gpt-oss-120b", ModelHash: "abc", Build: "0.8.10", Protocol: 2,
		ChipClass: "M5 Max", ScheduleEnd: end, FreeSlots: 1,
	}
	mk := func(id string, mutate func(*FormationCandidate)) FormationCandidate {
		c := base
		c.ProviderID = id
		c.SealingKey = "k" + id
		if mutate != nil {
			mutate(&c)
		}
		return c
	}

	candidates := []FormationCandidate{
		mk("a", nil),
		mk("b", nil),
		mk("c", func(c *FormationCandidate) { c.ChipClass = "M3 Max" }),
		mk("d", func(c *FormationCandidate) { c.Build = "0.8.9" }),
		mk("e", func(c *FormationCandidate) { c.Grouped = true }),
	}

	pairs := FormCompatiblePairs(candidates, now, 30*time.Minute)
	if len(pairs) != 1 {
		t.Fatalf("expected exactly 1 pair, got %d", len(pairs))
	}
	got := map[string]bool{pairs[0][0].ProviderID: true, pairs[0][1].ProviderID: true}
	if !got["a"] || !got["b"] {
		t.Fatalf("expected a+b to pair, got %v", got)
	}
}

func TestFormationSkipsPairsWithoutEnoughScheduleOverlap(t *testing.T) {
	now := time.Now()
	base := FormationCandidate{
		ModelID: "m", ModelHash: "h", Build: "b", Protocol: 1, ChipClass: "M5 Max", FreeSlots: 1,
	}
	a, b := base, base
	a.ProviderID, b.ProviderID = "a", "b"
	a.ScheduleEnd = now.Add(2 * time.Hour)
	b.ScheduleEnd = now.Add(5 * time.Minute) // closes almost immediately

	if pairs := FormCompatiblePairs([]FormationCandidate{a, b}, now, 30*time.Minute); len(pairs) != 0 {
		t.Fatalf("expected no pair, got %d", len(pairs))
	}
}

func TestFormationNeverPairsAProviderWithItself(t *testing.T) {
	now := time.Now()
	c := FormationCandidate{
		ProviderID: "a", ModelID: "m", ModelHash: "h", Build: "b", Protocol: 1,
		ChipClass: "M5 Max", ScheduleEnd: now.Add(time.Hour), FreeSlots: 1,
	}
	if pairs := FormCompatiblePairs([]FormationCandidate{c, c}, now, time.Minute); len(pairs) != 0 {
		t.Fatalf("a provider must not pair with itself, got %d pairs", len(pairs))
	}
}

// --- Observation -----------------------------------------------------------

type recordingObserver struct{ events []GroupEvent }

func (r *recordingObserver) OnGroupEvent(e GroupEvent) { r.events = append(r.events, e) }

func (r *recordingObserver) kinds() []GroupEventKind {
	out := make([]GroupEventKind, 0, len(r.events))
	for _, e := range r.events {
		out = append(out, e.Kind)
	}
	return out
}

// Metrics that only fire on the happy path are how a silent failure mode
// stays silent, so every state change must report.
func TestGroupLifecycleEventsAreObserved(t *testing.T) {
	obs := &recordingObserver{}
	idx := NewDistributedGroupIndex()
	idx.SetObserver(obs)

	// Formation, still loading: formed but not ready.
	loading := testGroup(GroupLoading, false)
	if err := idx.Upsert(loading); err != nil {
		t.Fatalf("Upsert: %v", err)
	}
	if got := obs.kinds(); len(got) != 1 || got[0] != GroupEventFormed {
		t.Fatalf("expected [formed], got %v", got)
	}

	// Becomes servable: ready reported on the TRANSITION.
	ready := testGroup(GroupReady, true)
	if err := idx.Upsert(ready); err != nil {
		t.Fatalf("Upsert: %v", err)
	}
	if got := obs.kinds(); len(got) != 2 || got[1] != GroupEventReady {
		t.Fatalf("expected ready second, got %v", got)
	}

	// A refresh of an already-servable group must NOT re-report ready, or a
	// heartbeat-driven upsert would inflate the counter.
	same := testGroup(GroupReady, true)
	if err := idx.Upsert(same); err != nil {
		t.Fatalf("Upsert: %v", err)
	}
	if got := obs.kinds(); len(got) != 2 {
		t.Fatalf("a refresh must not emit again, got %v", got)
	}

	// Member loss reports a failure carrying the reason.
	if _, ok := idx.HandleProviderLost("p1", time.Now()); !ok {
		t.Fatal("expected the group to be found")
	}
	last := obs.events[len(obs.events)-1]
	if last.Kind != GroupEventFailed {
		t.Fatalf("expected failed, got %s", last.Kind)
	}
	if last.Reason != GroupCloseMemberLost {
		t.Fatalf("expected member_lost, got %s", last.Reason)
	}
	if last.ModelID != "gpt-oss-120b" {
		t.Fatalf("event must carry the model for tagging, got %q", last.ModelID)
	}
}

func TestScheduleExpiryIsObservedAsAClose(t *testing.T) {
	obs := &recordingObserver{}
	idx := NewDistributedGroupIndex()
	idx.SetObserver(obs)

	g := testGroup(GroupReady, true)
	g.ScheduleEnd = time.Now().Add(-time.Minute)
	if err := idx.Upsert(g); err != nil {
		t.Fatalf("Upsert: %v", err)
	}
	idx.ExpireSchedules(time.Now())

	last := obs.events[len(obs.events)-1]
	if last.Kind != GroupEventClosed {
		t.Fatalf("expected closed, got %s", last.Kind)
	}
	if last.Reason != GroupCloseScheduleWindowEnded {
		t.Fatalf("expected schedule_window_ended, got %s", last.Reason)
	}
}

// With no observer attached -- the default -- nothing is emitted and nothing
// panics.
func TestIndexWorksWithoutAnObserver(t *testing.T) {
	idx := NewDistributedGroupIndex()
	if err := idx.Upsert(testGroup(GroupReady, true)); err != nil {
		t.Fatalf("Upsert: %v", err)
	}
	if _, ok := idx.HandleProviderLost("p0", time.Now()); !ok {
		t.Fatal("expected the group to be found")
	}
}
