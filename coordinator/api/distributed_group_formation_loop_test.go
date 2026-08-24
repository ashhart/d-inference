package api

// Stage 8/9: the formation loop forms groups only on unanimous consent, and
// never strands a provider on a formation that will not resolve.

import (
	"context"
	"errors"
	"io"
	"log/slog"
	"testing"
	"time"

	"github.com/eigeninference/d-inference/coordinator/protocol"
	"github.com/eigeninference/d-inference/coordinator/registry"
)

// sentFrame records one delivery attempt.
type sentFrame struct {
	providerID string
	frame      any
}

type formationHarness struct {
	controller *GroupFormationController
	server     *Server
	index      *registry.DistributedGroupIndex
	sent       []sentFrame
	sendErr    map[string]error
	now        time.Time
}

func (h *formationHarness) framesOfType(kind string) []sentFrame {
	var out []sentFrame
	for _, f := range h.sent {
		switch f.frame.(type) {
		case protocol.GroupPrepareMessage:
			if kind == protocol.TypeGroupPrepare {
				out = append(out, f)
			}
		case protocol.GroupCommitMessage:
			if kind == protocol.TypeGroupCommit {
				out = append(out, f)
			}
		case protocol.GroupAbortMessage:
			if kind == protocol.TypeGroupAbort {
				out = append(out, f)
			}
		case protocol.GroupDrainMessage:
			if kind == protocol.TypeGroupDrain {
				out = append(out, f)
			}
		}
	}
	return out
}

func newFormationHarness(t *testing.T, enabled bool) *formationHarness {
	t.Helper()
	reg := registry.New(slog.New(slog.NewTextHandler(io.Discard, nil)))
	idx := registry.NewDistributedGroupIndex()
	reg.SetDistributedGroups(idx)
	server := &Server{registry: reg}

	gate := registry.NewDistributedFeatureGate(registry.DistributedGateConfig{
		Enabled:               enabled,
		AllowedModels:         map[string]struct{}{"gpt-oss-120b": {}},
		AllowedProviderBuilds: map[string]struct{}{"0.8.10": {}},
		AllowedBackends:       map[string]struct{}{"jaccl": {}},
		AllowedChipClasses:    map[string]struct{}{"M5 Max": {}},
		MinProtocolVersion:    2,
		WorldSize:             2,
	})

	h := &formationHarness{
		server:  server,
		index:   idx,
		sendErr: map[string]error{},
		now:     time.Date(2026, 8, 24, 12, 0, 0, 0, time.UTC),
	}
	h.controller = NewGroupFormationController(
		server, gate, registry.NewGroupReplayGuard(registry.NewMemoryNonceStore()),
		DefaultGroupFormationConfig(),
		func(m *protocol.GroupManifest) (string, error) { return "signed", nil },
		func(providerID string, frame any) error {
			if err := h.sendErr[providerID]; err != nil {
				return err
			}
			h.sent = append(h.sent, sentFrame{providerID: providerID, frame: frame})
			return nil
		},
		func() time.Time { return h.now },
	)
	return h
}

func formationCandidates(h *formationHarness) []registry.FormationCandidate {
	base := registry.FormationCandidate{
		ModelID: "gpt-oss-120b", ModelHash: "abc", Build: "0.8.10", Protocol: 2,
		ChipClass: "M5 Max", ScheduleEnd: h.now.Add(4 * time.Hour), FreeSlots: 1,
		TrustLevel: registry.TrustHardware,
	}
	a, b := base, base
	a.ProviderID, a.SealingKey = "p0", "key0"
	b.ProviderID, b.SealingKey = "p1", "key1"
	return []registry.FormationCandidate{a, b}
}

// --- Gating ----------------------------------------------------------------

// The default. Nothing forms and nothing is sent.
func TestFormationDoesNothingWhenTheGateIsOff(t *testing.T) {
	h := newFormationHarness(t, false)
	if started := h.controller.Tick(formationCandidates(h)); started != 0 {
		t.Fatalf("expected 0 formations with the gate off, got %d", started)
	}
	if len(h.sent) != 0 {
		t.Fatalf("nothing may be sent with the gate off, got %d frames", len(h.sent))
	}
}

// A group is only as trustworthy as its weakest member, so the floor is
// enforced BEFORE any manifest is sent.
func TestFormationRefusesAPairBelowTheTrustFloor(t *testing.T) {
	h := newFormationHarness(t, true)
	candidates := formationCandidates(h)
	candidates[1].TrustLevel = registry.TrustSelfSigned

	if started := h.controller.Tick(candidates); started != 0 {
		t.Fatalf("expected no formation below the trust floor, got %d", started)
	}
	if len(h.framesOfType(protocol.TypeGroupPrepare)) != 0 {
		t.Fatal("no PREPARE may be sent to a pair below the trust floor")
	}
}

// --- PREPARE ---------------------------------------------------------------

func TestFormationSendsPrepareToBothMembers(t *testing.T) {
	h := newFormationHarness(t, true)
	if started := h.controller.Tick(formationCandidates(h)); started != 1 {
		t.Fatalf("expected 1 formation, got %d", started)
	}

	prepares := h.framesOfType(protocol.TypeGroupPrepare)
	if len(prepares) != 2 {
		t.Fatalf("expected PREPARE to both members, got %d", len(prepares))
	}
	seen := map[string]bool{}
	for _, p := range prepares {
		seen[p.providerID] = true
		m := p.frame.(protocol.GroupPrepareMessage).Manifest
		if m.Signature == "" {
			t.Fatal("manifest must be signed before it is sent")
		}
		if m.Nonce == "" {
			t.Fatal("manifest must carry a nonce")
		}
		if len(m.Members) != 2 {
			t.Fatalf("manifest must name both members, got %d", len(m.Members))
		}
	}
	if !seen["p0"] || !seen["p1"] {
		t.Fatalf("both members must receive PREPARE, got %v", seen)
	}
	if h.controller.PendingCount() != 1 {
		t.Fatal("the formation should be pending votes")
	}
}

// A provider already mid-formation must not be offered again, or it would be
// asked to reserve memory twice.
func TestFormationDoesNotReofferAProviderAlreadyInFlight(t *testing.T) {
	h := newFormationHarness(t, true)
	h.controller.Tick(formationCandidates(h))
	if started := h.controller.Tick(formationCandidates(h)); started != 0 {
		t.Fatalf("in-flight providers must not re-form, got %d", started)
	}
}

// Nothing was committed, so a PREPARE that cannot be delivered must release
// the reachable member rather than leave it holding a reservation.
func TestUndeliverablePrepareAbortsImmediately(t *testing.T) {
	h := newFormationHarness(t, true)
	h.sendErr["p1"] = errors.New("socket closed")

	if started := h.controller.Tick(formationCandidates(h)); started != 0 {
		t.Fatalf("expected no formation when PREPARE cannot be delivered, got %d", started)
	}
	aborts := h.framesOfType(protocol.TypeGroupAbort)
	if len(aborts) == 0 {
		t.Fatal("the reachable member must be released with an abort")
	}
	if h.controller.PendingCount() != 0 {
		t.Fatal("a failed PREPARE must not leave a pending formation")
	}
}

// --- Votes -----------------------------------------------------------------

func TestUnanimousAcceptanceCommitsAndRegistersTheGroup(t *testing.T) {
	h := newFormationHarness(t, true)
	h.controller.Tick(formationCandidates(h))
	manifest := h.framesOfType(protocol.TypeGroupPrepare)[0].frame.(protocol.GroupPrepareMessage).Manifest

	for _, id := range []string{"p0", "p1"} {
		if err := h.controller.HandleVote(protocol.GroupPrepareVoteMessage{
			GroupID: manifest.GroupID, Generation: manifest.Generation,
			ProviderID: id, Accepted: true,
		}); err != nil {
			t.Fatalf("HandleVote(%s): %v", id, err)
		}
	}

	if len(h.framesOfType(protocol.TypeGroupCommit)) != 2 {
		t.Fatal("both members must be told to commit")
	}
	group, ok := h.index.Get(manifest.GroupID)
	if !ok {
		t.Fatal("the group must be registered on commit")
	}
	if group.State != registry.GroupLoading {
		t.Fatalf("a committed group starts loading, got %s", group.State)
	}
	if group.IsServable() {
		t.Fatal("a loading group must not be servable yet")
	}
}

// One partial vote is not consent.
func TestOneVoteDoesNotCommit(t *testing.T) {
	h := newFormationHarness(t, true)
	h.controller.Tick(formationCandidates(h))
	manifest := h.framesOfType(protocol.TypeGroupPrepare)[0].frame.(protocol.GroupPrepareMessage).Manifest

	if err := h.controller.HandleVote(protocol.GroupPrepareVoteMessage{
		GroupID: manifest.GroupID, Generation: manifest.Generation,
		ProviderID: "p0", Accepted: true,
	}); err != nil {
		t.Fatalf("HandleVote: %v", err)
	}
	if len(h.framesOfType(protocol.TypeGroupCommit)) != 0 {
		t.Fatal("a single vote must not commit the group")
	}
	if h.controller.PendingCount() != 1 {
		t.Fatal("the formation should still be pending")
	}
}

// Any rejection aborts the whole formation; retrying the same pair would
// reproduce the same rejection.
func TestASingleRejectionAbortsTheFormation(t *testing.T) {
	h := newFormationHarness(t, true)
	h.controller.Tick(formationCandidates(h))
	manifest := h.framesOfType(protocol.TypeGroupPrepare)[0].frame.(protocol.GroupPrepareMessage).Manifest

	_ = h.controller.HandleVote(protocol.GroupPrepareVoteMessage{
		GroupID: manifest.GroupID, Generation: manifest.Generation,
		ProviderID: "p0", Accepted: true,
	})
	_ = h.controller.HandleVote(protocol.GroupPrepareVoteMessage{
		GroupID: manifest.GroupID, Generation: manifest.Generation,
		ProviderID: "p1", Accepted: false, Reason: "insufficient memory",
	})

	if len(h.framesOfType(protocol.TypeGroupCommit)) != 0 {
		t.Fatal("a rejected formation must not commit")
	}
	if len(h.framesOfType(protocol.TypeGroupAbort)) != 2 {
		t.Fatal("both members must be told to abort")
	}
	if _, ok := h.index.Get(manifest.GroupID); ok {
		t.Fatal("a rejected formation must not register a group")
	}
}

// A vote for a formation that no longer exists must not resurrect it.
func TestVoteForASupersededGenerationIsIgnored(t *testing.T) {
	h := newFormationHarness(t, true)
	h.controller.Tick(formationCandidates(h))
	manifest := h.framesOfType(protocol.TypeGroupPrepare)[0].frame.(protocol.GroupPrepareMessage).Manifest

	err := h.controller.HandleVote(protocol.GroupPrepareVoteMessage{
		GroupID: manifest.GroupID, Generation: manifest.Generation + 99,
		ProviderID: "p0", Accepted: true,
	})
	if !errors.Is(err, ErrFormationSuperseded) {
		t.Fatalf("expected ErrFormationSuperseded, got %v", err)
	}
}

func TestVoteFromANonMemberIsRejected(t *testing.T) {
	h := newFormationHarness(t, true)
	h.controller.Tick(formationCandidates(h))
	manifest := h.framesOfType(protocol.TypeGroupPrepare)[0].frame.(protocol.GroupPrepareMessage).Manifest

	err := h.controller.HandleVote(protocol.GroupPrepareVoteMessage{
		GroupID: manifest.GroupID, Generation: manifest.Generation,
		ProviderID: "stranger", Accepted: true,
	})
	if !errors.Is(err, ErrFormationUnknown) {
		t.Fatalf("expected ErrFormationUnknown, got %v", err)
	}
}

// --- Timeout ---------------------------------------------------------------

// The release valve. Without it a silent member strands the other's memory on
// a group that will never form.
func TestPendingFormationTimesOutAndReleasesBothMembers(t *testing.T) {
	h := newFormationHarness(t, true)
	h.controller.Tick(formationCandidates(h))
	if h.controller.PendingCount() != 1 {
		t.Fatal("precondition: one pending formation")
	}

	// Nobody votes; time passes beyond the PREPARE timeout.
	h.now = h.now.Add(DefaultGroupFormationConfig().PrepareTimeout + time.Second)
	h.controller.Tick(nil)

	if h.controller.PendingCount() != 0 {
		t.Fatal("an unresolved formation must expire")
	}
	if len(h.framesOfType(protocol.TypeGroupAbort)) != 2 {
		t.Fatal("both members must be released on timeout")
	}
}

// After a timeout the providers are free to form again.
func TestProvidersAreReusableAfterATimeout(t *testing.T) {
	h := newFormationHarness(t, true)
	h.controller.Tick(formationCandidates(h))
	h.now = h.now.Add(DefaultGroupFormationConfig().PrepareTimeout + time.Second)
	h.controller.Tick(nil)

	if started := h.controller.Tick(formationCandidates(h)); started != 1 {
		t.Fatalf("providers should be re-formable after a timeout, got %d", started)
	}
}

// --- Readiness -------------------------------------------------------------

func TestGroupBecomesServableOnlyWhenBothMembersReport(t *testing.T) {
	h := newFormationHarness(t, true)
	h.controller.Tick(formationCandidates(h))
	manifest := h.framesOfType(protocol.TypeGroupPrepare)[0].frame.(protocol.GroupPrepareMessage).Manifest
	for _, id := range []string{"p0", "p1"} {
		_ = h.controller.HandleVote(protocol.GroupPrepareVoteMessage{
			GroupID: manifest.GroupID, Generation: manifest.Generation,
			ProviderID: id, Accepted: true,
		})
	}

	if err := h.controller.HandleReady(protocol.GroupReadyMessage{
		GroupID: manifest.GroupID, Generation: manifest.Generation, ProviderID: "p0",
	}); err != nil {
		t.Fatalf("HandleReady(p0): %v", err)
	}
	if len(h.index.ServableGroups("gpt-oss-120b")) != 0 {
		t.Fatal("one ready member must not make the group servable")
	}

	if err := h.controller.HandleReady(protocol.GroupReadyMessage{
		GroupID: manifest.GroupID, Generation: manifest.Generation, ProviderID: "p1",
	}); err != nil {
		t.Fatalf("HandleReady(p1): %v", err)
	}
	if len(h.index.ServableGroups("gpt-oss-120b")) != 1 {
		t.Fatal("the group must be servable once both members report")
	}
}

func TestReadyForASupersededGenerationIsRejected(t *testing.T) {
	h := newFormationHarness(t, true)
	h.controller.Tick(formationCandidates(h))
	manifest := h.framesOfType(protocol.TypeGroupPrepare)[0].frame.(protocol.GroupPrepareMessage).Manifest
	for _, id := range []string{"p0", "p1"} {
		_ = h.controller.HandleVote(protocol.GroupPrepareVoteMessage{
			GroupID: manifest.GroupID, Generation: manifest.Generation,
			ProviderID: id, Accepted: true,
		})
	}

	err := h.controller.HandleReady(protocol.GroupReadyMessage{
		GroupID: manifest.GroupID, Generation: manifest.Generation + 5, ProviderID: "p0",
	})
	if !errors.Is(err, ErrFormationSuperseded) {
		t.Fatalf("expected ErrFormationSuperseded, got %v", err)
	}
}

// --- Drain -----------------------------------------------------------------

func TestDrainNotifiesEveryMember(t *testing.T) {
	h := newFormationHarness(t, true)
	group := &registry.DistributedGroup{
		GroupID: "g1", Generation: 1, ModelID: "gpt-oss-120b", State: registry.GroupReady,
		Members: []registry.GroupMember{
			{ProviderID: "p0", Rank: 0, SealingKey: "k0", Ready: true},
			{ProviderID: "p1", Rank: 1, SealingKey: "k1", Ready: true},
		},
	}
	h.controller.DrainGroup(group, registry.GroupCloseScheduleWindowEnded)

	drains := h.framesOfType(protocol.TypeGroupDrain)
	if len(drains) != 2 {
		t.Fatalf("expected a drain to each member, got %d", len(drains))
	}
	if got := drains[0].frame.(protocol.GroupDrainMessage).Reason; got != string(registry.GroupCloseScheduleWindowEnded) {
		t.Fatalf("drain must carry its reason, got %q", got)
	}
}

// Manifest nonces are burned at issue, so two formations can never share one.
func TestEachFormationUsesAFreshNonce(t *testing.T) {
	h := newFormationHarness(t, true)
	h.controller.Tick(formationCandidates(h))
	first := h.framesOfType(protocol.TypeGroupPrepare)[0].frame.(protocol.GroupPrepareMessage).Manifest

	// Resolve it so the providers are free, then form again.
	for _, id := range []string{"p0", "p1"} {
		_ = h.controller.HandleVote(protocol.GroupPrepareVoteMessage{
			GroupID: first.GroupID, Generation: first.Generation,
			ProviderID: id, Accepted: false,
		})
	}
	h.sent = nil
	h.controller.Tick(formationCandidates(h))
	second := h.framesOfType(protocol.TypeGroupPrepare)[0].frame.(protocol.GroupPrepareMessage).Manifest

	if first.Nonce == second.Nonce {
		t.Fatal("each formation must carry a fresh nonce")
	}
	if first.Generation == second.Generation {
		t.Fatal("each formation must carry a fresh generation")
	}
}

// --- Stalled loads ---------------------------------------------------------

// The safety property behind the whole tick. A group that commits but never
// reports ready would otherwise pin BOTH providers out of single-node
// scheduling forever: readiness is the only exit from `loading`.
func TestStalledLoadReleasesBothProviders(t *testing.T) {
	h := newFormationHarness(t, true)
	h.controller.Tick(formationCandidates(h))
	manifest := h.framesOfType(protocol.TypeGroupPrepare)[0].frame.(protocol.GroupPrepareMessage).Manifest
	for _, id := range []string{"p0", "p1"} {
		_ = h.controller.HandleVote(protocol.GroupPrepareVoteMessage{
			GroupID: manifest.GroupID, Generation: manifest.Generation,
			ProviderID: id, Accepted: true,
		})
	}

	group, ok := h.index.Get(manifest.GroupID)
	if !ok || group.State != registry.GroupLoading {
		t.Fatal("precondition: the group should be loading")
	}
	if len(h.index.ExcludedProviders()) != 2 {
		t.Fatal("precondition: both providers should be excluded while loading")
	}

	// Nobody ever reports ready.
	h.sent = nil
	h.now = h.now.Add(DefaultGroupFormationConfig().LoadTimeout + time.Minute)
	h.controller.RunPass(GroupFormationRunConfig{Interval: time.Second})

	if _, still := h.index.Get(manifest.GroupID); still {
		t.Fatal("a stalled load must release the group")
	}
	if len(h.index.ExcludedProviders()) != 0 {
		t.Fatal("both providers must return to single-node scheduling")
	}
	if len(h.framesOfType(protocol.TypeGroupAbort)) != 2 {
		t.Fatal("both members must be told the load failed")
	}
}

// A group that DOES report ready in time must not be released.
func TestReadyGroupSurvivesTheLoadDeadline(t *testing.T) {
	h := newFormationHarness(t, true)
	h.controller.Tick(formationCandidates(h))
	manifest := h.framesOfType(protocol.TypeGroupPrepare)[0].frame.(protocol.GroupPrepareMessage).Manifest
	// Both votes first: the group does not exist until COMMIT, so a readiness
	// report before that has nothing to mark.
	for _, id := range []string{"p0", "p1"} {
		_ = h.controller.HandleVote(protocol.GroupPrepareVoteMessage{
			GroupID: manifest.GroupID, Generation: manifest.Generation,
			ProviderID: id, Accepted: true,
		})
	}
	for _, id := range []string{"p0", "p1"} {
		if err := h.controller.HandleReady(protocol.GroupReadyMessage{
			GroupID: manifest.GroupID, Generation: manifest.Generation, ProviderID: id,
		}); err != nil {
			t.Fatalf("HandleReady(%s): %v", id, err)
		}
	}

	h.now = h.now.Add(DefaultGroupFormationConfig().LoadTimeout + time.Minute)
	h.controller.RunPass(GroupFormationRunConfig{Interval: time.Second})

	group, still := h.index.Get(manifest.GroupID)
	if !still {
		t.Fatal("a ready group must not be released by the load deadline")
	}
	if !group.IsServable() {
		t.Fatal("the group should still be servable")
	}
}

// --- Run pass --------------------------------------------------------------

// Empty model list must mean NONE, not "the whole catalog".
func TestRunPassFormsNothingWithNoConfiguredModels(t *testing.T) {
	h := newFormationHarness(t, true)
	cfg := DefaultGroupFormationRunConfig()
	if len(cfg.Models) != 0 {
		t.Fatal("the default must configure no models")
	}
	if started := h.controller.RunPass(cfg); started != 0 {
		t.Fatalf("no configured models must form nothing, got %d", started)
	}
}

// Expiry sweeps must run even when no model is configured, or narrowing the
// model list would leave a stalled group pinned forever.
func TestRunPassStillExpiresWhenNoModelsAreConfigured(t *testing.T) {
	h := newFormationHarness(t, true)
	h.controller.Tick(formationCandidates(h))
	if h.controller.PendingCount() != 1 {
		t.Fatal("precondition: one pending formation")
	}

	h.now = h.now.Add(DefaultGroupFormationConfig().PrepareTimeout + time.Second)
	h.controller.RunPass(DefaultGroupFormationRunConfig()) // no models

	if h.controller.PendingCount() != 0 {
		t.Fatal("expiry must run even with no configured models")
	}
}

// Run must start no goroutine at all when the feature is off.
func TestRunIsANoOpWithoutAGate(t *testing.T) {
	h := newFormationHarness(t, true)
	h.controller.gate = nil
	stop := h.controller.Run(context.Background(), DefaultGroupFormationRunConfig())
	stop() // must not panic or block
}

// --- Regression: config defaulting -----------------------------------------

// Regression: a zero-value config previously set LoadTimeout to 0, making
// LoadDeadline equal `now` — non-zero, so ExpireLoading's IsZero guard did not
// skip it — and every committed group died on the next tick.
func TestZeroValueConfigIsDefaultedNotTakenLiterally(t *testing.T) {
	reg := registry.New(slog.New(slog.NewTextHandler(io.Discard, nil)))
	reg.SetDistributedGroups(registry.NewDistributedGroupIndex())
	server := &Server{registry: reg}

	c := NewGroupFormationController(
		server, nil, nil, GroupFormationConfig{}, // deliberately zero
		func(*protocol.GroupManifest) (string, error) { return "sig", nil },
		func(string, any) error { return nil },
		time.Now)

	defaults := DefaultGroupFormationConfig()
	if c.config.LoadTimeout != defaults.LoadTimeout {
		t.Fatalf("LoadTimeout must be defaulted, got %v", c.config.LoadTimeout)
	}
	if c.config.PrepareTimeout != defaults.PrepareTimeout {
		t.Fatalf("PrepareTimeout must be defaulted, got %v", c.config.PrepareTimeout)
	}
	if c.config.MinScheduleOverlap != defaults.MinScheduleOverlap {
		t.Fatalf("MinScheduleOverlap must be defaulted, got %v", c.config.MinScheduleOverlap)
	}
	if c.config.LogicalSlots != defaults.LogicalSlots {
		t.Fatalf("LogicalSlots must be defaulted, got %d", c.config.LogicalSlots)
	}
	if c.config.MinTrust != defaults.MinTrust {
		t.Fatalf("MinTrust must be defaulted, got %q", c.config.MinTrust)
	}
}

// A committed group must survive the tick immediately after commit. With the
// zero-value bug it was destroyed there.
func TestCommittedGroupSurvivesTheVeryNextTick(t *testing.T) {
	h := newFormationHarness(t, true)
	h.controller.config = GroupFormationConfig{} // would have been fatal
	defaults := DefaultGroupFormationConfig()
	h.controller.config.PrepareTimeout = defaults.PrepareTimeout
	h.controller.config.LoadTimeout = defaults.LoadTimeout
	h.controller.config.MinScheduleOverlap = defaults.MinScheduleOverlap
	h.controller.config.LogicalSlots = defaults.LogicalSlots
	h.controller.config.MinTrust = defaults.MinTrust

	h.controller.Tick(formationCandidates(h))
	manifest := h.framesOfType(protocol.TypeGroupPrepare)[0].frame.(protocol.GroupPrepareMessage).Manifest
	for _, id := range []string{"p0", "p1"} {
		_ = h.controller.HandleVote(protocol.GroupPrepareVoteMessage{
			GroupID: manifest.GroupID, Generation: manifest.Generation,
			ProviderID: id, Accepted: true,
		})
	}

	h.now = h.now.Add(time.Second)
	h.controller.RunPass(GroupFormationRunConfig{Interval: time.Second})

	if _, still := h.index.Get(manifest.GroupID); !still {
		t.Fatal("a freshly committed group must survive the next tick")
	}
}
