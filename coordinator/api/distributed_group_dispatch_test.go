package api

// Stage 8/9: dispatch routes only to fully ready groups, seals to both members
// independently, and falls through cleanly when the feature is off.

import (
	"errors"
	"fmt"
	"io"
	"log/slog"
	"testing"
	"time"

	"github.com/eigeninference/d-inference/coordinator/registry"
)

func fakeSeal(plaintext []byte, key string) ([]byte, error) {
	return []byte(fmt.Sprintf("sealed(%s|%s)", key, plaintext)), nil
}

func openDispatchGate() *registry.DistributedFeatureGate {
	return registry.NewDistributedFeatureGate(registry.DistributedGateConfig{
		Enabled:               true,
		AllowedModels:         map[string]struct{}{"gpt-oss-120b": {}},
		AllowedProviderBuilds: map[string]struct{}{"0.8.10": {}},
		AllowedBackends:       map[string]struct{}{"jaccl": {}},
		AllowedChipClasses:    map[string]struct{}{"M5 Max": {}},
		MinProtocolVersion:    2,
		WorldSize:             2,
	})
}

func dispatchInput() DistributedDispatchInput {
	return DistributedDispatchInput{
		ModelID:       "gpt-oss-120b",
		Quantization:  "mxfp4",
		Backend:       "jaccl",
		ChipClass:     "M5 Max",
		ProviderBuild: "0.8.10",
		Protocol:      2,
		Plaintext:     []byte("prompt"),
		RequestDigest: "digest-1",
		MinTrust:      registry.TrustHardware,
	}
}

func readyGroup(id string, trust registry.TrustLevel, slots int) *registry.DistributedGroup {
	now := time.Now()
	return &registry.DistributedGroup{
		GroupID:    id,
		Generation: 1,
		ModelID:    "gpt-oss-120b",
		State:      registry.GroupReady,
		Members: []registry.GroupMember{
			{ProviderID: id + "-p0", Rank: 0, TrustLevel: trust, SealingKey: id + "-k0", Ready: true},
			{ProviderID: id + "-p1", Rank: 1, TrustLevel: trust, SealingKey: id + "-k1", Ready: true},
		},
		LogicalSlots: slots,
		CreatedAt:    now,
		UpdatedAt:    now,
	}
}

// serverWithGroups builds a Server whose registry has the given groups.
func serverWithGroups(t *testing.T, groups ...*registry.DistributedGroup) *Server {
	t.Helper()
	reg := registry.New(slog.New(slog.NewTextHandler(io.Discard, nil)))
	idx := registry.NewDistributedGroupIndex()
	for _, g := range groups {
		if err := idx.Upsert(g); err != nil {
			t.Fatalf("Upsert(%s): %v", g.GroupID, err)
		}
	}
	reg.SetDistributedGroups(idx)
	return &Server{registry: reg}
}

// --- Fall-through --------------------------------------------------------

// The default state. Nothing is routed and nothing is emitted.
func TestDispatchFallsThroughWhenFeatureIsOff(t *testing.T) {
	s := serverWithGroups(t, readyGroup("g1", registry.TrustHardware, 4))
	gate := registry.NewDistributedFeatureGate(registry.DefaultDistributedGateConfig())

	got := s.DispatchToDistributedGroup(gate, dispatchInput(), fakeSeal)
	if got.Routed {
		t.Fatal("a disabled gate must never route to a group")
	}
	if len(got.Sealed) != 0 {
		t.Fatal("nothing may be sealed when the feature is off")
	}
}

func TestDispatchFallsThroughWithNilGate(t *testing.T) {
	s := serverWithGroups(t, readyGroup("g1", registry.TrustHardware, 4))
	if got := s.DispatchToDistributedGroup(nil, dispatchInput(), fakeSeal); got.Routed {
		t.Fatal("a nil gate must fall through")
	}
}

func TestDispatchFallsThroughWhenNoGroupExists(t *testing.T) {
	s := serverWithGroups(t)
	got := s.DispatchToDistributedGroup(openDispatchGate(), dispatchInput(), fakeSeal)
	if got.Routed {
		t.Fatal("no group means fall through to single-provider routing")
	}
	if got.Reason == "" {
		t.Fatal("a non-routed decision should carry a reason for logs")
	}
}

// --- Servability ---------------------------------------------------------

// The invariant: only a fully ready group is routable.
func TestDispatchNeverRoutesToAPartiallyReadyGroup(t *testing.T) {
	g := readyGroup("g1", registry.TrustHardware, 4)
	g.Members[1].Ready = false
	s := serverWithGroups(t, g)

	if got := s.DispatchToDistributedGroup(openDispatchGate(), dispatchInput(), fakeSeal); got.Routed {
		t.Fatal("a group with an unready member must not be routed to")
	}
}

func TestDispatchNeverRoutesToADrainingGroup(t *testing.T) {
	g := readyGroup("g1", registry.TrustHardware, 4)
	if err := g.Transition(registry.GroupDraining, registry.GroupCloseScheduleWindowEnded, time.Now()); err != nil {
		t.Fatalf("Transition: %v", err)
	}
	s := serverWithGroups(t, g)

	if got := s.DispatchToDistributedGroup(openDispatchGate(), dispatchInput(), fakeSeal); got.Routed {
		t.Fatal("a draining group must stop receiving new requests")
	}
}

// --- Happy path and sealing ----------------------------------------------

func TestDispatchRoutesAndSealsForBothMembersIndependently(t *testing.T) {
	s := serverWithGroups(t, readyGroup("g1", registry.TrustHardware, 4))

	got := s.DispatchToDistributedGroup(openDispatchGate(), dispatchInput(), fakeSeal)
	if !got.Routed {
		t.Fatalf("expected routing, got reason %q", got.Reason)
	}
	if got.LeaderID != "g1-p0" {
		t.Fatalf("expected leader g1-p0, got %s", got.LeaderID)
	}
	if len(got.Sealed) != 2 {
		t.Fatalf("expected 2 sealed copies, got %d", len(got.Sealed))
	}

	// Independent seals: different keys, different ciphertexts, shared digest.
	if got.Sealed[0].SealingKey == got.Sealed[1].SealingKey {
		t.Fatal("members must be sealed to different keys")
	}
	if string(got.Sealed[0].Ciphertext) == string(got.Sealed[1].Ciphertext) {
		t.Fatal("ciphertexts must differ")
	}
	for _, sealed := range got.Sealed {
		if sealed.RequestDigest != "digest-1" {
			t.Fatal("every member must carry the same request digest")
		}
	}
	if got.Sealed[0].Rank != 0 || got.Sealed[1].Rank != 1 {
		t.Fatal("sealed requests must be ordered by rank")
	}
}

func TestDispatchReportsSealFailureRatherThanRoutingBlind(t *testing.T) {
	s := serverWithGroups(t, readyGroup("g1", registry.TrustHardware, 4))
	failing := func([]byte, string) ([]byte, error) { return nil, errors.New("hsm offline") }

	got := s.DispatchToDistributedGroup(openDispatchGate(), dispatchInput(), failing)
	if got.Routed {
		t.Fatal("a sealing failure must not route")
	}
	if got.Reason == "" {
		t.Fatal("a sealing failure should be explained")
	}
}

// --- Trust ---------------------------------------------------------------

// Trust dominates capacity: trading a privacy property for a slot is never
// the right default.
func TestDispatchPrefersTheHigherTrustGroupEvenWithFewerSlots(t *testing.T) {
	weakButBig := readyGroup("weak", registry.TrustSelfSigned, 64)
	strongButSmall := readyGroup("strong", registry.TrustHardware, 1)
	s := serverWithGroups(t, weakButBig, strongButSmall)

	in := dispatchInput()
	in.MinTrust = ""

	got := s.DispatchToDistributedGroup(openDispatchGate(), in, fakeSeal)
	if !got.Routed {
		t.Fatalf("expected routing, got %q", got.Reason)
	}
	if got.GroupID != "strong" {
		t.Fatalf("expected the hardware-trust group, got %s", got.GroupID)
	}
}

func TestDispatchPrefersMoreCapacityAtEqualTrust(t *testing.T) {
	small := readyGroup("small", registry.TrustHardware, 2)
	large := readyGroup("large", registry.TrustHardware, 16)
	s := serverWithGroups(t, small, large)

	got := s.DispatchToDistributedGroup(openDispatchGate(), dispatchInput(), fakeSeal)
	if got.GroupID != "large" {
		t.Fatalf("expected the larger group at equal trust, got %s", got.GroupID)
	}
}

// A group is only as trustworthy as its weakest member, and a request with a
// hardware floor must not land on a mixed-trust pair.
func TestDispatchRefusesGroupBelowTheRequestTrustFloor(t *testing.T) {
	mixed := readyGroup("mixed", registry.TrustHardware, 4)
	mixed.Members[1].TrustLevel = registry.TrustSelfSigned
	s := serverWithGroups(t, mixed)

	got := s.DispatchToDistributedGroup(openDispatchGate(), dispatchInput(), fakeSeal)
	if got.Routed {
		t.Fatal("a group whose weakest member is below the floor must be refused")
	}
}

// --- Gate conditions ------------------------------------------------------

func TestDispatchRespectsEveryGateCondition(t *testing.T) {
	s := serverWithGroups(t, readyGroup("g1", registry.TrustHardware, 4))
	gate := openDispatchGate()

	cases := []struct {
		name   string
		mutate func(*DistributedDispatchInput)
	}{
		{"model", func(in *DistributedDispatchInput) { in.ModelID = "gpt-oss-20b" }},
		{"backend", func(in *DistributedDispatchInput) { in.Backend = "ring" }},
		{"chip", func(in *DistributedDispatchInput) { in.ChipClass = "M1 Pro" }},
		{"build", func(in *DistributedDispatchInput) { in.ProviderBuild = "0.8.9" }},
		{"protocol", func(in *DistributedDispatchInput) { in.Protocol = 1 }},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			in := dispatchInput()
			tc.mutate(&in)
			if got := s.DispatchToDistributedGroup(gate, in, fakeSeal); got.Routed {
				t.Fatalf("%s mismatch must not route", tc.name)
			}
		})
	}
}

// --- Registry wiring ------------------------------------------------------

// The rollback property: detaching the index restores ordinary routing.
func TestDetachingTheIndexRestoresSingleNodeRouting(t *testing.T) {
	reg := registry.New(slog.New(slog.NewTextHandler(io.Discard, nil)))
	idx := registry.NewDistributedGroupIndex()
	if err := idx.Upsert(readyGroup("g1", registry.TrustHardware, 4)); err != nil {
		t.Fatalf("Upsert: %v", err)
	}
	reg.SetDistributedGroups(idx)
	if reg.DistributedCapacityFor("gpt-oss-120b") != 4 {
		t.Fatal("precondition: group capacity should be visible")
	}

	reg.SetDistributedGroups(nil)
	if reg.DistributedCapacityFor("gpt-oss-120b") != 0 {
		t.Fatal("detaching must remove all distributed capacity")
	}
	if len(reg.ServableDistributedGroups("gpt-oss-120b")) != 0 {
		t.Fatal("detaching must leave no servable groups")
	}

	s := &Server{registry: reg}
	if got := s.DispatchToDistributedGroup(openDispatchGate(), dispatchInput(), fakeSeal); got.Routed {
		t.Fatal("with the index detached, dispatch must fall through")
	}
}

// With no index attached -- the default -- nothing is excluded from ordinary
// scheduling and single-node behaviour is unchanged.
func TestNoIndexMeansNoExclusionsAndNoCapacity(t *testing.T) {
	reg := registry.New(slog.New(slog.NewTextHandler(io.Discard, nil)))
	if reg.DistributedGroups() != nil {
		t.Fatal("a fresh registry must have no group index")
	}
	if reg.DistributedCapacityFor("gpt-oss-120b") != 0 {
		t.Fatal("no index means no distributed capacity")
	}
	if groups := reg.ServableDistributedGroups("gpt-oss-120b"); groups != nil {
		t.Fatal("no index means no servable groups")
	}
}
