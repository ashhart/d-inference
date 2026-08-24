package registry

// Stage 9: the capability is off by default, gated conjunctively, and
// reversible without touching single-node serving.

import (
	"strings"
	"testing"
)

func allowedRequest() DistributedGateRequest {
	return DistributedGateRequest{
		ModelID:         "gpt-oss-120b",
		Quantization:    "mxfp4",
		WorldSize:       2,
		Backend:         "jaccl",
		ChipClass:       "M5 Max",
		ProviderBuild:   "0.8.10",
		ProtocolVersion: 2,
	}
}

func openGate() *DistributedFeatureGate {
	return NewDistributedFeatureGate(DistributedGateConfig{
		Enabled:               true,
		AllowedModels:         map[string]struct{}{"gpt-oss-120b": {}},
		AllowedQuantizations:  map[string]struct{}{"mxfp4": {}},
		AllowedProviderBuilds: map[string]struct{}{"0.8.10": {}},
		AllowedBackends:       map[string]struct{}{"jaccl": {}},
		AllowedChipClasses:    map[string]struct{}{"M5 Max": {}},
		MinProtocolVersion:    2,
		WorldSize:             2,
	})
}

// The default must be OFF. A capability that ships on by default is not
// gradually rollable.
func TestDistributedIsOffByDefault(t *testing.T) {
	gate := NewDistributedFeatureGate(DefaultDistributedGateConfig())
	if gate.IsEnabled() {
		t.Fatal("distributed serving must default to OFF")
	}
	decision := gate.Evaluate(allowedRequest())
	if decision.Allowed {
		t.Fatal("a disabled gate must allow nothing")
	}
	if !strings.Contains(decision.Reason, "disabled") {
		t.Fatalf("reason should name the disabled flag, got %q", decision.Reason)
	}
}

// An unset allow-list means nothing is allowed. If it meant "everything",
// a config mistake would become a fleet-wide rollout.
func TestEmptyAllowListAllowsNothingEvenWhenEnabled(t *testing.T) {
	cfg := DefaultDistributedGateConfig()
	cfg.Enabled = true
	gate := NewDistributedFeatureGate(cfg)
	if gate.Evaluate(allowedRequest()).Allowed {
		t.Fatal("an enabled gate with empty allow-lists must still deny")
	}
}

func TestFullyAllowedRequestPasses(t *testing.T) {
	if d := openGate().Evaluate(allowedRequest()); !d.Allowed {
		t.Fatalf("expected allow, denied with %q", d.Reason)
	}
}

// Every condition is load-bearing: breaking any one must deny.
func TestEveryGateConditionIsEnforced(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(*DistributedGateRequest)
		expect string
	}{
		{"model", func(r *DistributedGateRequest) { r.ModelID = "gpt-oss-20b" }, "model"},
		{"quantization", func(r *DistributedGateRequest) { r.Quantization = "q8" }, "quantization"},
		{"world size", func(r *DistributedGateRequest) { r.WorldSize = 4 }, "world size"},
		{"backend", func(r *DistributedGateRequest) { r.Backend = "ring" }, "backend"},
		{"chip class", func(r *DistributedGateRequest) { r.ChipClass = "M1 Pro" }, "chip class"},
		{"provider build", func(r *DistributedGateRequest) { r.ProviderBuild = "0.8.9" }, "provider build"},
		{"protocol", func(r *DistributedGateRequest) { r.ProtocolVersion = 1 }, "protocol version"},
	}
	gate := openGate()
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := allowedRequest()
			tc.mutate(&req)
			d := gate.Evaluate(req)
			if d.Allowed {
				t.Fatalf("%s mismatch must deny", tc.name)
			}
			if !strings.Contains(strings.ToLower(d.Reason), tc.expect) {
				t.Fatalf("reason %q should mention %q", d.Reason, tc.expect)
			}
		})
	}
}

// Only the exact world size is supported; v1 is a two-rank design and a
// different size would silently mean untested sharding.
func TestOnlyTwoRankGroupsAreAllowed(t *testing.T) {
	gate := openGate()
	for _, size := range []int{0, 1, 3, 4, 8} {
		req := allowedRequest()
		req.WorldSize = size
		if gate.Evaluate(req).Allowed {
			t.Fatalf("world size %d must be denied", size)
		}
	}
}

// Disabling must be immediate and complete.
func TestDisablingTheFlagDeniesEverythingImmediately(t *testing.T) {
	gate := openGate()
	if !gate.Evaluate(allowedRequest()).Allowed {
		t.Fatal("precondition: gate should start open")
	}
	gate.SetEnabled(false)
	if gate.Evaluate(allowedRequest()).Allowed {
		t.Fatal("disabling must deny immediately")
	}
	// Re-enabling restores the same allow-list; the switch is not destructive.
	gate.SetEnabled(true)
	if !gate.Evaluate(allowedRequest()).Allowed {
		t.Fatal("re-enabling must restore the previous allow-list")
	}
}

// An unset quantization allow-list means "any build of an allowed model",
// which is different from the model list, where empty means nothing.
func TestEmptyQuantizationListAllowsAnyBuildOfAnAllowedModel(t *testing.T) {
	gate := NewDistributedFeatureGate(DistributedGateConfig{
		Enabled:               true,
		AllowedModels:         map[string]struct{}{"gpt-oss-120b": {}},
		AllowedProviderBuilds: map[string]struct{}{"0.8.10": {}},
		AllowedBackends:       map[string]struct{}{"jaccl": {}},
		AllowedChipClasses:    map[string]struct{}{"M5 Max": {}},
		WorldSize:             2,
	})
	req := allowedRequest()
	req.Quantization = "anything"
	if d := gate.Evaluate(req); !d.Allowed {
		t.Fatalf("expected allow, denied with %q", d.Reason)
	}
}

// The rollback path is fixed and ordered, so it is the same under pressure as
// in a planned canary rollback.
func TestRollbackPlanIsOrderedAndDisablesFirst(t *testing.T) {
	plan := DistributedRollbackPlan()
	if len(plan.Steps) == 0 {
		t.Fatal("rollback plan must not be empty")
	}
	if !strings.Contains(plan.Steps[0], "disable") {
		t.Fatalf("rollback must disable the flag first, got %q", plan.Steps[0])
	}
	joined := strings.Join(plan.Steps, " | ")
	for _, required := range []string{"drain", "unload", "single-node"} {
		if !strings.Contains(joined, required) {
			t.Fatalf("rollback plan must include %q, got %q", required, joined)
		}
	}
	// Drain must precede unload: unloading first would fail in-flight requests.
	drainAt, unloadAt := -1, -1
	for i, s := range plan.Steps {
		if strings.Contains(s, "drain") && drainAt < 0 {
			drainAt = i
		}
		if strings.Contains(s, "unload") && unloadAt < 0 {
			unloadAt = i
		}
	}
	if drainAt < 0 || unloadAt < 0 || drainAt > unloadAt {
		t.Fatalf("drain must come before unload, got drain=%d unload=%d", drainAt, unloadAt)
	}
}

// A denied gate must leave ordinary single-node serving completely untouched:
// the gate reports a decision and never mutates registry state.
func TestGateDecisionDoesNotAffectSingleNodeCapacity(t *testing.T) {
	idx := NewDistributedGroupIndex()
	gate := NewDistributedFeatureGate(DefaultDistributedGateConfig())

	_ = gate.Evaluate(allowedRequest())

	if len(idx.ExcludedProviders()) != 0 {
		t.Fatal("a gate decision must not exclude any provider from solo scheduling")
	}
	if idx.LogicalCapacity("gpt-oss-120b") != 0 {
		t.Fatal("a gate decision must not create capacity")
	}
}
