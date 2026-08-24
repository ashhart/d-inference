package registry

// Stage 9: the kill switch.
//
// Distributed serving is OFF by default and must stay that way until an
// operator opts a specific target in. The gate is deliberately conjunctive:
// every condition must hold, and any single mismatch falls back to ordinary
// single-node serving rather than to a partially-distributed state.
//
// Rollback is the same operation as never enabling it: turn the flag off,
// drain, unload, and both providers re-register as ordinary single-node
// capacity. No mid-request migration is attempted, because a request already
// sealed to two members cannot be re-sealed to one.

import (
	"os"
	"strconv"
	"strings"
	"sync"

	"github.com/eigeninference/d-inference/coordinator/env"
)

// Environment variables controlling distributed serving.
const (
	EnvDistributedEnabled   = "_DISTRIBUTED_ENABLED"
	EnvDistributedModels    = "_DISTRIBUTED_MODELS"
	EnvDistributedBuilds    = "_DISTRIBUTED_PROVIDER_BUILDS"
	EnvDistributedBackends  = "_DISTRIBUTED_BACKENDS"
	EnvDistributedChips     = "_DISTRIBUTED_CHIP_CLASSES"
	EnvDistributedMinProto  = "_DISTRIBUTED_MIN_PROTOCOL"
	EnvDistributedWorldSize = "_DISTRIBUTED_WORLD_SIZE"
)

// DistributedWorldSizeV1 is the only supported group size.
const DistributedWorldSizeV1 = 2

// DistributedGateConfig is the operator-facing allow-list.
//
// Empty allow-lists mean "nothing is allowed", not "everything". A gate that
// opened up when a variable was unset would turn a config mistake into a
// fleet-wide rollout.
type DistributedGateConfig struct {
	Enabled bool
	// AllowedModels is the exact set of model IDs that may be served
	// distributed. Never a prefix or wildcard match.
	AllowedModels map[string]struct{}
	// AllowedQuantizations restricts which builds of those models qualify;
	// empty means any quantization of an allowed model.
	AllowedQuantizations  map[string]struct{}
	AllowedProviderBuilds map[string]struct{}
	AllowedBackends       map[string]struct{}
	AllowedChipClasses    map[string]struct{}
	MinProtocolVersion    int
	WorldSize             int
}

// DistributedGateDecision explains an allow or deny.
type DistributedGateDecision struct {
	Allowed bool
	// Reason is empty when allowed, otherwise names the failing condition.
	Reason string
}

// DistributedGateRequest is what the gate is asked about.
type DistributedGateRequest struct {
	ModelID         string
	Quantization    string
	WorldSize       int
	Backend         string
	ChipClass       string
	ProviderBuild   string
	ProtocolVersion int
}

// DefaultDistributedGateConfig returns the OFF configuration.
func DefaultDistributedGateConfig() DistributedGateConfig {
	return DistributedGateConfig{
		Enabled:               false,
		AllowedModels:         map[string]struct{}{},
		AllowedQuantizations:  map[string]struct{}{},
		AllowedProviderBuilds: map[string]struct{}{},
		AllowedBackends:       map[string]struct{}{},
		AllowedChipClasses:    map[string]struct{}{},
		MinProtocolVersion:    0,
		WorldSize:             DistributedWorldSizeV1,
	}
}

// LoadDistributedGateConfig reads the gate from the environment.
func LoadDistributedGateConfig() DistributedGateConfig {
	cfg := DefaultDistributedGateConfig()
	cfg.Enabled = envBool(env.EnvPrefix + EnvDistributedEnabled)
	cfg.AllowedModels = envSet(env.EnvPrefix + EnvDistributedModels)
	cfg.AllowedProviderBuilds = envSet(env.EnvPrefix + EnvDistributedBuilds)
	cfg.AllowedBackends = envSet(env.EnvPrefix + EnvDistributedBackends)
	cfg.AllowedChipClasses = envSet(env.EnvPrefix + EnvDistributedChips)
	if v, err := strconv.Atoi(os.Getenv(env.EnvPrefix + EnvDistributedMinProto)); err == nil {
		cfg.MinProtocolVersion = v
	}
	if v, err := strconv.Atoi(os.Getenv(env.EnvPrefix + EnvDistributedWorldSize)); err == nil && v > 0 {
		cfg.WorldSize = v
	}
	return cfg
}

func envBool(key string) bool {
	v, err := strconv.ParseBool(strings.TrimSpace(os.Getenv(key)))
	return err == nil && v
}

func envSet(key string) map[string]struct{} {
	out := map[string]struct{}{}
	for _, part := range strings.Split(os.Getenv(key), ",") {
		if trimmed := strings.TrimSpace(part); trimmed != "" {
			out[trimmed] = struct{}{}
		}
	}
	return out
}

// DistributedFeatureGate evaluates the allow-list. Safe for concurrent use.
type DistributedFeatureGate struct {
	mu  sync.RWMutex
	cfg DistributedGateConfig
}

// NewDistributedFeatureGate creates a gate. The zero config is OFF.
func NewDistributedFeatureGate(cfg DistributedGateConfig) *DistributedFeatureGate {
	if cfg.WorldSize == 0 {
		cfg.WorldSize = DistributedWorldSizeV1
	}
	return &DistributedFeatureGate{cfg: cfg}
}

// Config returns the current configuration.
func (g *DistributedFeatureGate) Config() DistributedGateConfig {
	g.mu.RLock()
	defer g.mu.RUnlock()
	return g.cfg
}

// SetEnabled flips the master switch.
//
// Disabling does NOT tear groups down by itself: it stops new formations, and
// the caller drains existing groups. Yanking weights out from under in-flight
// requests would fail them instead of letting them finish.
func (g *DistributedFeatureGate) SetEnabled(enabled bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.cfg.Enabled = enabled
}

// IsEnabled reports the master switch only.
func (g *DistributedFeatureGate) IsEnabled() bool {
	g.mu.RLock()
	defer g.mu.RUnlock()
	return g.cfg.Enabled
}

// Evaluate applies every condition. All must hold.
func (g *DistributedFeatureGate) Evaluate(req DistributedGateRequest) DistributedGateDecision {
	g.mu.RLock()
	cfg := g.cfg
	g.mu.RUnlock()

	if !cfg.Enabled {
		return DistributedGateDecision{Reason: "distributed serving disabled"}
	}
	if _, ok := cfg.AllowedModels[req.ModelID]; !ok {
		return DistributedGateDecision{Reason: "model not allow-listed: " + req.ModelID}
	}
	if len(cfg.AllowedQuantizations) > 0 {
		if _, ok := cfg.AllowedQuantizations[req.Quantization]; !ok {
			return DistributedGateDecision{Reason: "quantization not allow-listed: " + req.Quantization}
		}
	}
	if req.WorldSize != cfg.WorldSize {
		return DistributedGateDecision{
			Reason: "unsupported world size " + strconv.Itoa(req.WorldSize),
		}
	}
	if _, ok := cfg.AllowedBackends[req.Backend]; !ok {
		return DistributedGateDecision{Reason: "backend not allow-listed: " + req.Backend}
	}
	if _, ok := cfg.AllowedChipClasses[req.ChipClass]; !ok {
		return DistributedGateDecision{Reason: "chip class not allow-listed: " + req.ChipClass}
	}
	if _, ok := cfg.AllowedProviderBuilds[req.ProviderBuild]; !ok {
		return DistributedGateDecision{Reason: "provider build not allow-listed: " + req.ProviderBuild}
	}
	if req.ProtocolVersion < cfg.MinProtocolVersion {
		return DistributedGateDecision{
			Reason: "protocol version " + strconv.Itoa(req.ProtocolVersion) +
				" below minimum " + strconv.Itoa(cfg.MinProtocolVersion),
		}
	}
	return DistributedGateDecision{Allowed: true}
}

// RollbackPlan is the ordered, always-identical rollback.
//
// Same steps whether rolling back a canary or responding to an incident, so
// the path is exercised every time rather than only under pressure.
type RollbackPlan struct {
	Steps []string
}

// DistributedRollbackPlan returns the canonical rollback sequence.
func DistributedRollbackPlan() RollbackPlan {
	return RollbackPlan{Steps: []string{
		"disable distributed feature flag",
		"stop forming new groups",
		"drain existing groups",
		"unload both ranks",
		"return providers to ordinary single-node registration",
	}}
}
