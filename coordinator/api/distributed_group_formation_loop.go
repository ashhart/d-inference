package api

// Stage 8/9: the loop that actually forms groups.
//
// Everything under it already existed and was tested in isolation — pairing,
// manifests, replay protection, the group index. Nothing drove them. This is
// the driver: it scans candidates, issues PREPARE, collects votes, and either
// commits or aborts.
//
// Two properties shape the design.
//
// A formation holds real resources before it is useful. From the moment
// PREPARE goes out, both providers are expected to reserve memory for a group
// that may never form. So a formation that does not resolve MUST time out and
// abort rather than sitting pending — otherwise a silent peer strands capacity
// on the other member indefinitely.
//
// Consent is unanimous and explicit. A group commits only when every member
// voted yes. A missing vote is not consent, a late vote for a superseded
// formation is ignored, and any rejection aborts the whole formation rather
// than retrying against the same pair.

import (
	"context"
	"crypto/rand"
	"encoding/base64"
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/eigeninference/d-inference/coordinator/protocol"
	"github.com/eigeninference/d-inference/coordinator/registry"
)

// Errors surfaced by the formation loop.
var (
	ErrFormationUnknown    = errors.New("api: no such pending formation")
	ErrFormationSuperseded = errors.New("api: vote is for a superseded formation")
)

// GroupFormationConfig tunes the loop.
type GroupFormationConfig struct {
	// PrepareTimeout bounds how long a formation may sit awaiting votes.
	// Past it the formation aborts and both members are released.
	PrepareTimeout time.Duration
	// MinScheduleOverlap is the least useful serving window for a pair. A
	// group that would drain almost immediately is not worth the load cost.
	MinScheduleOverlap time.Duration
	// LoadTimeout bounds how long a committed group may sit in `loading`.
	// Readiness is the only exit from that state, so without this a member
	// that never reports back pins BOTH providers out of scheduling forever.
	LoadTimeout time.Duration
	// LogicalSlots a formed group advertises.
	LogicalSlots int
	// MinTrust is the floor a group must meet to be formed at all.
	MinTrust registry.TrustLevel
}

// DefaultGroupFormationConfig is the conservative default.
func DefaultGroupFormationConfig() GroupFormationConfig {
	return GroupFormationConfig{
		PrepareTimeout: 30 * time.Second,
		// Generous: a rank-local load reads tens of GB from disk. Still
		// bounded, because "slow" and "never" are indistinguishable from here.
		LoadTimeout:        15 * time.Minute,
		MinScheduleOverlap: 30 * time.Minute,
		LogicalSlots:       4,
		MinTrust:           registry.TrustHardware,
	}
}

// pendingFormation is one in-flight PREPARE round.
type pendingFormation struct {
	manifest  protocol.GroupManifest
	members   []registry.GroupMember
	modelID   string
	votes     map[string]bool // providerID -> accepted
	expiresAt time.Time
}

// allVotesIn reports whether every member has answered.
func (p *pendingFormation) allVotesIn() bool {
	return len(p.votes) == len(p.members)
}

// accepted reports whether every member answered yes.
func (p *pendingFormation) accepted() bool {
	if !p.allVotesIn() {
		return false
	}
	for _, ok := range p.votes {
		if !ok {
			return false
		}
	}
	return true
}

// GroupFormationController drives formation.
//
// I/O is injected so the whole loop is testable without providers, sockets or
// signing keys.
type GroupFormationController struct {
	server *Server
	gate   *registry.DistributedFeatureGate
	guard  *registry.GroupReplayGuard
	config GroupFormationConfig

	// sign produces the coordinator signature over a manifest.
	sign func(*protocol.GroupManifest) (string, error)
	// send delivers a frame to one provider.
	send func(providerID string, frame any) error
	now  func() time.Time

	mu      sync.Mutex
	pending map[string]*pendingFormation // groupID -> formation
	counter uint64                       // group generation source
}

// NewGroupFormationController builds a controller.
func NewGroupFormationController(
	server *Server,
	gate *registry.DistributedFeatureGate,
	guard *registry.GroupReplayGuard,
	config GroupFormationConfig,
	sign func(*protocol.GroupManifest) (string, error),
	send func(providerID string, frame any) error,
	now func() time.Time,
) *GroupFormationController {
	if now == nil {
		now = time.Now
	}
	// Zero timeouts are not "no timeout" — they are an INSTANT one. A zero
	// LoadTimeout makes LoadDeadline equal `now`, which is non-zero, so the
	// IsZero guard in ExpireLoading does not skip it and every committed group
	// is destroyed on the very next tick. Same shape for PrepareTimeout, which
	// would expire formations before any vote could arrive.
	defaults := DefaultGroupFormationConfig()
	if config.PrepareTimeout <= 0 {
		config.PrepareTimeout = defaults.PrepareTimeout
	}
	if config.LoadTimeout <= 0 {
		config.LoadTimeout = defaults.LoadTimeout
	}
	if config.MinScheduleOverlap <= 0 {
		config.MinScheduleOverlap = defaults.MinScheduleOverlap
	}
	if config.LogicalSlots <= 0 {
		config.LogicalSlots = defaults.LogicalSlots
	}
	if config.MinTrust == "" {
		config.MinTrust = defaults.MinTrust
	}
	return &GroupFormationController{
		server:  server,
		gate:    gate,
		guard:   guard,
		config:  config,
		sign:    sign,
		send:    send,
		now:     now,
		pending: make(map[string]*pendingFormation),
	}
}

// PendingCount reports formations awaiting votes (test/observability helper).
func (c *GroupFormationController) PendingCount() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.pending)
}

// Tick runs one formation pass over the supplied candidates.
//
// Returns the number of formations started. Does nothing at all when the
// feature gate is off, which is the default.
func (c *GroupFormationController) Tick(candidates []registry.FormationCandidate) int {
	if c.gate == nil || !c.gate.IsEnabled() {
		return 0
	}
	now := c.now()
	c.expirePending(now)
	c.expireStalledLoads(now)

	// Candidates already in a formation must not be offered again.
	c.mu.Lock()
	inFlight := make(map[string]struct{})
	for _, p := range c.pending {
		for _, m := range p.members {
			inFlight[m.ProviderID] = struct{}{}
		}
	}
	c.mu.Unlock()

	eligible := make([]registry.FormationCandidate, 0, len(candidates))
	for _, cand := range candidates {
		if _, busy := inFlight[cand.ProviderID]; busy || cand.Grouped {
			continue
		}
		eligible = append(eligible, cand)
	}

	started := 0
	for _, pair := range registry.FormCompatiblePairs(eligible, now, c.config.MinScheduleOverlap) {
		if err := c.beginFormation(pair, now); err != nil {
			c.server.recordGroupFormation(formationOutcomeIncompatible)
			continue
		}
		started++
	}
	return started
}

// beginFormation issues PREPARE to a candidate pair.
func (c *GroupFormationController) beginFormation(
	pair [2]registry.FormationCandidate, now time.Time,
) error {
	// The gate is re-checked per pair, not just per tick: an operator can
	// disable mid-tick and nothing further should be committed.
	decision := c.gate.Evaluate(registry.DistributedGateRequest{
		ModelID:         pair[0].ModelID,
		WorldSize:       registry.DistributedWorldSizeV1,
		Backend:         "jaccl",
		ChipClass:       pair[0].ChipClass,
		ProviderBuild:   pair[0].Build,
		ProtocolVersion: pair[0].Protocol,
	})
	if !decision.Allowed {
		c.server.recordGroupFormation(formationOutcomeGateDenied)
		return errors.New(decision.Reason)
	}

	members := []registry.GroupMember{
		{ProviderID: pair[0].ProviderID, Rank: 0, TrustLevel: pair[0].TrustLevel,
			SealingKey: pair[0].SealingKey},
		{ProviderID: pair[1].ProviderID, Rank: 1, TrustLevel: pair[1].TrustLevel,
			SealingKey: pair[1].SealingKey},
	}

	// Trust is enforced BEFORE anything is sent: a group is only as
	// trustworthy as its weakest member, and forming one below the floor
	// would put plaintext on a machine the policy excluded.
	probe := &registry.DistributedGroup{Members: members}
	if err := registry.EnforceGroupTrust(probe, c.config.MinTrust); err != nil {
		c.server.recordGroupFormation(formationOutcomeTrustTooLow)
		return err
	}

	nonce, err := newFormationNonce()
	if err != nil {
		c.server.recordGroupFormation(formationOutcomeManifestError)
		return err
	}

	c.mu.Lock()
	c.counter++
	generation := c.counter
	c.mu.Unlock()

	groupID := fmt.Sprintf("grp-%s-%d", pair[0].ModelID, generation)
	scheduleEnd := pair[0].ScheduleEnd
	if pair[1].ScheduleEnd.Before(scheduleEnd) {
		scheduleEnd = pair[1].ScheduleEnd
	}

	manifest := protocol.GroupManifest{
		GroupID:    groupID,
		Generation: generation,
		ModelID:    pair[0].ModelID,
		ModelHash:  pair[0].ModelHash,
		Members: []protocol.GroupManifestMember{
			{ProviderID: members[0].ProviderID, Rank: 0, SealingKey: members[0].SealingKey,
				TrustLevel: string(members[0].TrustLevel)},
			{ProviderID: members[1].ProviderID, Rank: 1, SealingKey: members[1].SealingKey,
				TrustLevel: string(members[1].TrustLevel)},
		},
		ProviderBuild:   pair[0].Build,
		ProtocolVersion: pair[0].Protocol,
		HardwareClass:   pair[0].ChipClass,
		ScheduleEnd:     scheduleEnd,
		IssuedAt:        now,
		ExpiresAt:       now.Add(protocol.GroupManifestLifetime),
		Nonce:           nonce,
	}
	signature, err := c.sign(&manifest)
	if err != nil {
		c.server.recordGroupFormation(formationOutcomeManifestError)
		return err
	}
	manifest.Signature = signature

	// Burn the nonce at issue, not at use. A manifest that was sent can never
	// be presented a second time even if this formation aborts.
	if c.guard != nil {
		if err := c.guard.Admit(&manifest, now); err != nil {
			c.server.recordGroupFormation(formationOutcomeManifestError)
			return err
		}
	}

	frame := protocol.GroupPrepareMessage{
		Type: protocol.TypeGroupPrepare, Manifest: manifest,
	}
	for _, m := range members {
		if err := c.send(m.ProviderID, frame); err != nil {
			// Nothing was committed, so release the pair immediately rather
			// than leaving the reachable member holding a reservation.
			c.abortFormation(manifest, members, "prepare_send_failed")
			return err
		}
	}

	c.mu.Lock()
	c.pending[groupID] = &pendingFormation{
		manifest:  manifest,
		members:   members,
		modelID:   pair[0].ModelID,
		votes:     make(map[string]bool, len(members)),
		expiresAt: now.Add(c.config.PrepareTimeout),
	}
	c.mu.Unlock()
	return nil
}

// HandleVote records one member's PREPARE answer and resolves the formation
// once every member has replied.
func (c *GroupFormationController) HandleVote(vote protocol.GroupPrepareVoteMessage) error {
	c.mu.Lock()
	formation, ok := c.pending[vote.GroupID]
	if !ok {
		c.mu.Unlock()
		return fmt.Errorf("%w: %s", ErrFormationUnknown, vote.GroupID)
	}
	// A vote for a superseded generation is ignored rather than applied: the
	// formation it refers to no longer exists.
	if formation.manifest.Generation != vote.Generation {
		c.mu.Unlock()
		return fmt.Errorf("%w: %s gen %d", ErrFormationSuperseded, vote.GroupID, vote.Generation)
	}
	if _, member := memberByID(formation.members, vote.ProviderID); !member {
		c.mu.Unlock()
		return fmt.Errorf("%w: %s is not a member", ErrFormationUnknown, vote.ProviderID)
	}
	formation.votes[vote.ProviderID] = vote.Accepted
	resolved := formation.allVotesIn()
	accepted := formation.accepted()
	if resolved {
		delete(c.pending, vote.GroupID)
	}
	c.mu.Unlock()

	if !resolved {
		return nil
	}
	if !accepted {
		// Any rejection aborts the whole formation. Retrying the same pair
		// would just reproduce the same rejection.
		c.abortFormation(formation.manifest, formation.members, "prepare_rejected")
		c.server.recordGroupFormation(formationOutcomeIncompatible)
		return nil
	}
	return c.commitFormation(formation)
}

// commitFormation registers the group as loading and tells both members to
// commit.
func (c *GroupFormationController) commitFormation(formation *pendingFormation) error {
	idx := c.server.registry.DistributedGroups()
	if idx == nil {
		c.abortFormation(formation.manifest, formation.members, "distributed_disabled")
		return errors.New("api: distributed group index detached mid-formation")
	}

	now := c.now()
	group := &registry.DistributedGroup{
		GroupID:      formation.manifest.GroupID,
		Generation:   formation.manifest.Generation,
		ModelID:      formation.modelID,
		ModelHash:    formation.manifest.ModelHash,
		State:        registry.GroupLoading,
		Members:      formation.members,
		LogicalSlots: c.config.LogicalSlots,
		ScheduleEnd:  formation.manifest.ScheduleEnd,
		LoadDeadline: now.Add(c.config.LoadTimeout),
		CreatedAt:    now,
		UpdatedAt:    now,
	}
	if err := idx.Upsert(group); err != nil {
		c.abortFormation(formation.manifest, formation.members, "invalid_group")
		return err
	}

	frame := protocol.GroupCommitMessage{
		Type:       protocol.TypeGroupCommit,
		GroupID:    formation.manifest.GroupID,
		Generation: formation.manifest.Generation,
	}
	for _, m := range formation.members {
		if err := c.send(m.ProviderID, frame); err != nil {
			// A member that cannot be told to commit will never report ready,
			// so tear the group down now instead of waiting for a timeout.
			idx.Remove(group.GroupID)
			c.abortFormation(formation.manifest, formation.members, "commit_send_failed")
			return err
		}
	}
	return nil
}

// HandleReady records a member's readiness. The group becomes servable only
// when the last member reports.
func (c *GroupFormationController) HandleReady(msg protocol.GroupReadyMessage) error {
	idx := c.server.registry.DistributedGroups()
	if idx == nil {
		return errors.New("api: distributed group index detached")
	}
	group, ok := idx.Get(msg.GroupID)
	if !ok {
		return fmt.Errorf("%w: %s", registry.ErrGroupNotFound, msg.GroupID)
	}
	if group.Generation != msg.Generation {
		return fmt.Errorf("%w: %s gen %d", ErrFormationSuperseded, msg.GroupID, msg.Generation)
	}
	return group.MarkMemberReady(msg.ProviderID, c.now())
}

// expirePending aborts formations that never resolved.
//
// This is the release valve: without it, one silent member strands the other's
// memory on a group that will never form.
func (c *GroupFormationController) expirePending(now time.Time) {
	c.mu.Lock()
	var expired []*pendingFormation
	for id, formation := range c.pending {
		if now.After(formation.expiresAt) {
			expired = append(expired, formation)
			delete(c.pending, id)
		}
	}
	c.mu.Unlock()

	for _, formation := range expired {
		c.abortFormation(formation.manifest, formation.members, "prepare_timeout")
		c.server.recordGroupFormation(formationOutcomeNoPartner)
	}
}

// expireStalledLoads fails groups that committed but never reported ready.
//
// Without this a member that crashes mid-load, or simply never calls back,
// holds both providers out of single-node scheduling indefinitely — the group
// sits in `loading`, which nothing else times out. Failing it releases the
// pair the same way an unresolved PREPARE does.
func (c *GroupFormationController) expireStalledLoads(now time.Time) {
	idx := c.server.registry.DistributedGroups()
	if idx == nil {
		return
	}
	for _, group := range idx.ExpireLoading(now) {
		frame := protocol.GroupAbortMessage{
			Type:       protocol.TypeGroupAbort,
			GroupID:    group.GroupID,
			Generation: group.Generation,
			Reason:     string(registry.GroupCloseLoadFailed),
		}
		for _, m := range group.Members {
			_ = c.send(m.ProviderID, frame)
		}
		// Release the providers back to single-node scheduling.
		idx.Remove(group.GroupID)
		c.server.recordGroupClose(registry.GroupCloseLoadFailed)
	}
}

// abortFormation tells every member to drop the formation. Best effort: a
// member that is already gone does not need telling.
func (c *GroupFormationController) abortFormation(
	manifest protocol.GroupManifest, members []registry.GroupMember, reason string,
) {
	frame := protocol.GroupAbortMessage{
		Type:       protocol.TypeGroupAbort,
		GroupID:    manifest.GroupID,
		Generation: manifest.Generation,
		Reason:     reason,
	}
	for _, m := range members {
		_ = c.send(m.ProviderID, frame)
	}
}

// DrainGroup tells a group's members to stop admitting and finish in flight.
func (c *GroupFormationController) DrainGroup(
	group *registry.DistributedGroup, reason registry.GroupCloseReason,
) {
	frame := protocol.GroupDrainMessage{
		Type:       protocol.TypeGroupDrain,
		GroupID:    group.GroupID,
		Generation: group.Generation,
		Reason:     string(reason),
	}
	for _, m := range group.Members {
		_ = c.send(m.ProviderID, frame)
	}
}

func memberByID(members []registry.GroupMember, id string) (registry.GroupMember, bool) {
	for _, m := range members {
		if m.ProviderID == id {
			return m, true
		}
	}
	return registry.GroupMember{}, false
}

// newFormationNonce produces a single-use manifest nonce.
func newFormationNonce() (string, error) {
	raw := make([]byte, 24)
	if _, err := rand.Read(raw); err != nil {
		return "", fmt.Errorf("api: formation nonce: %w", err)
	}
	return base64.RawURLEncoding.EncodeToString(raw), nil
}

// --- Scheduling ------------------------------------------------------------

// GroupFormationRunConfig controls the periodic pass.
type GroupFormationRunConfig struct {
	// Interval between formation passes.
	Interval time.Duration
	// Models the coordinator will try to form groups for. EMPTY MEANS NONE:
	// an empty list must never be read as "every model", or enabling the flag
	// would try to group the entire catalog.
	Models []string
	// Candidates narrows which providers may be grouped.
	Candidates registry.DistributedCandidateFilter
}

// DefaultGroupFormationRunConfig is the conservative default: no models, so
// nothing forms until an operator names one.
func DefaultGroupFormationRunConfig() GroupFormationRunConfig {
	return GroupFormationRunConfig{
		Interval: 30 * time.Second,
		Models:   nil,
		Candidates: registry.DistributedCandidateFilter{
			MinTrust:         registry.TrustHardware,
			RequireIdle:      true,
			FormationHorizon: time.Hour,
		},
	}
}

// RunPass performs one formation pass across the configured models.
//
// Exposed separately from Run so a test — or an operator triggering a pass by
// hand — can drive exactly one iteration.
func (c *GroupFormationController) RunPass(cfg GroupFormationRunConfig) int {
	// The expiry sweeps must run even when no model is configured, or a group
	// stuck loading would never be released after an operator narrows the
	// model list.
	now := c.now()
	c.expirePending(now)
	c.expireStalledLoads(now)
	c.expireSchedules(now)

	if c.gate == nil || !c.gate.IsEnabled() || len(cfg.Models) == 0 {
		return 0
	}

	started := 0
	for _, model := range cfg.Models {
		filter := cfg.Candidates
		filter.ModelID = model
		started += c.Tick(c.server.registry.DistributedFormationCandidates(filter, now))
	}
	return started
}

// expireSchedules drains groups whose advertised window has closed.
//
// Schedule expiry is normal operation, so members are told to DRAIN rather
// than abort: in-flight requests finish instead of failing at the boundary.
func (c *GroupFormationController) expireSchedules(now time.Time) {
	idx := c.server.registry.DistributedGroups()
	if idx == nil {
		return
	}
	for _, group := range idx.ExpireSchedules(now) {
		c.DrainGroup(group, registry.GroupCloseScheduleWindowEnded)
	}
}

// Run drives formation until the context is cancelled.
//
// Returns immediately with a no-op stop function when distributed serving is
// disabled, so an ordinary deployment starts no goroutine at all.
func (c *GroupFormationController) Run(
	ctx context.Context, cfg GroupFormationRunConfig,
) func() {
	if c.gate == nil {
		return func() {}
	}
	if cfg.Interval <= 0 {
		cfg.Interval = DefaultGroupFormationRunConfig().Interval
	}
	ctx, cancel := context.WithCancel(ctx)
	go func() {
		ticker := time.NewTicker(cfg.Interval)
		defer ticker.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-ticker.C:
				c.RunPass(cfg)
			}
		}
	}()
	return cancel
}
