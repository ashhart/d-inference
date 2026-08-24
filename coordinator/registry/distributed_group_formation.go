package registry

// Stage 8: group formation, replay protection, and per-member sealing.
//
// Two properties this file exists to guarantee:
//
//  1. A manifest cannot be replayed. Nonces are single-use and remembered past
//     expiry, and the store is pluggable so the memory survives a coordinator
//     restart -- an in-memory-only guard would forget every spent nonce on
//     redeploy, reopening the exact window it was built to close.
//
//  2. Every member gets its OWN sealed copy of a request. Rank 1 must never
//     receive plaintext relayed by rank 0: both are final decryption endpoints
//     and both must be sealed to independently, against their own attested key.

import (
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/eigeninference/d-inference/coordinator/protocol"
)

var (
	// ErrGroupTrustBelowMinimum is returned when the weakest member drags the
	// group below the configured trust floor.
	ErrGroupTrustBelowMinimum = errors.New("registry: group trust below minimum")
	// ErrSealingKeyMissing is returned when a member has no attested key to
	// seal to. Falling back to relaying via rank 0 is never acceptable.
	ErrSealingKeyMissing = errors.New("registry: member has no sealing key")
)

// NonceStore remembers spent manifest nonces.
//
// Implementations must be durable enough to survive a coordinator restart;
// the in-memory implementation below is for tests and single-process use.
type NonceStore interface {
	// Consume records a nonce as spent, returning false if already used.
	Consume(nonce string, retainUntil time.Time) bool
	// Purge drops entries whose retention has elapsed.
	Purge(now time.Time)
}

// MemoryNonceStore is an in-process NonceStore.
type MemoryNonceStore struct {
	mu    sync.Mutex
	spent map[string]time.Time
}

// NewMemoryNonceStore creates an empty store.
func NewMemoryNonceStore() *MemoryNonceStore {
	return &MemoryNonceStore{spent: make(map[string]time.Time)}
}

// Consume marks a nonce spent. Returns false if it was already used.
func (s *MemoryNonceStore) Consume(nonce string, retainUntil time.Time) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, used := s.spent[nonce]; used {
		return false
	}
	s.spent[nonce] = retainUntil
	return true
}

// Purge removes entries past their retention.
func (s *MemoryNonceStore) Purge(now time.Time) {
	s.mu.Lock()
	defer s.mu.Unlock()
	for nonce, until := range s.spent {
		if now.After(until) {
			delete(s.spent, nonce)
		}
	}
}

// Len reports how many nonces are retained (test helper).
func (s *MemoryNonceStore) Len() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.spent)
}

// GroupReplayGuard validates manifests and enforces single use.
type GroupReplayGuard struct {
	store NonceStore
}

// NewGroupReplayGuard wraps a NonceStore.
func NewGroupReplayGuard(store NonceStore) *GroupReplayGuard {
	return &GroupReplayGuard{store: store}
}

// Admit validates a manifest and consumes its nonce.
//
// Retention runs to expiry PLUS the replay window, so a manifest cannot be
// re-presented during the clock-skew grace period after it expires.
func (g *GroupReplayGuard) Admit(m *protocol.GroupManifest, now time.Time) error {
	if err := m.Validate(now); err != nil {
		return err
	}
	retainUntil := m.ExpiresAt.Add(protocol.GroupReplayRetention)
	if !g.store.Consume(m.Nonce, retainUntil) {
		return protocol.ErrManifestReplayed
	}
	return nil
}

// SealedRequest is one member's independently sealed copy of a request.
type SealedRequest struct {
	ProviderID string
	Rank       int
	// SealingKey is the member's own attested key; never rank 0's.
	SealingKey string
	// Ciphertext is sealed to SealingKey.
	Ciphertext []byte
	// RequestDigest lets every member verify it decrypted the SAME request.
	// A mismatch means the members were handed different work and the step
	// would silently diverge.
	RequestDigest string
}

// SealRequestForGroup produces one independently sealed request per member.
//
// seal is injected so this stays testable without real crypto; production
// passes the coordinator's NaCl box sealer.
func SealRequestForGroup(
	g *DistributedGroup,
	plaintext []byte,
	requestDigest string,
	seal func(plaintext []byte, sealingKey string) ([]byte, error),
) ([]SealedRequest, error) {
	if !g.IsServable() {
		return nil, ErrGroupNotReady
	}
	if err := g.Validate(); err != nil {
		return nil, err
	}

	g.SortMembers()
	out := make([]SealedRequest, 0, len(g.Members))
	for _, m := range g.Members {
		if m.SealingKey == "" {
			return nil, fmt.Errorf("%w: %s", ErrSealingKeyMissing, m.ProviderID)
		}
		ciphertext, err := seal(plaintext, m.SealingKey)
		if err != nil {
			return nil, fmt.Errorf("registry: sealing for %s: %w", m.ProviderID, err)
		}
		out = append(out, SealedRequest{
			ProviderID:    m.ProviderID,
			Rank:          m.Rank,
			SealingKey:    m.SealingKey,
			Ciphertext:    ciphertext,
			RequestDigest: requestDigest,
		})
	}
	return out, nil
}

// EnforceGroupTrust rejects a group whose weakest member is below the floor.
func EnforceGroupTrust(g *DistributedGroup, minimum TrustLevel) error {
	actual := g.GroupTrust()
	if trustRank(actual) < trustRank(minimum) {
		return fmt.Errorf("%w: group trust %s below minimum %s",
			ErrGroupTrustBelowMinimum, actual, minimum)
	}
	return nil
}

// FormationCandidate is a provider offered for grouping.
type FormationCandidate struct {
	ProviderID  string
	TrustLevel  TrustLevel
	SealingKey  string
	ModelID     string
	ModelHash   string
	Build       string
	Protocol    int
	ChipClass   string
	ScheduleEnd time.Time
	FreeSlots   int
	Grouped     bool
}

// FormCompatiblePairs greedily pairs candidates that can serve together.
//
// Deliberately strict: an incompatible pair that forms anyway fails later at
// PREPARE, after the coordinator has already taken both providers out of
// single-provider rotation.
func FormCompatiblePairs(candidates []FormationCandidate, now time.Time, minimumOverlap time.Duration) [][2]FormationCandidate {
	var pairs [][2]FormationCandidate
	used := make(map[string]bool)

	for i := range candidates {
		a := candidates[i]
		if used[a.ProviderID] || a.Grouped || a.FreeSlots < 1 {
			continue
		}
		for j := i + 1; j < len(candidates); j++ {
			b := candidates[j]
			if used[b.ProviderID] || b.Grouped || b.FreeSlots < 1 {
				continue
			}
			if !candidatesCompatible(a, b, now, minimumOverlap) {
				continue
			}
			used[a.ProviderID] = true
			used[b.ProviderID] = true
			pairs = append(pairs, [2]FormationCandidate{a, b})
			break
		}
	}
	return pairs
}

func candidatesCompatible(a, b FormationCandidate, now time.Time, minimumOverlap time.Duration) bool {
	if a.ProviderID == b.ProviderID {
		return false
	}
	if a.ModelID != b.ModelID || a.ModelHash != b.ModelHash {
		return false
	}
	if a.Build != b.Build || a.Protocol != b.Protocol {
		return false
	}
	// Heterogeneous chips make one rank a permanent straggler: the whole step
	// runs at the slower member's pace.
	if a.ChipClass != b.ChipClass {
		return false
	}
	// Both must stay up long enough for the load to be worth paying for.
	end := a.ScheduleEnd
	if b.ScheduleEnd.Before(end) {
		end = b.ScheduleEnd
	}
	return end.Sub(now) >= minimumOverlap
}
