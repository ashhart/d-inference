package e2e

// Stage 8: sealing one request independently to every member of a
// distributed serving group.
//
// With a group there are TWO final decryption endpoints, not one. The
// coordinator seals a separate copy to each member's own attested key, so no
// plaintext ever crosses the link between the two providers and neither
// member can read the other's copy.
//
// The digest is what keeps them honest with each other. Both members carry
// the same digest of the plaintext, so each can verify it decrypted the same
// request its peer did. Without it, two members handed different work would
// run a step together and silently produce a wrong reduction rather than an
// error.

import (
	"crypto/sha256"
	"encoding/base64"
	"errors"
	"fmt"
)

// Errors returned when sealing or verifying group requests.
var (
	ErrGroupNoMembers      = errors.New("e2e: group has no members to seal for")
	ErrGroupDuplicateKey   = errors.New("e2e: two group members share a sealing key")
	ErrGroupDigestMismatch = errors.New("e2e: member decrypted a different request than its peer")
)

// GroupRecipient is one member the coordinator must seal to.
type GroupRecipient struct {
	ProviderID string
	Rank       int
	// PublicKey is the member's OWN attested X25519 key, base64-encoded.
	PublicKey string
}

// SealedGroupRequest is one member's copy of a request.
type SealedGroupRequest struct {
	ProviderID string
	Rank       int
	Payload    *EncryptedPayload
	// Digest identifies the plaintext WITHOUT revealing it, so both members
	// can confirm they are working on the same request.
	Digest string
}

// RequestDigest is the canonical digest of a request plaintext.
//
// SHA-256 over the exact bytes that were sealed. It is safe to log and to put
// on the wire: it identifies the request without revealing it.
func RequestDigest(plaintext []byte) string {
	sum := sha256.Sum256(plaintext)
	return base64.StdEncoding.EncodeToString(sum[:])
}

// SealForGroup produces one independently sealed copy per member.
//
// Every member gets its own NaCl box against its own key. There is no relay
// through rank 0 and no shared ciphertext: compromising one member's key
// yields nothing about the other's copy beyond what that member could already
// read.
func SealForGroup(plaintext []byte, recipients []GroupRecipient) ([]SealedGroupRequest, string, error) {
	if len(recipients) == 0 {
		return nil, "", ErrGroupNoMembers
	}

	// Distinct keys are a correctness AND a security requirement: two members
	// sharing a key means one machine can read both copies, which collapses
	// the two-endpoint model back to one.
	seen := make(map[string]struct{}, len(recipients))
	for _, r := range recipients {
		if _, dup := seen[r.PublicKey]; dup {
			return nil, "", fmt.Errorf("%w: %s", ErrGroupDuplicateKey, r.ProviderID)
		}
		seen[r.PublicKey] = struct{}{}
	}

	digest := RequestDigest(plaintext)
	sealed := make([]SealedGroupRequest, 0, len(recipients))
	for _, r := range recipients {
		key, err := ParsePublicKey(r.PublicKey)
		if err != nil {
			return nil, "", fmt.Errorf("e2e: member %s public key: %w", r.ProviderID, err)
		}
		// A fresh ephemeral session per member: reusing one session across
		// members would tie their ciphertexts together.
		session, err := GenerateSessionKeys()
		if err != nil {
			return nil, "", fmt.Errorf("e2e: member %s session: %w", r.ProviderID, err)
		}
		payload, err := Encrypt(plaintext, key, session)
		if err != nil {
			return nil, "", fmt.Errorf("e2e: sealing for %s: %w", r.ProviderID, err)
		}
		sealed = append(sealed, SealedGroupRequest{
			ProviderID: r.ProviderID,
			Rank:       r.Rank,
			Payload:    payload,
			Digest:     digest,
		})
	}
	return sealed, digest, nil
}

// VerifyMemberDigest checks that what a member decrypted matches the digest
// its copy carried.
//
// This is the member-side half of the contract: decrypting successfully only
// proves the ciphertext was for you, not that it was the same request your
// peer received.
func VerifyMemberDigest(plaintext []byte, expectedDigest string) error {
	if actual := RequestDigest(plaintext); actual != expectedDigest {
		return fmt.Errorf("%w: expected %s, got %s", ErrGroupDigestMismatch, expectedDigest, actual)
	}
	return nil
}
