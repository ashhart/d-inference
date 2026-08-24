package e2e

// Stage 8: end-to-end proof that a group request is sealed independently to
// each member, that each member can decrypt only its own copy, and that both
// verify they received the same request.

import (
	"crypto/rand"
	"encoding/base64"
	"errors"
	"testing"

	"golang.org/x/crypto/nacl/box"
)

// member is a stand-in for a provider holding an attested keypair.
type member struct {
	providerID string
	rank       int
	publicKey  [32]byte
	privateKey [32]byte
}

func newMember(t *testing.T, id string, rank int) member {
	t.Helper()
	pub, priv, err := box.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatalf("GenerateKey: %v", err)
	}
	return member{providerID: id, rank: rank, publicKey: *pub, privateKey: *priv}
}

func (m member) recipient() GroupRecipient {
	return GroupRecipient{
		ProviderID: m.providerID,
		Rank:       m.rank,
		PublicKey:  base64.StdEncoding.EncodeToString(m.publicKey[:]),
	}
}

// The core property: each member decrypts its own copy and both agree on the
// request, with no plaintext crossing between them.
func TestGroupRequestIsSealedIndependentlyForEachMember(t *testing.T) {
	rank0 := newMember(t, "p0", 0)
	rank1 := newMember(t, "p1", 1)
	plaintext := []byte(`{"prompt":"the private part"}`)

	sealed, digest, err := SealForGroup(plaintext, []GroupRecipient{rank0.recipient(), rank1.recipient()})
	if err != nil {
		t.Fatalf("SealForGroup: %v", err)
	}
	if len(sealed) != 2 {
		t.Fatalf("expected 2 sealed copies, got %d", len(sealed))
	}

	// Each member decrypts ITS OWN copy with its own private key.
	for i, m := range []member{rank0, rank1} {
		got, err := DecryptWithPrivateKey(sealed[i].Payload, m.privateKey)
		if err != nil {
			t.Fatalf("member %s could not decrypt its own copy: %v", m.providerID, err)
		}
		if string(got) != string(plaintext) {
			t.Fatalf("member %s decrypted %q, want %q", m.providerID, got, plaintext)
		}
		// ...and confirms it is the same request its peer received.
		if err := VerifyMemberDigest(got, sealed[i].Digest); err != nil {
			t.Fatalf("member %s digest check: %v", m.providerID, err)
		}
		if sealed[i].Digest != digest {
			t.Fatal("every member must carry the same request digest")
		}
	}

	// The ciphertexts must genuinely differ; identical bytes would mean one
	// shared box rather than two independent ones.
	if string(sealed[0].Payload.Ciphertext) == string(sealed[1].Payload.Ciphertext) {
		t.Fatal("members must receive independently sealed ciphertexts")
	}
}

// No relay through rank 0: one member's key must not open the other's copy.
func TestOneMemberCannotDecryptTheOthersCopy(t *testing.T) {
	rank0 := newMember(t, "p0", 0)
	rank1 := newMember(t, "p1", 1)

	sealed, _, err := SealForGroup([]byte("secret"), []GroupRecipient{rank0.recipient(), rank1.recipient()})
	if err != nil {
		t.Fatalf("SealForGroup: %v", err)
	}

	if _, err := DecryptWithPrivateKey(sealed[1].Payload, rank0.privateKey); err == nil {
		t.Fatal("rank 0 must NOT be able to decrypt rank 1's copy")
	}
	if _, err := DecryptWithPrivateKey(sealed[0].Payload, rank1.privateKey); err == nil {
		t.Fatal("rank 1 must NOT be able to decrypt rank 0's copy")
	}
}

// A member handed different work than its peer must detect it rather than
// running a step that silently produces a wrong reduction.
func TestDigestMismatchIsDetected(t *testing.T) {
	err := VerifyMemberDigest([]byte("a different request"), RequestDigest([]byte("the real one")))
	if !errors.Is(err, ErrGroupDigestMismatch) {
		t.Fatalf("expected ErrGroupDigestMismatch, got %v", err)
	}
	if err := VerifyMemberDigest([]byte("same"), RequestDigest([]byte("same"))); err != nil {
		t.Fatalf("matching plaintext must verify: %v", err)
	}
}

// Two members sharing a key collapses the two-endpoint model back to one
// machine that can read everything.
func TestMembersSharingASealingKeyIsRejected(t *testing.T) {
	shared := newMember(t, "p0", 0)
	twin := shared
	twin.providerID = "p1"
	twin.rank = 1

	if _, _, err := SealForGroup([]byte("x"), []GroupRecipient{shared.recipient(), twin.recipient()}); !errors.Is(err, ErrGroupDuplicateKey) {
		t.Fatalf("expected ErrGroupDuplicateKey, got %v", err)
	}
}

func TestSealingRequiresAtLeastOneMember(t *testing.T) {
	if _, _, err := SealForGroup([]byte("x"), nil); !errors.Is(err, ErrGroupNoMembers) {
		t.Fatalf("expected ErrGroupNoMembers, got %v", err)
	}
}

func TestInvalidMemberKeyIsRejected(t *testing.T) {
	bad := GroupRecipient{ProviderID: "p0", Rank: 0, PublicKey: "not-base64!!"}
	if _, _, err := SealForGroup([]byte("x"), []GroupRecipient{bad}); err == nil {
		t.Fatal("a malformed member key must be rejected")
	}
}

// The digest identifies a request without revealing it, so it is safe to log
// and to put on the wire.
func TestRequestDigestIsStableAndDistinguishing(t *testing.T) {
	a := RequestDigest([]byte("request one"))
	if a != RequestDigest([]byte("request one")) {
		t.Fatal("digest must be stable for identical plaintext")
	}
	if a == RequestDigest([]byte("request two")) {
		t.Fatal("different requests must produce different digests")
	}
	if len(a) == 0 {
		t.Fatal("digest must not be empty")
	}
}
