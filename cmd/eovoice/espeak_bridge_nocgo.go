//go:build !cgo

package main

import "fmt"

// CGO_ENABLED=0 builds have no libespeak-ng bridge; Phonemize falls
// back to the espeak-ng CLI approximation.
func espeakBridgeClause(voice, clause string) (string, error) {
	return "", fmt.Errorf("libespeak-ng bridge requires cgo")
}

func EspeakBridgeAvailable() bool { return false }
