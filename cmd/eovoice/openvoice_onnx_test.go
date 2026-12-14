package main

import (
	"math"
	"math/rand/v2"
	"testing"
)

func TestOpenVoiceTensorSignature(t *testing.T) {
	spec := [][]float32{{1, 2, 3}, {4, 5, 6}} // [bins=2][frames=3]
	flat, frames, err := FlattenSpec(spec)
	if err != nil || frames != 3 {
		t.Fatalf("FlattenSpec: frames=%d err=%v", frames, err)
	}
	for i, want := range []float32{1, 2, 3, 4, 5, 6} {
		if flat[i] != want {
			t.Fatalf("spec[%d]=%v want %v", i, flat[i], want)
		}
	}
	flatT, _, err := FlattenSpecT(spec)
	if err != nil {
		t.Fatal(err)
	}
	for i, want := range []float32{1, 4, 2, 5, 3, 6} { // [frames][bins]
		if flatT[i] != want {
			t.Fatalf("spec_t[%d]=%v want %v", i, flatT[i], want)
		}
	}
	if _, _, err := FlattenSpec([][]float32{{1}, {1, 2}}); err == nil {
		t.Fatal("ragged spec accepted")
	}

	src := make([]float32, OpenVoiceGin)
	tgt := make([]float32, OpenVoiceGin)
	rng := rand.New(rand.NewPCG(1, 2))
	vt, err := BuildVCTensors(spec, src, tgt, 0, rng) // tau=0 valid
	if err != nil {
		t.Fatal(err)
	}
	if vt.Frames != 3 || vt.SpecLen[0] != 3 || len(vt.Eps) != OpenVoiceInter*3 || vt.Tau[0] != 0 {
		t.Fatalf("bad tensors: frames=%d len=%v eps=%d tau=%v", vt.Frames, vt.SpecLen, len(vt.Eps), vt.Tau)
	}
	// Seeded rng => reproducible eps.
	vt2, _ := BuildVCTensors(spec, src, tgt, 0.35, rand.New(rand.NewPCG(1, 2)))
	for i := range vt.Eps {
		if vt.Eps[i] != vt2.Eps[i] {
			t.Fatalf("eps[%d] not reproducible", i)
		}
	}
	for _, bad := range []float64{-0.1, 1.1, math.NaN(), math.Inf(1)} {
		if _, err := BuildVCTensors(spec, src, tgt, bad, rng); err == nil {
			t.Fatalf("tau %v accepted", bad)
		}
	}
	if _, err := BuildVCTensors(spec, src, tgt[:10], 0.3, rng); err == nil {
		t.Fatal("mismatched sid lengths accepted")
	}
}
