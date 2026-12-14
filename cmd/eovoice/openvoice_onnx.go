package main

import (
	"fmt"
	"math"
	"math/rand/v2"
)

// Tensor signature for tools/export_openvoice_onnx.py exports, verified
// on the training machine 2026-12-14 (ref_enc ~1e-6, vc ~1e-8):
//
//	ref_enc.onnx  spec_t [1, frames, bins]        -> g [1, gin]
//	vc.onnx       spec [1, bins, frames], spec_len [1] int64,
//	              sid_src [1, gin, 1], sid_tgt [1, gin, 1],
//	              eps [1, inter, frames], tau [1] -> audio [1, 1, samples]
//
// One vc.onnx serves every tau: the posterior noise eps ~ N(0,1) and tau
// are runtime inputs (tau=0 is the deterministic posterior mean). This
// file only builds/validates the flat tensors; feeding them to a session
// is the onnxruntime_go wrapper still to vendor (zero deps until then).

const (
	OpenVoiceRefEncFile = "ref_enc.onnx"
	OpenVoiceVCFile     = "vc.onnx"
	// OpenVoice V2 converter geometry (config.json): filter_length 1024,
	// gin_channels 256, inter_channels 192.
	OpenVoiceBins  = 513
	OpenVoiceGin   = 256
	OpenVoiceInter = 192
)

// ValidateTau mirrors export_openvoice_onnx.py validate_tau: 0<=tau<=1.
func ValidateTau(tau float64) error {
	if math.IsNaN(tau) || math.IsInf(tau, 0) || tau < 0 || tau > 1 {
		return fmt.Errorf("bad tau %v (want 0<=tau<=1)", tau)
	}
	return nil
}

// FlattenSpec lays a [bins][frames] spectrogram (Spectrogram's output)
// out row-major as the [1, bins, frames] vc.onnx "spec" tensor, and
// returns the frame count for spec_len / eps sizing.
func FlattenSpec(spec [][]float32) (flat []float32, frames int, err error) {
	if len(spec) == 0 {
		return nil, 0, fmt.Errorf("spec: no bins")
	}
	frames = len(spec[0])
	if frames == 0 {
		return nil, 0, fmt.Errorf("spec: no frames")
	}
	flat = make([]float32, 0, len(spec)*frames)
	for b, row := range spec {
		if len(row) != frames {
			return nil, 0, fmt.Errorf("spec: bin %d has %d frames, want %d", b, len(row), frames)
		}
		flat = append(flat, row...)
	}
	return flat, frames, nil
}

// FlattenSpecT lays [bins][frames] out as ref_enc.onnx "spec_t"
// [1, frames, bins] (the transpose vc_worker feeds ref_enc).
func FlattenSpecT(spec [][]float32) ([]float32, int, error) {
	_, frames, err := FlattenSpec(spec)
	if err != nil {
		return nil, 0, err
	}
	flat := make([]float32, 0, len(spec)*frames)
	for f := 0; f < frames; f++ {
		for b := range spec {
			flat = append(flat, spec[b][f])
		}
	}
	return flat, frames, nil
}

// VCTensors is one vc.onnx call's inputs, flat row-major.
type VCTensors struct {
	Spec    []float32 // [1, bins, frames]
	SpecLen []int64   // [1]
	SidSrc  []float32 // [1, gin, 1]
	SidTgt  []float32 // [1, gin, 1]
	Eps     []float32 // [1, inter, frames], N(0,1)
	Tau     []float32 // [1]
	Frames  int
}

// BuildVCTensors validates shapes/tau and draws eps from rng (nil =>
// math/rand/v2 global). Pass a seeded rng for reproducible conversions;
// eps is drawn even at tau=0 so tensor shapes never depend on tau.
func BuildVCTensors(spec [][]float32, sidSrc, sidTgt []float32, tau float64, rng *rand.Rand) (VCTensors, error) {
	if err := ValidateTau(tau); err != nil {
		return VCTensors{}, err
	}
	if len(sidSrc) == 0 || len(sidSrc) != len(sidTgt) {
		return VCTensors{}, fmt.Errorf("sid_src/sid_tgt lengths %d/%d, want equal non-zero", len(sidSrc), len(sidTgt))
	}
	flat, frames, err := FlattenSpec(spec)
	if err != nil {
		return VCTensors{}, err
	}
	eps := make([]float32, OpenVoiceInter*frames)
	for i := range eps {
		if rng != nil {
			eps[i] = float32(rng.NormFloat64())
		} else {
			eps[i] = float32(rand.NormFloat64())
		}
	}
	return VCTensors{
		Spec:    flat,
		SpecLen: []int64{int64(frames)},
		SidSrc:  append([]float32(nil), sidSrc...),
		SidTgt:  append([]float32(nil), sidTgt...),
		Eps:     eps,
		Tau:     []float32{float32(tau)},
		Frames:  frames,
	}, nil
}
