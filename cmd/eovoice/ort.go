package main

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// Vendored ONNX Runtime wrapper (roadmap 1-2): dlopen libonnxruntime at
// runtime (no link-time dependency, no external Go module) through a
// small C shim in ort_cgo.go against internal/ort/onnxruntime_c_api.h.
// Builds with CGO_ENABLED=0 get ort_nocgo.go stubs that error clearly;
// everything else in eovoice stays pure Go either way.

// ORTTensor is one named input/output tensor, float32 or int64.
type ORTTensor struct {
	Name  string
	Shape []int64
	F32   []float32 // non-nil for float32 tensors
	I64   []int64   // non-nil for int64 tensors
}

func (t ORTTensor) count() int {
	n := 1
	for _, d := range t.Shape {
		n *= int(d)
	}
	if len(t.Shape) == 0 {
		n = 1
	}
	return n
}

func (t ORTTensor) validate() error {
	if t.Name == "" {
		return fmt.Errorf("ort tensor: empty name")
	}
	for _, d := range t.Shape {
		if d < 0 {
			return fmt.Errorf("ort tensor %s: negative dim %d", t.Name, d)
		}
	}
	n := t.count()
	switch {
	case t.F32 != nil && t.I64 != nil:
		return fmt.Errorf("ort tensor %s: both F32 and I64 set", t.Name)
	case t.F32 != nil:
		if len(t.F32) != n {
			return fmt.Errorf("ort tensor %s: %d float32 for shape %v (want %d)", t.Name, len(t.F32), t.Shape, n)
		}
	case t.I64 != nil:
		if len(t.I64) != n {
			return fmt.Errorf("ort tensor %s: %d int64 for shape %v (want %d)", t.Name, len(t.I64), t.Shape, n)
		}
	default:
		return fmt.Errorf("ort tensor %s: neither F32 nor I64 set", t.Name)
	}
	return nil
}

// FindORTLib locates libonnxruntime: explicit path, $EOVOICE_ORT_LIB,
// $ONNXRUNTIME_LIB, Python venvs (the Piper venv already carries ORT),
// system library paths, finally the bare soname for the loader search.
func FindORTLib(explicit string) string {
	if explicit != "" {
		return explicit
	}
	for _, env := range []string{"EOVOICE_ORT_LIB", "ONNXRUNTIME_LIB"} {
		if v := os.Getenv(env); v != "" {
			return v
		}
	}
	var patterns []string
	if home, err := os.UserHomeDir(); err == nil {
		patterns = append(patterns,
			filepath.Join(home, ".venvs", "*", "lib", "python*", "site-packages", "onnxruntime", "capi", "libonnxruntime.so*"),
			filepath.Join(home, "esperanto-voice-training", "tts-work", "venv", "lib", "python*", "site-packages", "onnxruntime", "capi", "libonnxruntime.so*"),
		)
	}
	patterns = append(patterns,
		"/usr/lib/x86_64-linux-gnu/libonnxruntime.so*",
		"/usr/lib/libonnxruntime.so*",
		"/usr/local/lib/libonnxruntime.so*",
	)
	for _, pat := range patterns {
		matches, _ := filepath.Glob(pat)
		// Prefer the versioned real library over provider shims/symlinks
		// of other names; glob already restricts to libonnxruntime.so*.
		sort.Strings(matches)
		for _, m := range matches {
			if strings.Contains(m, "providers") {
				continue
			}
			if st, err := os.Stat(m); err == nil && st.Size() > 1<<20 {
				return m
			}
		}
	}
	return "libonnxruntime.so"
}
