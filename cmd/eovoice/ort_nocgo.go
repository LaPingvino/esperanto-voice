//go:build !cgo

package main

import "fmt"

// CGO_ENABLED=0 stubs: the native ORT path needs cgo for dlopen.
// Everything else in eovoice (adapt/menu/phonemes/distill, Python
// worker clone/score) works without it.

type ORT struct {
	LibPath string
	Version string
}

func OpenORT(libPath string) (*ORT, error) {
	return nil, fmt.Errorf("native onnxruntime path needs a cgo build (CGO_ENABLED=1); this binary was built with CGO_ENABLED=0")
}

func (o *ORT) Close() {}

type ORTSession struct {
	Inputs  []string
	Outputs []string
	Model   string
}

func (o *ORT) OpenSession(model string, threads int) (*ORTSession, error) {
	return nil, fmt.Errorf("native onnxruntime path needs a cgo build (CGO_ENABLED=1)")
}

func (s *ORTSession) Close() {}

func (s *ORTSession) Run(inputs []ORTTensor, outputNames []string) ([]ORTTensor, error) {
	return nil, fmt.Errorf("native onnxruntime path needs a cgo build (CGO_ENABLED=1)")
}
