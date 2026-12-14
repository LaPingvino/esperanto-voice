package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"sync"
)

// WorkerConfig locates the Python environment and MIT OpenVoice V2 assets.
type WorkerConfig struct {
	PythonBin     string
	WorkerScript  string
	OpenVoiceCode string
	OpenVoiceCkpt string
	HFHome        string
	Threads       int // CPU threads per Python worker
	Workers       int // number of parallel persistent worker processes
}

type pyWorker struct {
	cmd    *exec.Cmd
	stdin  io.WriteCloser
	stdout *bufio.Scanner
	mu     sync.Mutex
}

func startPyWorker(cfg WorkerConfig) (*pyWorker, error) {
	args := []string{
		cfg.WorkerScript,
		"--openvoice-code", cfg.OpenVoiceCode,
		"--openvoice-ckpt", cfg.OpenVoiceCkpt,
		"--threads", fmt.Sprintf("%d", cfg.Threads),
	}
	cmd := exec.Command(cfg.PythonBin, args...)
	cmd.Env = append(os.Environ(),
		fmt.Sprintf("OMP_NUM_THREADS=%d", cfg.Threads),
		fmt.Sprintf("OPENBLAS_NUM_THREADS=%d", cfg.Threads),
		fmt.Sprintf("MKL_NUM_THREADS=%d", cfg.Threads),
		"HF_HOME="+cfg.HFHome,
		"HF_HUB_OFFLINE=1",
		"PYTHONUNBUFFERED=1",
	)
	cmd.Stderr = os.Stderr

	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	stdoutPipe, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("start vc_worker: %w", err)
	}
	sc := bufio.NewScanner(stdoutPipe)
	sc.Buffer(make([]byte, 64*1024), 4*1024*1024)
	w := &pyWorker{cmd: cmd, stdin: stdin, stdout: sc}

	// Verify startup handshake.
	var pong struct {
		OK    bool   `json:"ok"`
		Error string `json:"error"`
	}
	if err := w.Call(map[string]any{"op": "ping"}, &pong); err != nil {
		_ = w.Close()
		return nil, fmt.Errorf("worker ping failed: %w", err)
	}
	if !pong.OK {
		_ = w.Close()
		return nil, fmt.Errorf("worker ping error: %s", pong.Error)
	}
	return w, nil
}

func (w *pyWorker) Call(req any, resp any) error {
	w.mu.Lock()
	defer w.mu.Unlock()

	raw, err := json.Marshal(req)
	if err != nil {
		return err
	}
	raw = append(raw, '\n')
	if _, err := w.stdin.Write(raw); err != nil {
		return fmt.Errorf("write worker stdin: %w", err)
	}
	if !w.stdout.Scan() {
		if err := w.stdout.Err(); err != nil {
			return fmt.Errorf("read worker stdout: %w", err)
		}
		return io.EOF
	}
	if err := json.Unmarshal(w.stdout.Bytes(), resp); err != nil {
		return fmt.Errorf("decode worker json %q: %w", w.stdout.Text(), err)
	}
	return nil
}

func (w *pyWorker) Close() error {
	_ = w.stdin.Close()
	return w.cmd.Wait()
}

// WorkerPool runs a fixed pool of persistent Python workers, handing out free
// workers via a buffered channel so callers stay simple and thread-safe.
type WorkerPool struct {
	workers []*pyWorker
	avail   chan *pyWorker
}

func NewWorkerPool(cfg WorkerConfig) (*WorkerPool, error) {
	n := cfg.Workers
	if n < 1 {
		n = 1
	}
	pool := &WorkerPool{
		workers: make([]*pyWorker, 0, n),
		avail:   make(chan *pyWorker, n),
	}
	for i := 0; i < n; i++ {
		w, err := startPyWorker(cfg)
		if err != nil {
			pool.Close()
			return nil, err
		}
		pool.workers = append(pool.workers, w)
		pool.avail <- w
	}
	return pool, nil
}

func (p *WorkerPool) Call(req any, resp any) error {
	w := <-p.avail
	defer func() { p.avail <- w }()
	return w.Call(req, resp)
}

func (p *WorkerPool) Close() {
	for _, w := range p.workers {
		_ = w.Close()
	}
}
