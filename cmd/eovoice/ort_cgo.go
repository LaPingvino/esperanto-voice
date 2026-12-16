//go:build cgo

package main

/*
#cgo CFLAGS: -I${SRCDIR}/../../internal/ort
#cgo LDFLAGS: -ldl
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include "onnxruntime_c_api.h"

typedef struct {
  void* handle;
  const OrtApi* api;
  OrtEnv* env;
  char* version;
} eo_ort;

typedef struct {
  eo_ort* ort;
  OrtSession* session;
} eo_session;

typedef struct {
  int type; // 0=float32 1=int64, -1=other
  int rank;
  int64_t dims[8];
  void* data;
  size_t count;
} eo_out;

static char* eo_strdup(const char* s) {
  size_t n = strlen(s) + 1;
  char* p = (char*)malloc(n);
  if (p) memcpy(p, s, n);
  return p;
}

static char* eo_status_err(eo_ort* o, OrtStatus* st) {
  const char* msg = o->api->GetErrorMessage(st);
  char* copy = eo_strdup(msg ? msg : "onnxruntime error");
  o->api->ReleaseStatus(st);
  return copy;
}

static eo_ort* eo_ort_open(const char* libpath, char** err) {
  *err = NULL;
  void* handle = dlopen(libpath, RTLD_NOW | RTLD_LOCAL);
  if (!handle) { *err = eo_strdup(dlerror()); return NULL; }
  typedef const OrtApiBase* (*get_base_fn)(void);
  get_base_fn get_base = (get_base_fn)dlsym(handle, "OrtGetApiBase");
  if (!get_base) { *err = eo_strdup(dlerror()); dlclose(handle); return NULL; }
  const OrtApiBase* base = get_base();
  const OrtApi* api = NULL;
  // Header is API 33; OrtApi is append-only and we only call old
  // entry points, so request 32 first (asking above the library's
  // version logs a loud stderr warning) and fall back for older libs.
  for (uint32_t v = ORT_API_VERSION > 32 ? 32 : ORT_API_VERSION; v >= 17 && !api; v--) api = base->GetApi(v);
  if (!api) { *err = eo_strdup("libonnxruntime too old (no OrtApi >= 17)"); dlclose(handle); return NULL; }
  eo_ort* o = (eo_ort*)calloc(1, sizeof(eo_ort));
  o->handle = handle;
  o->api = api;
  const char* ver = base->GetVersionString();
  o->version = eo_strdup(ver ? ver : "?");
  OrtStatus* st = api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "eovoice", &o->env);
  if (st) { *err = eo_status_err(o, st); free(o->version); free(o); dlclose(handle); return NULL; }
  return o;
}

static const char* eo_ort_version(eo_ort* o) { return o->version; }

static void eo_ort_close(eo_ort* o) {
  if (!o) return;
  if (o->env) o->api->ReleaseEnv(o->env);
  free(o->version);
  dlclose(o->handle);
  free(o);
}

static eo_session* eo_session_open(eo_ort* o, const char* model, int threads, char** err) {
  *err = NULL;
  OrtSessionOptions* opts = NULL;
  OrtStatus* st = o->api->CreateSessionOptions(&opts);
  if (st) { *err = eo_status_err(o, st); return NULL; }
  if (threads > 0) {
    st = o->api->SetIntraOpNumThreads(opts, threads);
    if (!st) st = o->api->SetInterOpNumThreads(opts, 1);
    if (st) { *err = eo_status_err(o, st); o->api->ReleaseSessionOptions(opts); return NULL; }
  }
  eo_session* s = (eo_session*)calloc(1, sizeof(eo_session));
  s->ort = o;
  st = o->api->CreateSession(o->env, model, opts, &s->session);
  o->api->ReleaseSessionOptions(opts);
  if (st) { *err = eo_status_err(o, st); free(s); return NULL; }
  return s;
}

static void eo_session_close(eo_session* s) {
  if (!s) return;
  if (s->session) s->ort->api->ReleaseSession(s->session);
  free(s);
}

// kind: 0=input 1=output. Returns malloc'd name or NULL+err.
static char* eo_session_io_name(eo_session* s, int kind, size_t idx, char** err) {
  *err = NULL;
  OrtAllocator* alloc = NULL;
  OrtStatus* st = s->ort->api->GetAllocatorWithDefaultOptions(&alloc);
  if (st) { *err = eo_status_err(s->ort, st); return NULL; }
  char* name = NULL;
  st = kind == 0 ? s->ort->api->SessionGetInputName(s->session, idx, alloc, &name)
                 : s->ort->api->SessionGetOutputName(s->session, idx, alloc, &name);
  if (st) { *err = eo_status_err(s->ort, st); return NULL; }
  char* copy = eo_strdup(name);
  OrtStatus* fst = s->ort->api->AllocatorFree(alloc, name);
  if (fst) s->ort->api->ReleaseStatus(fst);
  return copy;
}

static int eo_session_io_count(eo_session* s, int kind, char** err) {
  *err = NULL;
  size_t n = 0;
  OrtStatus* st = kind == 0 ? s->ort->api->SessionGetInputCount(s->session, &n)
                            : s->ort->api->SessionGetOutputCount(s->session, &n);
  if (st) { *err = eo_status_err(s->ort, st); return -1; }
  return (int)n;
}

static void** eo_alloc_ptrs(int n) { return (void**)calloc(n > 0 ? n : 1, sizeof(void*)); }
static void eo_set_ptr(void** a, int i, void* p) { a[i] = p; }
static int* eo_alloc_ints(int n) { return (int*)calloc(n > 0 ? n : 1, sizeof(int)); }
static void eo_set_int(int* a, int i, int v) { a[i] = v; }
static int64_t* eo_alloc_i64s(int n) { return (int64_t*)calloc(n > 0 ? n : 1, sizeof(int64_t)); }
static void eo_set_i64(int64_t* a, int i, int64_t v) { a[i] = v; }
static eo_out* eo_alloc_outs(int n) { return (eo_out*)calloc(n > 0 ? n : 1, sizeof(eo_out)); }
static int eo_out_type(eo_out* o, int i) { return o[i].type; }
static int eo_out_rank(eo_out* o, int i) { return o[i].rank; }
static int64_t eo_out_dim(eo_out* o, int i, int d) { return o[i].dims[d]; }
static void* eo_out_data(eo_out* o, int i) { return o[i].data; }
static size_t eo_out_count(eo_out* o, int i) { return o[i].count; }
static void eo_free_outs(eo_out* o, int n) {
  if (!o) return;
  for (int i = 0; i < n; i++) free(o[i].data);
  free(o);
}

// shapes_flat holds all input shapes back to back; ranks[i] dims each.
// types: 0=float32 1=int64. Output data is copied out (malloc'd).
static int eo_session_run(eo_session* s, int n_in, const char** in_names,
                          int* in_types, void** in_datas,
                          int64_t* shapes_flat, int* in_ranks,
                          int n_out, const char** out_names,
                          eo_out* outs, char** err) {
  *err = NULL;
  const OrtApi* api = s->ort->api;
  OrtMemoryInfo* mem = NULL;
  OrtStatus* st = api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem);
  if (st) { *err = eo_status_err(s->ort, st); return -1; }
  OrtValue** in_vals = (OrtValue**)calloc(n_in > 0 ? n_in : 1, sizeof(OrtValue*));
  OrtValue** out_vals = (OrtValue**)calloc(n_out > 0 ? n_out : 1, sizeof(OrtValue*));
  int off = 0;
  for (int i = 0; i < n_in && !st; i++) {
    size_t count = 1;
    for (int d = 0; d < in_ranks[i]; d++) count *= (size_t)shapes_flat[off + d];
    if (in_ranks[i] == 0) count = 1;
    size_t bytes = count * (in_types[i] == 0 ? sizeof(float) : sizeof(int64_t));
    st = api->CreateTensorWithDataAsOrtValue(
        mem, in_datas[i], bytes, shapes_flat + off, (size_t)in_ranks[i],
        in_types[i] == 0 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
                         : ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
        &in_vals[i]);
    off += in_ranks[i];
  }
  if (!st) st = api->Run(s->session, NULL, in_names, (const OrtValue* const*)in_vals,
                         (size_t)n_in, out_names, (size_t)n_out, out_vals);
  for (int i = 0; i < n_in; i++) if (in_vals[i]) api->ReleaseValue(in_vals[i]);
  free(in_vals);
  api->ReleaseMemoryInfo(mem);
  if (st) {
    for (int i = 0; i < n_out; i++) if (out_vals[i]) api->ReleaseValue(out_vals[i]);
    free(out_vals);
    *err = eo_status_err(s->ort, st);
    return -1;
  }
  for (int i = 0; i < n_out; i++) {
    OrtTensorTypeAndShapeInfo* info = NULL;
    st = api->GetTensorTypeAndShape(out_vals[i], &info);
    if (st) break;
    ONNXTensorElementDataType et;
    size_t rank = 0, count = 0;
    st = api->GetTensorElementType(info, &et);
    if (!st) st = api->GetDimensionsCount(info, &rank);
    if (!st) st = api->GetTensorShapeElementCount(info, &count);
    if (!st && rank > 8) { api->ReleaseTensorTypeAndShapeInfo(info); st = NULL; *err = eo_strdup("output rank > 8 unsupported"); break; }
    if (!st) st = api->GetDimensions(info, outs[i].dims, rank);
    api->ReleaseTensorTypeAndShapeInfo(info);
    if (st) break;
    outs[i].rank = (int)rank;
    outs[i].count = count;
    outs[i].type = et == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ? 0
                 : et == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ? 1 : -1;
    if (outs[i].type < 0) { *err = eo_strdup("unsupported output element type (want float32/int64)"); break; }
    void* data = NULL;
    st = api->GetTensorMutableData(out_vals[i], &data);
    if (st) break;
    size_t bytes = count * (outs[i].type == 0 ? sizeof(float) : sizeof(int64_t));
    outs[i].data = malloc(bytes > 0 ? bytes : 1);
    memcpy(outs[i].data, data, bytes);
  }
  for (int i = 0; i < n_out; i++) if (out_vals[i]) api->ReleaseValue(out_vals[i]);
  free(out_vals);
  if (st) { *err = eo_status_err(s->ort, st); return -1; }
  if (*err) return -1;
  return 0;
}
*/
import "C"

import (
	"fmt"
	"runtime"
	"unsafe"
)

// ORT is a loaded libonnxruntime (dlopen). Safe for concurrent sessions.
type ORT struct {
	ort     *C.eo_ort
	LibPath string
	Version string
}

func OpenORT(libPath string) (*ORT, error) {
	libPath = FindORTLib(libPath)
	cpath := C.CString(libPath)
	defer C.free(unsafe.Pointer(cpath))
	var cerr *C.char
	o := C.eo_ort_open(cpath, &cerr)
	if o == nil {
		return nil, fmt.Errorf("load onnxruntime %s: %s", libPath, takeCErr(cerr))
	}
	return &ORT{ort: o, LibPath: libPath, Version: C.GoString(C.eo_ort_version(o))}, nil
}

func (o *ORT) Close() {
	if o.ort != nil {
		C.eo_ort_close(o.ort)
		o.ort = nil
	}
}

func takeCErr(cerr *C.char) string {
	if cerr == nil {
		return "unknown error"
	}
	defer C.free(unsafe.Pointer(cerr))
	return C.GoString(cerr)
}

// ORTSession is one loaded model. Run is safe for concurrent use
// (ONNX Runtime sessions are thread-safe for Run).
type ORTSession struct {
	sess    *C.eo_session
	Inputs  []string
	Outputs []string
	Model   string
}

func (o *ORT) OpenSession(model string, threads int) (*ORTSession, error) {
	cmodel := C.CString(model)
	defer C.free(unsafe.Pointer(cmodel))
	var cerr *C.char
	s := C.eo_session_open(o.ort, cmodel, C.int(threads), &cerr)
	if s == nil {
		return nil, fmt.Errorf("ort session %s: %s", model, takeCErr(cerr))
	}
	sess := &ORTSession{sess: s, Model: model}
	for kind, dst := range []*[]string{&sess.Inputs, &sess.Outputs} {
		n := C.eo_session_io_count(s, C.int(kind), &cerr)
		if n < 0 {
			sess.Close()
			return nil, fmt.Errorf("ort session %s io count: %s", model, takeCErr(cerr))
		}
		for i := 0; i < int(n); i++ {
			name := C.eo_session_io_name(s, C.int(kind), C.size_t(i), &cerr)
			if name == nil {
				sess.Close()
				return nil, fmt.Errorf("ort session %s io name: %s", model, takeCErr(cerr))
			}
			*dst = append(*dst, C.GoString(name))
			C.free(unsafe.Pointer(name))
		}
	}
	return sess, nil
}

func (s *ORTSession) Close() {
	if s.sess != nil {
		C.eo_session_close(s.sess)
		s.sess = nil
	}
}

// Run feeds inputs (by name) and returns the requested outputs
// (nil outputNames = all session outputs, in session order).
func (s *ORTSession) Run(inputs []ORTTensor, outputNames []string) ([]ORTTensor, error) {
	if len(outputNames) == 0 {
		outputNames = s.Outputs
	}
	for _, in := range inputs {
		if err := in.validate(); err != nil {
			return nil, err
		}
	}
	nIn, nOut := len(inputs), len(outputNames)
	// Input buffers are Go memory whose addresses are stored in C arrays
	// and read by ORT in a later call: pin them so this is allowed by the
	// cgo pointer rules and they stay alive until eo_session_run returns.
	var pinner runtime.Pinner
	defer pinner.Unpin()
	inNames := C.eo_alloc_ptrs(C.int(nIn))
	defer C.free(unsafe.Pointer(inNames))
	inDatas := C.eo_alloc_ptrs(C.int(nIn))
	defer C.free(unsafe.Pointer(inDatas))
	inTypes := C.eo_alloc_ints(C.int(nIn))
	defer C.free(unsafe.Pointer(inTypes))
	inRanks := C.eo_alloc_ints(C.int(nIn))
	defer C.free(unsafe.Pointer(inRanks))
	totalDims := 0
	for _, in := range inputs {
		totalDims += len(in.Shape)
	}
	shapes := C.eo_alloc_i64s(C.int(totalDims))
	defer C.free(unsafe.Pointer(shapes))
	outNames := C.eo_alloc_ptrs(C.int(nOut))
	defer C.free(unsafe.Pointer(outNames))
	outs := C.eo_alloc_outs(C.int(nOut))
	defer C.eo_free_outs(outs, C.int(nOut))

	var cstrings []*C.char
	defer func() {
		for _, cs := range cstrings {
			C.free(unsafe.Pointer(cs))
		}
	}()
	off := 0
	for i, in := range inputs {
		cs := C.CString(in.Name)
		cstrings = append(cstrings, cs)
		C.eo_set_ptr(inNames, C.int(i), unsafe.Pointer(cs))
		C.eo_set_int(inRanks, C.int(i), C.int(len(in.Shape)))
		for d, dim := range in.Shape {
			C.eo_set_i64(shapes, C.int(off+d), C.int64_t(dim))
		}
		off += len(in.Shape)
		if in.F32 != nil {
			C.eo_set_int(inTypes, C.int(i), 0)
			var p unsafe.Pointer
			if len(in.F32) > 0 {
				pinner.Pin(&in.F32[0])
				p = unsafe.Pointer(&in.F32[0])
			}
			C.eo_set_ptr(inDatas, C.int(i), p)
		} else {
			C.eo_set_int(inTypes, C.int(i), 1)
			var p unsafe.Pointer
			if len(in.I64) > 0 {
				pinner.Pin(&in.I64[0])
				p = unsafe.Pointer(&in.I64[0])
			}
			C.eo_set_ptr(inDatas, C.int(i), p)
		}
	}
	for i, name := range outputNames {
		cs := C.CString(name)
		cstrings = append(cstrings, cs)
		C.eo_set_ptr(outNames, C.int(i), unsafe.Pointer(cs))
	}
	var cerr *C.char
	rc := C.eo_session_run(s.sess, C.int(nIn), (**C.char)(unsafe.Pointer(inNames)),
		inTypes, inDatas, shapes, inRanks, C.int(nOut),
		(**C.char)(unsafe.Pointer(outNames)), outs, &cerr)
	if rc != 0 {
		return nil, fmt.Errorf("ort run %s: %s", s.Model, takeCErr(cerr))
	}
	result := make([]ORTTensor, nOut)
	for i := 0; i < nOut; i++ {
		rank := int(C.eo_out_rank(outs, C.int(i)))
		shape := make([]int64, rank)
		for d := 0; d < rank; d++ {
			shape[d] = int64(C.eo_out_dim(outs, C.int(i), C.int(d)))
		}
		count := int(C.eo_out_count(outs, C.int(i)))
		t := ORTTensor{Name: outputNames[i], Shape: shape}
		data := C.eo_out_data(outs, C.int(i))
		if C.eo_out_type(outs, C.int(i)) == 0 {
			t.F32 = append([]float32(nil), unsafe.Slice((*float32)(data), count)...)
		} else {
			t.I64 = append([]int64(nil), unsafe.Slice((*int64)(data), count)...)
		}
		result[i] = t
	}
	return result, nil
}
