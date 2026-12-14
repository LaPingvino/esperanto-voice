//go:build cgo

package main

/*
#cgo LDFLAGS: -ldl
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>

// Minimal libespeak-ng bridge (the library Piper's espeakbridge wraps),
// dlopen'd like libonnxruntime: no link-time dependency, no headers.
// Only three entry points are needed for phonemization:
//   int espeak_Initialize(int output, int buflength, const char* path, int options)
//   int espeak_SetVoiceByName(const char* name)
//   const char* espeak_TextToPhonemes(const void** textptr, int textmode, int phonememode)
// textmode: espeakCHARS_UTF8=1. phonememode: espeakPHONEMES_IPA=0x02
// (IPA, no tie-bar separator — tʃ comes back as two codepoints,
// exactly the bridge phoneme stream Piper encodes).
typedef int (*eo_espeak_init_fn)(int, int, const char*, int);
typedef int (*eo_espeak_voice_fn)(const char*);
typedef const char* (*eo_espeak_phonemes_fn)(const void**, int, int);

typedef struct {
  void* handle;
  eo_espeak_voice_fn set_voice;
  eo_espeak_phonemes_fn text_to_phonemes;
} eo_espeak;

static char* eo_espeak_strdup(const char* s) {
  size_t n = strlen(s) + 1;
  char* p = (char*)malloc(n);
  if (p) memcpy(p, s, n);
  return p;
}

static eo_espeak* eo_espeak_open(const char* libpath, const char* datapath, char** err) {
  *err = NULL;
  void* handle = dlopen(libpath, RTLD_NOW | RTLD_LOCAL);
  if (!handle) {
    // Piper's espeakbridge.so is a Python extension: its PyExc_*
    // symbols need libpython loaded RTLD_GLOBAL first.
    const char* pylibs[] = {"libpython3.13.so.1.0", "libpython3.12.so.1.0",
                            "libpython3.11.so.1.0", "libpython3.10.so.1.0", NULL};
    for (int i = 0; pylibs[i] && !handle; i++) {
      if (dlopen(pylibs[i], RTLD_NOW | RTLD_GLOBAL))
        handle = dlopen(libpath, RTLD_NOW | RTLD_LOCAL);
    }
  }
  if (!handle) { *err = eo_espeak_strdup(dlerror()); return NULL; }
  eo_espeak_init_fn init = (eo_espeak_init_fn)dlsym(handle, "espeak_Initialize");
  eo_espeak_voice_fn voice = (eo_espeak_voice_fn)dlsym(handle, "espeak_SetVoiceByName");
  eo_espeak_phonemes_fn phon = (eo_espeak_phonemes_fn)dlsym(handle, "espeak_TextToPhonemes");
  if (!init || !voice || !phon) {
    *err = eo_espeak_strdup("libespeak-ng missing espeak_Initialize/SetVoiceByName/TextToPhonemes");
    dlclose(handle);
    return NULL;
  }
  // AUDIO_OUTPUT_SYNCHRONOUS=2: no audio device, phonemes only.
  // espeak_Initialize is process-global and returns the sample rate
  // (22050) or -1 on failure; calling it again is a no-op re-init.
  int sr = init(2, 0, datapath, 0);
  if (sr < 0) {
    *err = eo_espeak_strdup("espeak_Initialize failed (espeak-ng-data not found?)");
    dlclose(handle);
    return NULL;
  }
  eo_espeak* e = (eo_espeak*)calloc(1, sizeof(eo_espeak));
  e->handle = handle;
  e->set_voice = voice;
  e->text_to_phonemes = phon;
  return e;
}

// Phonemize one clause (no clause punctuation — the caller splits and
// reinserts it, bridge-style). Returns malloc'd IPA or NULL+err.
// espeak_TextToPhonemes advances *textptr clause by clause; loop until
// it is consumed, joining chunks with a space.
static char* eo_espeak_phonemize(eo_espeak* e, const char* voice, const char* text, char** err) {
  *err = NULL;
  if (e->set_voice(voice) != 0) {
    *err = eo_espeak_strdup("espeak_SetVoiceByName failed");
    return NULL;
  }
  char* buf = eo_espeak_strdup(text);
  const void* ptr = buf;
  char* out = NULL;
  size_t out_len = 0;
  int guard = 0;
  while (ptr && *(const char*)ptr && guard++ < 10000) {
    const char* chunk = e->text_to_phonemes(&ptr, 1, 0x02);
    if (!chunk || !*chunk) continue;
    size_t n = strlen(chunk);
    out = (char*)realloc(out, out_len + n + 2);
    if (out_len > 0) out[out_len++] = ' ';
    memcpy(out + out_len, chunk, n + 1);
    out_len += n;
  }
  free(buf);
  if (!out) out = eo_espeak_strdup("");
  return out;
}
*/
import "C"

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"unsafe"
)

// libespeak-ng bridge: direct library phonemization instead of
// shelling out to the espeak-ng CLI. espeak keeps process-global
// state (current voice), so calls are serialized with a mutex —
// phonemization is microseconds-to-milliseconds, synthesis dominates.

var (
	espeakOnce sync.Once
	espeakLib  *C.eo_espeak
	espeakErr  error
	espeakMu   sync.Mutex
)

// FindEspeakLib locates libespeak-ng: explicit env
// $EOVOICE_ESPEAK_LIB, system library paths, the Piper venv's
// espeakbridge.so (statically linked espeak, exports espeak_*),
// bare soname last. Second return: espeak data dir to pass to
// espeak_Initialize ("" = compiled-in default; the Piper bridge
// needs its bundled espeak-ng-data dir).
func FindEspeakLib() (string, string) {
	if v := os.Getenv("EOVOICE_ESPEAK_LIB"); v != "" {
		return v, os.Getenv("EOVOICE_ESPEAK_DATA")
	}
	patterns := []string{
		"/usr/lib/x86_64-linux-gnu/libespeak-ng.so*",
		"/usr/lib/aarch64-linux-gnu/libespeak-ng.so*",
		"/usr/lib/libespeak-ng.so*",
		"/usr/local/lib/libespeak-ng.so*",
		"/opt/homebrew/lib/libespeak-ng*.dylib",
		"/usr/local/lib/libespeak-ng*.dylib",
	}
	for _, pat := range patterns {
		matches, _ := filepath.Glob(pat)
		sort.Strings(matches)
		for _, m := range matches {
			if st, err := os.Stat(m); err == nil && st.Size() > 100<<10 {
				return m, os.Getenv("EOVOICE_ESPEAK_DATA")
			}
		}
	}
	if home, err := os.UserHomeDir(); err == nil {
		for _, pat := range []string{
			filepath.Join(home, ".venvs", "*", "lib", "python*", "site-packages", "piper_tts", "espeakbridge.so"),
			filepath.Join(home, "esperanto-voice-training", "tts-work", "venv", "lib", "python*", "site-packages", "piper_tts", "espeakbridge.so"),
			filepath.Join(home, ".venvs", "*", "lib", "python*", "site-packages", "piper", "espeakbridge.so"),
		} {
			matches, _ := filepath.Glob(pat)
			sort.Strings(matches)
			for _, m := range matches {
				if st, err := os.Stat(m); err == nil && st.Size() > 100<<10 {
					data := os.Getenv("EOVOICE_ESPEAK_DATA")
					if data == "" {
						data = filepath.Dir(m) // contains espeak-ng-data/
					}
					return m, data
				}
			}
		}
	}
	return "libespeak-ng.so.1", os.Getenv("EOVOICE_ESPEAK_DATA")
}

func openEspeak() (*C.eo_espeak, error) {
	espeakOnce.Do(func() {
		lib, data := FindEspeakLib()
		clib := C.CString(lib)
		defer C.free(unsafe.Pointer(clib))
		var cdata *C.char
		if data != "" {
			cdata = C.CString(data)
			defer C.free(unsafe.Pointer(cdata))
		}
		var cerr *C.char
		e := C.eo_espeak_open(clib, cdata, &cerr)
		if e == nil {
			espeakErr = fmt.Errorf("load libespeak-ng %s: %s", lib, takeCErr(cerr))
			return
		}
		espeakLib = e
	})
	return espeakLib, espeakErr
}

// espeakBridgeClause phonemizes one punctuation-free clause via
// libespeak-ng, returning the raw IPA string.
func espeakBridgeClause(voice, clause string) (string, error) {
	e, err := openEspeak()
	if err != nil {
		return "", err
	}
	espeakMu.Lock()
	defer espeakMu.Unlock()
	cvoice := C.CString(voice)
	defer C.free(unsafe.Pointer(cvoice))
	ctext := C.CString(clause)
	defer C.free(unsafe.Pointer(ctext))
	var cerr *C.char
	out := C.eo_espeak_phonemize(e, cvoice, ctext, &cerr)
	if out == nil {
		return "", fmt.Errorf("espeak bridge voice %q: %s", voice, takeCErr(cerr))
	}
	defer C.free(unsafe.Pointer(out))
	return strings.TrimSpace(C.GoString(out)), nil
}

// EspeakBridgeAvailable reports whether the libespeak-ng bridge loads.
func EspeakBridgeAvailable() bool {
	_, err := openEspeak()
	return err == nil
}
