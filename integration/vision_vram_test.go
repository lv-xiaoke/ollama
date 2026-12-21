//go:build integration

package integration

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"strconv"
	"sync/atomic"
	"testing"

	"github.com/ollama/ollama/format"
)

func TestVisionPreloadEligibility(t *testing.T) {
	for name, run := range map[string]func(*testing.T, string){
		"text":     runVisionTextModel,
		"document": runVisionOCRDocument,
	} {
		for _, tc := range []struct {
			name              string
			requested, listed string
			sizeGiB, limitGiB int64
			missing, wantSkip bool
		}{
			{"oversized", "fixture:27b", "fixture:27b", 18, 8, false, true},
			{"pull-latest", "fixture", "fixture:latest", 18, 8, true, true},
			{"capable", "fixture:27b", "fixture:27b", 18, 24, false, false},
			{"unset", "fixture:27b", "fixture:27b", 18, 0, false, false},
			{"at-threshold", "fixture", "fixture:latest", 12, 9, false, false},
			{"other-tag", "fixture", "fixture:large", 18, 8, false, false},
		} {
			t.Run(name+"/"+tc.name, func(t *testing.T) {
				limit := ""
				if tc.limitGiB > 0 {
					limit = strconv.FormatInt(tc.limitGiB*format.GibiByte, 10)
				}
				t.Setenv("OLLAMA_MAX_VRAM", limit)
				t.Setenv("OLLAMA_TEST_EXISTING", "1")
				var present, listed, generated, chatted atomic.Bool
				present.Store(!tc.missing)
				server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					switch r.URL.Path {
					case "/api/ps":
						if !generated.Load() {
							fmt.Fprintln(w, `{"models":[]}`)
							return
						}
						fmt.Fprintf(w, `{"models":[{"name":%q,"size":100,"size_vram":90}]}`, tc.requested)
					case "/api/show":
						if !present.Load() {
							http.Error(w, `{"error":"missing"}`, http.StatusNotFound)
							return
						}
						fmt.Fprintln(w, `{"capabilities":["vision"]}`)
					case "/api/pull":
						present.Store(true)
						fmt.Fprintln(w, `{"status":"success"}`)
					case "/api/tags":
						listed.Store(true)
						if !present.Load() {
							t.Error("checked model size before pull")
						}
						fmt.Fprintf(w, `{"models":[{"name":%q,"size":%d}]}`, tc.listed, tc.sizeGiB*format.GibiByte)
					case "/api/generate":
						generated.Store(true)
						fmt.Fprintln(w, `{"done":true}`)
					case "/api/chat":
						chatted.Store(true)
						fmt.Fprintf(w, `{"done":true,"message":{"content":"the ollamas %s"}}`, visionOCRReference)
					default:
						t.Errorf("unexpected request %s", r.URL.Path)
						http.NotFound(w, r)
					}
				}))
				defer server.Close()
				t.Setenv("OLLAMA_HOST", server.URL)
				var skipped bool
				t.Run("run", func(t *testing.T) {
					defer func() { skipped = t.Skipped() }()
					run(t, tc.requested)
				})
				if listed.Load() != (tc.limitGiB > 0) {
					t.Errorf("model list requested=%v with VRAM limit %q", listed.Load(), limit)
				}
				wantRun := !tc.wantSkip
				if skipped != tc.wantSkip || generated.Load() != wantRun || chatted.Load() != wantRun {
					t.Errorf("skipped=%v generated=%v chatted=%v, want skip=%v", skipped, generated.Load(), chatted.Load(), tc.wantSkip)
				}
			})
		}
	}
}
