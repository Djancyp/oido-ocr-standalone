package main

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"mime/multipart"
	"net/http/httptest"
	"os/exec"
	"strings"
	"testing"
)

func mustB64(b []byte) string { return base64.StdEncoding.EncodeToString(b) }

func TestExtractMedia(t *testing.T) {
	pngBytes := []byte{0x89, 'P', 'N', 'G'}
	pdfBytes := []byte("%PDF-1.4 fake")

	tests := []struct {
		name       string
		body       string
		wantPrompt string
		wantImgs   int // image media items
		wantPDFs   int
		wantErr    bool
	}{
		{
			name:       "string content",
			body:       `{"messages":[{"role":"user","content":"hello"}]}`,
			wantPrompt: "hello",
		},
		{
			name:       "text + image part",
			body:       `{"messages":[{"role":"user","content":[{"type":"text","text":"read this"},{"type":"image_url","image_url":{"url":"data:image/png;base64,` + mustB64(pngBytes) + `"}}]}]}`,
			wantPrompt: "read this",
			wantImgs:   1,
		},
		{
			name:     "pdf via mime",
			body:     `{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:application/pdf;base64,` + mustB64(pdfBytes) + `"}}]}]}`,
			wantPDFs: 1,
		},
		{
			name:     "pdf via magic bytes (octet-stream)",
			body:     `{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:application/octet-stream;base64,` + mustB64(pdfBytes) + `"}}]}]}`,
			wantPDFs: 1,
		},
		{
			name:    "remote url rejected",
			body:    `{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://x/y.png"}}]}]}`,
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var req chatRequest
			if err := json.Unmarshal([]byte(tc.body), &req); err != nil {
				t.Fatalf("unmarshal body: %v", err)
			}
			prompt, media, err := extractMedia(req)
			if tc.wantErr {
				if err == nil {
					t.Fatal("expected error, got nil")
				}
				return
			}
			if err != nil {
				t.Fatalf("extractMedia: %v", err)
			}
			if prompt != tc.wantPrompt {
				t.Errorf("prompt = %q, want %q", prompt, tc.wantPrompt)
			}
			var imgs, pdfs int
			for _, m := range media {
				if m.isPDF {
					pdfs++
				} else {
					imgs++
				}
			}
			if imgs != tc.wantImgs {
				t.Errorf("images = %d, want %d", imgs, tc.wantImgs)
			}
			if pdfs != tc.wantPDFs {
				t.Errorf("pdfs = %d, want %d", pdfs, tc.wantPDFs)
			}
		})
	}
}

func TestParseFormMedia(t *testing.T) {
	// Valid 1x1 PNG (real header so http.DetectContentType returns image/png).
	png := []byte{0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a}
	pdf := []byte("%PDF-1.4 fake")

	var buf bytes.Buffer
	mw := multipart.NewWriter(&buf)
	mw.WriteField("prompt", "read it")
	mw.WriteField("stream", "true")
	mw.WriteField("max_tokens", "256")
	fw, _ := mw.CreateFormFile("file", "a.png")
	fw.Write(png)
	fw, _ = mw.CreateFormFile("file", "b.pdf")
	fw.Write(pdf)
	mw.Close()

	r := httptest.NewRequest("POST", "/v1/ocr", &buf)
	r.Header.Set("Content-Type", mw.FormDataContentType())

	prompt, media, params, stream, err := parseFormMedia(r)
	if err != nil {
		t.Fatalf("parseFormMedia: %v", err)
	}
	if prompt != "read it" {
		t.Errorf("prompt = %q, want %q", prompt, "read it")
	}
	if !stream {
		t.Error("stream = false, want true")
	}
	if params["max_tokens"] != 256 {
		t.Errorf("max_tokens = %v, want 256", params["max_tokens"])
	}
	if len(media) != 2 {
		t.Fatalf("media = %d, want 2", len(media))
	}
	if media[0].isPDF || media[0].format != "png" {
		t.Errorf("file 0 = %+v, want image png", media[0])
	}
	if !media[1].isPDF {
		t.Errorf("file 1 = %+v, want pdf", media[1])
	}

	// No file field -> empty media, no error (handler turns this into 400).
	var buf2 bytes.Buffer
	mw2 := multipart.NewWriter(&buf2)
	mw2.WriteField("prompt", "x")
	mw2.Close()
	r2 := httptest.NewRequest("POST", "/v1/ocr", &buf2)
	r2.Header.Set("Content-Type", mw2.FormDataContentType())
	if _, media, _, _, err := parseFormMedia(r2); err != nil || len(media) != 0 {
		t.Errorf("no-file: media=%d err=%v, want 0 nil", len(media), err)
	}
}

func TestSanitizeOCR(t *testing.T) {
	in := "<|det|>title [94, 84, 341, 110]<|/det|>Olido Studio\n" +
		"<|ref|>x [0,0,1,1]<|/ref|>● HİZMETLER\n" +
		"extract text\nextract text\nextract text\nextract text\n" +
		"real line<|stray|>"
	got := sanitizeOCR(in)
	want := "Olido Studio\n● HİZMETLER\nextract text\nreal line"
	if got != want {
		t.Errorf("sanitizeOCR:\n got %q\nwant %q", got, want)
	}
}

func TestFlattenTables(t *testing.T) {
	in := `Caption.<table><tr><td rowspan="2">Model</td><td>English</td></tr>` +
		`<tr><td>Dolphin [11]</td><td>0.356</td></tr></table>`
	want := "Caption.\nModel | English\nDolphin [11] | 0.356"
	if got := flattenTables(in); got != want {
		t.Errorf("flattenTables:\n got %q\nwant %q", got, want)
	}
	if got := flattenTables("no tables here"); got != "no tables here" {
		t.Errorf("passthrough: got %q", got)
	}
}

func TestCollapseRuns(t *testing.T) {
	// Spiral of non-alphanumerics collapses; numbers/letters survive untouched.
	if got := collapseRuns("Nutrition"+strings.Repeat("■", 200), 4); got != "Nutrition■■■■" {
		t.Errorf("spiral: got %q", got)
	}
	if got := collapseRuns("balance 1000000 zzz", 4); got != "balance 1000000 zzz" {
		t.Errorf("alnum should survive: got %q", got)
	}
}

func TestParseDataURL(t *testing.T) {
	raw := []byte("hello-bytes")
	mime, data, err := parseDataURL("data:image/jpeg;base64," + mustB64(raw))
	if err != nil {
		t.Fatalf("parseDataURL: %v", err)
	}
	if mime != "image/jpeg" {
		t.Errorf("mime = %q, want image/jpeg", mime)
	}
	if string(data) != string(raw) {
		t.Errorf("data = %q, want %q", data, raw)
	}

	if _, _, err := parseDataURL("ftp://nope"); err == nil {
		t.Error("expected error for non-data URL")
	}
}

// TestRenderPDF exercises pdftoppm end-to-end when available. Skipped otherwise.
func TestRenderPDF(t *testing.T) {
	if _, err := exec.LookPath("pdftoppm"); err != nil {
		t.Skip("pdftoppm not installed")
	}
	// Minimal valid one-page PDF.
	pdf := []byte("%PDF-1.1\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n" +
		"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n" +
		"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 100 100]>>endobj\n" +
		"trailer<</Root 1 0 R>>\n%%EOF")
	pages, err := renderPDF(context.Background(), pdf)
	if err != nil {
		t.Fatalf("renderPDF: %v", err)
	}
	if len(pages) != 1 {
		t.Fatalf("pages = %d, want 1", len(pages))
	}
	if pages[0].format != "png" || len(pages[0].data) == 0 {
		t.Errorf("bad page output: format=%q len=%d", pages[0].format, len(pages[0].data))
	}
}
