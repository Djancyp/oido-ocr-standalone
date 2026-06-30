package main

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"regexp"
	"strconv"
	"strings"
	"time"
	"unicode"

	"github.com/ardanlabs/kronk/sdk/kronk"
	"github.com/ardanlabs/kronk/sdk/kronk/model"
)

// defaultPrompt is used when the request carries an image/PDF but no text prompt.
const defaultPrompt = "document parsing."

// pageSeparator delimits per-page output for multi-page PDFs.
const pageSeparator = "\n\n--- Page %d ---\n\n"

type ocrHandler struct {
	krn     *kronk.Kronk
	pdfOK   bool
	timeout time.Duration
}

// --- OpenAI-compatible request shapes -------------------------------------

type chatRequest struct {
	Stream      bool          `json:"stream"`
	Messages    []chatMessage `json:"messages"`
	MaxTokens   *int          `json:"max_tokens"`
	Temperature *float64      `json:"temperature"`
}

type chatMessage struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"` // string OR []contentPart
}

type contentPart struct {
	Type     string `json:"type"`
	Text     string `json:"text"`
	ImageURL *struct {
		URL string `json:"url"`
	} `json:"image_url"`
}

// page is one rasterized image to OCR (an image input, or one PDF page).
type page struct {
	data   []byte
	format string // "png", "jpg", ...
}

func (h *ocrHandler) chatCompletions(w http.ResponseWriter, r *http.Request) {
	start := time.Now()
	logf("chat: %s %s remote=%s content-length=%d content-type=%q", r.Method, r.URL.Path, r.RemoteAddr, r.ContentLength, r.Header.Get("Content-Type"))

	body, err := io.ReadAll(io.LimitReader(r.Body, 100<<20)) // 100 MiB cap
	if err != nil {
		logf("chat: read body failed: %v", err)
		writeErr(w, http.StatusBadRequest, "read body: "+err.Error())
		return
	}
	logf("chat: read %d bytes", len(body))

	// rawD is the original request as a kronk document, used to preserve params
	// (max_tokens, temperature, ...) and for text-only passthrough.
	var rawD model.D
	if err := json.Unmarshal(body, &rawD); err != nil {
		writeErr(w, http.StatusBadRequest, "invalid JSON: "+err.Error())
		return
	}

	var req chatRequest
	if err := json.Unmarshal(body, &req); err != nil {
		writeErr(w, http.StatusBadRequest, "invalid request: "+err.Error())
		return
	}
	if len(req.Messages) == 0 {
		writeErr(w, http.StatusBadRequest, "messages is required")
		return
	}

	prompt, media, err := extractMedia(req)
	if err != nil {
		logf("chat: extractMedia failed: %v", err)
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	logf("chat: messages=%d prompt_len=%d media=%d stream=%v", len(req.Messages), len(prompt), len(media), req.Stream)

	ctx, cancel := context.WithTimeout(r.Context(), h.timeout)
	defer cancel()

	pages, err := h.mediaToPages(ctx, media)
	if err != nil {
		logf("chat: mediaToPages failed: %v", err)
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	logf("chat: %d page(s) to OCR", len(pages))

	if prompt == "" {
		prompt = defaultPrompt
	}

	// No media: plain text chat. Forward untouched to kronk, which writes the
	// full OpenAI JSON/SSE response itself.
	if len(pages) == 0 {
		if _, err := h.krn.ChatStreamingHTTP(ctx, w, rawD); err != nil {
			logf("text passthrough: %v", err)
		}
		logf("chat: text passthrough done in %s", time.Since(start))
		return
	}
	h.respond(ctx, w, rawD, prompt, pages, req.Stream)
	logf("chat: done pages=%d stream=%v in %s", len(pages), req.Stream, time.Since(start))
}

// ocrFiles is the multipart/form-data endpoint: clients upload raw image/PDF
// files in a "file" field (repeatable) instead of base64 data: URLs in JSON.
// Optional form fields: prompt, stream ("true"), max_tokens, temperature.
func (h *ocrHandler) ocrFiles(w http.ResponseWriter, r *http.Request) {
	start := time.Now()
	logf("ocr: %s %s remote=%s content-length=%d content-type=%q", r.Method, r.URL.Path, r.RemoteAddr, r.ContentLength, r.Header.Get("Content-Type"))

	prompt, media, params, stream, err := parseFormMedia(r)
	if err != nil {
		logf("ocr: parseFormMedia failed: %v", err)
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	for i, m := range media {
		logf("ocr: file[%d] bytes=%d format=%q isPDF=%v", i, len(m.data), m.format, m.isPDF)
	}
	if len(media) == 0 {
		logf("ocr: no \"file\" field in form")
		writeErr(w, http.StatusBadRequest, "at least one \"file\" field is required")
		return
	}
	logf("ocr: media=%d prompt_len=%d stream=%v", len(media), len(prompt), stream)

	ctx, cancel := context.WithTimeout(r.Context(), h.timeout)
	defer cancel()

	pages, err := h.mediaToPages(ctx, media)
	if err != nil {
		logf("ocr: mediaToPages failed: %v", err)
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	logf("ocr: %d page(s) to OCR", len(pages))

	if prompt == "" {
		prompt = defaultPrompt
	}
	h.respond(ctx, w, params, prompt, pages, stream)
	logf("ocr: done pages=%d stream=%v in %s", len(pages), stream, time.Since(start))
}

// mediaToPages expands collected media into a flat page list, rasterizing PDFs.
func (h *ocrHandler) mediaToPages(ctx context.Context, media []mediaItem) ([]page, error) {
	var pages []page
	for _, m := range media {
		if m.isPDF {
			if !h.pdfOK {
				return nil, errors.New("PDF input requires pdftoppm (poppler-utils) on the server")
			}
			pp, err := renderPDF(ctx, m.data)
			if err != nil {
				return nil, fmt.Errorf("render pdf: %w", err)
			}
			pages = append(pages, pp...)
			continue
		}
		pages = append(pages, page{data: m.data, format: m.format})
	}
	return pages, nil
}

// respond OCRs one or more pages and writes the OpenAI-shaped reply. rawD carries
// inference params (max_tokens, temperature, ...).
func (h *ocrHandler) respond(ctx context.Context, w http.ResponseWriter, rawD model.D, prompt string, pages []page, stream bool) {
	if len(pages) == 1 {
		// Single image/page: rewrite messages and let kronk handle streaming vs
		// non-streaming and the OpenAI response shaping.
		d := ocrDefaults(cloneParams(rawD))
		d["messages"] = model.ImageMessage(prompt, pages[0].data, pages[0].format)
		if stream {
			d["stream"] = true // honor stream for single-page (chat path left this default-off)
		}
		if _, err := h.krn.ChatStreamingHTTP(ctx, w, d); err != nil {
			logf("single page: %v", err)
		}
		return
	}
	// Multi-page: OCR each page and combine.
	h.ocrPages(ctx, w, rawD, prompt, pages, stream)
}

// ocrPages OCRs each page sequentially and writes a combined response. For
// streaming requests each page is emitted as it completes (page-level streaming).
//
// ponytail: pages OCR'd sequentially on the shared model, page-level streaming
// only. Parallelize / token-level stream only if it proves too slow.
func (h *ocrHandler) ocrPages(ctx context.Context, w http.ResponseWriter, rawD model.D, prompt string, pages []page, stream bool) {
	id := fmt.Sprintf("ocr-%d", time.Now().UnixNano())
	modelID := h.krn.ModelInfo().ID

	var flusher http.Flusher
	if stream {
		f, ok := w.(http.Flusher)
		if !ok {
			writeErr(w, http.StatusInternalServerError, "streaming not supported")
			return
		}
		flusher = f
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		w.WriteHeader(http.StatusOK)
	}

	// Per-page deadline = fair share of the remaining request budget, so one slow
	// or degenerate page can't starve the rest. Without this, a few slow early
	// pages exhaust the shared ctx and every later page fails instantly with
	// "context deadline exceeded". Falls back to the shared ctx if no deadline set.
	deadline, hasDeadline := ctx.Deadline()

	var combined strings.Builder
	for i, p := range pages {
		pageStart := time.Now()
		pageCtx := ctx
		var cancel context.CancelFunc
		if hasDeadline {
			share := time.Until(deadline) / time.Duration(len(pages)-i)
			pageCtx, cancel = context.WithTimeout(ctx, share)
		}
		text, err := h.ocrOne(pageCtx, rawD, prompt, p)
		if cancel != nil {
			cancel()
		}
		logf("ocr: page %d/%d chars=%d in %s err=%v", i+1, len(pages), len(text), time.Since(pageStart), err)
		if err != nil {
			msg := fmt.Sprintf("\n[page %d error: %v]\n", i+1, err)
			if stream {
				writeChunk(w, flusher, id, modelID, msg)
				continue
			}
			combined.WriteString(msg)
			continue
		}

		sep := fmt.Sprintf(pageSeparator, i+1)
		if stream {
			writeChunk(w, flusher, id, modelID, sep+text)
			continue
		}
		combined.WriteString(sep)
		combined.WriteString(text)
	}

	if stream {
		writeStop(w, flusher, id, modelID)
		fmt.Fprint(w, "data: [DONE]\n\n")
		flusher.Flush()
		return
	}

	resp := model.ChatResponse{
		ID:      id,
		Object:  model.ObjectChatTextFinal,
		Created: time.Now().Unix(),
		Model:   modelID,
		Choices: []model.Choice{{
			Index:           0,
			Message:         &model.ResponseMessage{Role: model.RoleAssistant, Content: combined.String()},
			FinishReasonPtr: strptr(model.FinishReasonStop),
		}},
	}
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(resp)
}

// ocrOne runs a single non-streaming vision inference on one page.
func (h *ocrHandler) ocrOne(ctx context.Context, rawD model.D, prompt string, p page) (string, error) {
	d := ocrDefaults(cloneParams(rawD))
	d["messages"] = model.ImageMessage(prompt, p.data, p.format)
	resp, err := h.krn.Chat(ctx, d)
	if err != nil {
		return "", err
	}
	if len(resp.Choices) == 0 || resp.Choices[0].Message == nil {
		return "", errors.New("empty model response")
	}
	return sanitizeOCR(resp.Choices[0].Message.Content), nil
}

// ocrDefaults sets sampling params that curb the grounding model's tendency to
// loop/degenerate on sparse pages, unless the caller already set them. Near-greedy
// with a strong repeat penalty, generous token budget for a full page.
func ocrDefaults(d model.D) model.D {
	setDefault(d, "temperature", 0.1)
	setDefault(d, "repeat_penalty", 1.3)
	setDefault(d, "repeat_last_n", 256)
	setDefault(d, "max_tokens", 2048)
	return d
}

func setDefault(d model.D, k string, v any) {
	if _, ok := d[k]; !ok {
		d[k] = v
	}
}

// groundingRe matches the model's layout-grounding wrappers
// ("<|det|>label [x,y,x,y]<|/det|>", "<|ref|>…<|/ref|>") including the bbox
// payload; the real text sits *after* the closing tag and is kept.
var groundingRe = regexp.MustCompile(`(?s)<\|[a-z]+\|>.*?<\|/[a-z]+\|>`)

// strayTokenRe mops up any orphan control tokens left behind.
var strayTokenRe = regexp.MustCompile(`<\|/?[a-z]+\|>`)

// sanitizeOCR turns raw grounding-model output into clean prose for embedding /
// indexing: strips layout markup and bbox coords, and collapses runaway repeated
// lines (the degeneration loops) down to a single occurrence.
func sanitizeOCR(s string) string {
	s = groundingRe.ReplaceAllString(s, "")
	s = strayTokenRe.ReplaceAllString(s, "")
	s = flattenTables(s)   // <table><tr><td>…  ->  pipe-delimited rows
	s = collapseRuns(s, 4) // kill intra-line spirals like "Nutrition■■■■■…"

	lines := strings.Split(s, "\n")
	out := make([]string, 0, len(lines))
	var prev string
	for _, ln := range lines {
		t := strings.TrimSpace(ln)
		if t != "" && t == prev {
			continue // drop consecutive duplicate (loop) lines
		}
		if t != "" {
			prev = t
		}
		out = append(out, strings.TrimRight(ln, " \t"))
	}
	return strings.TrimSpace(strings.Join(out, "\n"))
}

var (
	cellOpenRe = regexp.MustCompile(`<t[dh][^>]*>`)                  // <td colspan="2">, <th>
	rowOpenRe  = regexp.MustCompile(`<tr[^>]*>`)                     // row start -> newline
	tblTagRe   = regexp.MustCompile(`</tr>|</?(table|thead|tbody)[^>]*>`)
	pipePadRe  = regexp.MustCompile(` *\| *`)
)

// flattenTables converts the model's HTML table dump into plain pipe-delimited
// rows — readable text for embedding instead of <table><tr><td> markup. Cell
// data is preserved; only the tags go.
//
// ponytail: regex tag-strip, not a real HTML parser — fine for this model's flat
// (non-nested) table output. Swap in golang.org/x/net/html only if it ever nests.
func flattenTables(s string) string {
	if !strings.Contains(s, "<table") {
		return s
	}
	s = strings.ReplaceAll(s, "</td>", " | ")
	s = strings.ReplaceAll(s, "</th>", " | ")
	s = cellOpenRe.ReplaceAllString(s, "")
	s = rowOpenRe.ReplaceAllString(s, "\n")
	s = tblTagRe.ReplaceAllString(s, "")
	s = pipePadRe.ReplaceAllString(s, " | ")
	lines := strings.Split(s, "\n")
	for i, ln := range lines {
		lines[i] = strings.Trim(strings.TrimSpace(ln), "| ") // drop edge pipes
	}
	return strings.Join(lines, "\n")
}

// collapseRuns caps a run of the same character to max, but only for
// non-alphanumeric runes — so degeneration spirals (■■■…, ●●●…, ===…) get
// trimmed while numbers (1000000) and words stay intact.
func collapseRuns(s string, max int) string {
	var b strings.Builder
	b.Grow(len(s))
	var prev rune
	var run int
	for _, r := range s {
		if r == prev {
			run++
		} else {
			prev, run = r, 1
		}
		if run > max && !unicode.IsLetter(r) && !unicode.IsDigit(r) {
			continue
		}
		b.WriteRune(r)
	}
	return b.String()
}

// --- request parsing (pure, unit-tested) ----------------------------------

type mediaItem struct {
	data   []byte
	format string // image subtype, e.g. "png"; empty for PDF
	isPDF  bool
}

// extractMedia walks the messages, concatenating text and collecting any
// embedded images/PDFs from OpenAI-style content parts.
func extractMedia(req chatRequest) (prompt string, media []mediaItem, err error) {
	var b strings.Builder
	addText := func(s string) {
		if s == "" {
			return
		}
		if b.Len() > 0 {
			b.WriteString("\n")
		}
		b.WriteString(s)
	}

	for _, msg := range req.Messages {
		// content may be a bare string.
		var s string
		if json.Unmarshal(msg.Content, &s) == nil {
			addText(s)
			continue
		}
		// otherwise an array of parts.
		var parts []contentPart
		if err := json.Unmarshal(msg.Content, &parts); err != nil {
			return "", nil, fmt.Errorf("message content: must be string or array of parts")
		}
		for _, part := range parts {
			switch part.Type {
			case "text":
				addText(part.Text)
			case "image_url":
				if part.ImageURL == nil {
					continue
				}
				mime, data, err := parseDataURL(part.ImageURL.URL)
				if err != nil {
					return "", nil, err
				}
				m := mediaItem{data: data}
				switch {
				case mime == "application/pdf" || bytes.HasPrefix(data, []byte("%PDF")):
					m.isPDF = true
				case strings.HasPrefix(mime, "image/"):
					m.format = strings.TrimPrefix(mime, "image/")
				default:
					return "", nil, fmt.Errorf("unsupported media type %q", mime)
				}
				media = append(media, m)
			}
		}
	}
	return b.String(), media, nil
}

// parseFormMedia parses a multipart/form-data request: "file" fields (repeatable)
// carry raw image/PDF bytes; optional fields prompt, stream, max_tokens,
// temperature configure the run. Media type is sniffed from content (form
// uploads often arrive as application/octet-stream).
func parseFormMedia(r *http.Request) (prompt string, media []mediaItem, params model.D, stream bool, err error) {
	if err = r.ParseMultipartForm(100 << 20); err != nil { // 100 MiB in-memory/spill cap
		return "", nil, nil, false, fmt.Errorf("parse multipart form: %w", err)
	}
	prompt = r.FormValue("prompt")
	stream = r.FormValue("stream") == "true"

	params = model.D{}
	if v := r.FormValue("max_tokens"); v != "" {
		n, e := strconv.Atoi(v)
		if e != nil {
			return "", nil, nil, false, fmt.Errorf("max_tokens: %w", e)
		}
		params["max_tokens"] = n
	}
	if v := r.FormValue("temperature"); v != "" {
		f, e := strconv.ParseFloat(v, 64)
		if e != nil {
			return "", nil, nil, false, fmt.Errorf("temperature: %w", e)
		}
		params["temperature"] = f
	}

	for _, fh := range r.MultipartForm.File["file"] {
		f, e := fh.Open()
		if e != nil {
			return "", nil, nil, false, fmt.Errorf("open %s: %w", fh.Filename, e)
		}
		data, e := io.ReadAll(io.LimitReader(f, 100<<20))
		f.Close()
		if e != nil {
			return "", nil, nil, false, fmt.Errorf("read %s: %w", fh.Filename, e)
		}
		mime := http.DetectContentType(data) // sniff; ignores often-bogus form header
		m := mediaItem{data: data}
		switch {
		case mime == "application/pdf" || bytes.HasPrefix(data, []byte("%PDF")):
			m.isPDF = true
		case strings.HasPrefix(mime, "image/"):
			m.format = strings.TrimPrefix(mime, "image/")
		default:
			return "", nil, nil, false, fmt.Errorf("unsupported file %q: detected %s", fh.Filename, mime)
		}
		media = append(media, m)
	}
	return prompt, media, params, stream, nil
}

// parseDataURL decodes a "data:<mime>;base64,<payload>" URL into its mime type
// and raw bytes. Only data: URLs are supported (no remote fetch).
func parseDataURL(u string) (mime string, data []byte, err error) {
	if !strings.HasPrefix(u, "data:") {
		return "", nil, errors.New("image_url must be a data: URL (base64); remote URLs not supported")
	}
	rest := u[len("data:"):]
	i := strings.IndexByte(rest, ',')
	if i < 0 {
		return "", nil, errors.New("malformed data URL: missing comma")
	}
	meta, payload := rest[:i], rest[i+1:]
	mime = meta
	if strings.HasSuffix(meta, ";base64") {
		mime = strings.TrimSuffix(meta, ";base64")
		data, err = base64.StdEncoding.DecodeString(strings.TrimSpace(payload))
		if err != nil {
			return "", nil, fmt.Errorf("base64 decode: %w", err)
		}
	} else {
		data = []byte(payload)
	}
	// mime may carry params after ';' (e.g. charset); keep only the type/subtype.
	if j := strings.IndexByte(mime, ';'); j >= 0 {
		mime = mime[:j]
	}
	return strings.TrimSpace(mime), data, nil
}

// --- helpers --------------------------------------------------------------

// cloneParams copies a request document but drops "messages" and "stream" so the
// caller can set its own; inference params (max_tokens, temperature, ...) survive.
func cloneParams(src model.D) model.D {
	d := make(model.D, len(src))
	for k, v := range src {
		if k == "messages" || k == "stream" {
			continue
		}
		d[k] = v
	}
	return d
}

func writeChunk(w http.ResponseWriter, f http.Flusher, id, modelID, content string) {
	resp := model.ChatResponse{
		ID: id, Object: model.ObjectChatText, Created: time.Now().Unix(), Model: modelID,
		Choices: []model.Choice{{Index: 0, Delta: &model.ResponseMessage{Content: content}}},
	}
	b, _ := json.Marshal(resp)
	fmt.Fprintf(w, "data: %s\n\n", b)
	f.Flush()
}

func writeStop(w http.ResponseWriter, f http.Flusher, id, modelID string) {
	resp := model.ChatResponse{
		ID: id, Object: model.ObjectChatText, Created: time.Now().Unix(), Model: modelID,
		Choices: []model.Choice{{Index: 0, Delta: &model.ResponseMessage{}, FinishReasonPtr: strptr(model.FinishReasonStop)}},
	}
	b, _ := json.Marshal(resp)
	fmt.Fprintf(w, "data: %s\n\n", b)
	f.Flush()
}

func writeErr(w http.ResponseWriter, code int, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	json.NewEncoder(w).Encode(map[string]any{
		"error": map[string]any{"message": msg, "type": "invalid_request_error"},
	})
}

func strptr(s string) *string { return &s }

func logf(format string, args ...any) {
	fmt.Printf("ocr: "+format+"\n", args...)
}
