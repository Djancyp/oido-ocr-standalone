package main

import (
	"bytes"
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
)

// maxPDFPages caps how many pages of a PDF are rasterized.
//
// ponytail: 50-page cap to bound work; raise via a flag if real docs need more.
const maxPDFPages = 50

// pdfDPI is the rasterization resolution. Lower = faster vision prefill (image
// tokens scale with pixels), at the cost of small-text accuracy. Override with
// OCR_DPI to A/B speed vs quality without a rebuild.
//
// ponytail: 150 is the speed/quality sweet spot for most docs; bump OCR_DPI=200
// if dense small text comes out wrong.
var pdfDPI = envInt("OCR_DPI", 150)

func envInt(key string, def int) int {
	if v := os.Getenv(key); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			return n
		}
	}
	return def
}

// renderPDF rasterizes a PDF (passed as bytes) into PNG page images using the
// pdftoppm CLI from poppler-utils. Pages are returned in document order.
//
// ponytail: shell out to pdftoppm — no CGO and no Go PDF-rendering dependency.
func renderPDF(ctx context.Context, pdf []byte) ([]page, error) {
	dir, err := os.MkdirTemp("", "ocrpdf-*")
	if err != nil {
		return nil, fmt.Errorf("temp dir: %w", err)
	}
	defer os.RemoveAll(dir)

	prefix := filepath.Join(dir, "p")
	// -png output, 200 DPI, read from stdin (-), cap pages with -l.
	cmd := exec.CommandContext(ctx, "pdftoppm", "-png", "-r", fmt.Sprint(pdfDPI), "-l", fmt.Sprint(maxPDFPages), "-", prefix)
	cmd.Stdin = bytes.NewReader(pdf)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return nil, fmt.Errorf("pdftoppm: %w: %s", err, stderr.String())
	}

	// pdftoppm zero-pads page numbers to a fixed width within a run, so lexical
	// sort yields document order.
	files, err := filepath.Glob(prefix + "-*.png")
	if err != nil {
		return nil, fmt.Errorf("glob pages: %w", err)
	}
	if len(files) == 0 {
		return nil, fmt.Errorf("no pages produced (is this a valid PDF?)")
	}
	sort.Strings(files)

	pages := make([]page, 0, len(files))
	for _, f := range files {
		data, err := os.ReadFile(f)
		if err != nil {
			return nil, fmt.Errorf("read page %s: %w", filepath.Base(f), err)
		}
		pages = append(pages, page{data: data, format: "png"})
	}
	return pages, nil
}
