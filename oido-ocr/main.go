// Command ocr-test is a small OpenAI-compatible HTTP server that performs OCR /
// vision over images and PDFs using a local GGUF vision model via ardanlabs/kronk.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"syscall"
	"time"

	"github.com/ardanlabs/kronk/sdk/kronk"
	"github.com/ardanlabs/kronk/sdk/kronk/model"
	"github.com/ardanlabs/kronk/sdk/tools/defaults"
	"github.com/ardanlabs/kronk/sdk/tools/libs"
	"github.com/ardanlabs/kronk/sdk/tools/models"
)

// defaultModel is a vision model in kronk's catalog; its mmproj is discovered
// automatically (leave -proj empty). Override with -model / KRONK_MODEL.
//
// Note: DeepSeek-OCR-2 crashes the bundled llama.cpp (mtmd GGML_ASSERT on its
// custom image tiling), so it is not the default. To use a non-catalog vision
// model, pass both -model <gguf-url> and -proj <mmproj-url>.
const (
	defaultModel = "https://huggingface.co/sahilchachra/Unlimited-OCR-GGUF/resolve/main/Unlimited-OCR-BF16.gguf"
	defaultProj  = ""
)

func main() {
	if err := run(); err != nil {
		log.Fatalf("ERROR: %v", err)
	}
}

func run() error {
	addr := flag.String("addr", env("ADDR", ":8080"), "listen address")
	modelSrc := flag.String("model", env("KRONK_MODEL", defaultModel), "model source: HuggingFace id or direct .gguf URL")
	projSrc := flag.String("proj", env("KRONK_PROJ", defaultProj), "mmproj URL (required for vision models not in kronk's catalog)")
	reqTimeout := flag.Duration("timeout", envDuration("OCR_TIMEOUT", 30*time.Minute), "per-request inference timeout (covers all pages of a multi-page PDF on CPU)")
	flag.Parse()

	// pdftoppm (poppler) is needed for PDF input only; image OCR works without it.
	pdfOK := true
	if _, err := exec.LookPath("pdftoppm"); err != nil {
		pdfOK = false
		log.Printf("WARNING: pdftoppm not found on PATH; PDF input disabled (install poppler-utils). image OCR still works")
	}

	krn, err := loadModel(*modelSrc, *projSrc)
	if err != nil {
		return fmt.Errorf("load model: %w", err)
	}
	defer func() {
		log.Println("unloading model")
		if err := krn.Unload(context.Background()); err != nil {
			log.Printf("unload: %v", err)
		}
	}()

	srv := &http.Server{
		Addr:    *addr,
		Handler: routes(krn, pdfOK, *reqTimeout),
	}

	// Graceful shutdown on SIGINT/SIGTERM.
	errCh := make(chan error, 1)
	go func() {
		log.Printf("listening on %s", *addr)
		if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			errCh <- err
		}
	}()

	stop := make(chan os.Signal, 1)
	signal.Notify(stop, syscall.SIGINT, syscall.SIGTERM)

	select {
	case err := <-errCh:
		return fmt.Errorf("serve: %w", err)
	case <-stop:
		log.Println("shutting down")
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		return srv.Shutdown(ctx)
	}
}

func routes(krn *kronk.Kronk, pdfOK bool, timeout time.Duration) http.Handler {
	mux := http.NewServeMux()
	h := &ocrHandler{krn: krn, pdfOK: pdfOK, timeout: timeout}
	mux.HandleFunc("POST /v1/chat/completions", h.chatCompletions)
	mux.HandleFunc("POST /v1/ocr", h.ocrFiles)
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, _ *http.Request) {
		w.Write([]byte("ok"))
	})
	return mux
}

// loadModel downloads llama.cpp libraries and the model (cached after first run),
// then loads it for vision inference. When proj is set, model+mmproj are fetched
// by explicit URL (DownloadURLs); otherwise src is resolved via kronk's catalog.
func loadModel(src, proj string) (*kronk.Kronk, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Minute)
	defer cancel()

	lib, err := libs.New(libs.WithVersion(defaults.LibVersion("")))
	if err != nil {
		return nil, fmt.Errorf("libs init: %w", err)
	}
	if _, err := lib.Download(ctx, kronk.FmtLogger); err != nil {
		return nil, fmt.Errorf("install llama.cpp: %w", err)
	}

	mdls, err := models.New()
	if err != nil {
		return nil, fmt.Errorf("models init: %w", err)
	}

	var mp models.Path
	switch {
	case proj != "":
		log.Printf("downloading model + mmproj by URL: %s", src)
		mp, err = mdls.DownloadURLs(ctx, kronk.FmtLogger, []string{src}, proj, "")
	default:
		log.Printf("resolving model: %s", src)
		mp, err = mdls.Download(ctx, kronk.FmtLogger, src)
	}
	if err != nil {
		return nil, fmt.Errorf("download model: %w", err)
	}

	if err := kronk.Init(); err != nil {
		return nil, fmt.Errorf("kronk init: %w", err)
	}

	krn, err := kronk.New(
		model.WithModelFiles(mp.ModelFiles),
		model.WithProjFile(mp.ProjFile), // required for vision
		model.WithAutoTune(true),
	)
	if err != nil {
		return nil, fmt.Errorf("create inference model: %w", err)
	}
	log.Printf("model ready: %s", krn.ModelInfo().ID)
	return krn, nil
}

func env(key, def string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return def
}

// envDuration reads a Go duration (e.g. "30m", "90s") from env, falling back to def.
func envDuration(key string, def time.Duration) time.Duration {
	if v := os.Getenv(key); v != "" {
		if d, err := time.ParseDuration(v); err == nil {
			return d
		}
		log.Printf("WARNING: invalid %s=%q, using %s", key, v, def)
	}
	return def
}
