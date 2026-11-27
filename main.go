
package main

import (
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"strconv"
	"time"

	"github.com/davidbyttow/govips/v2/vips"
)

const (
	maxUploadSize = 20 << 20
	maxPixels     = int64(25_000_000)
	maxOutputPix  = int64(40_000_000)
)

func main() {
	vips.Startup(&vips.Config{
		ConcurrencyLevel: 2,
		MaxCacheMem:      64 << 20,
		MaxCacheSize:     100,
		MaxCacheFiles:    0,
	})
	defer vips.Shutdown()

	mux := http.NewServeMux()

	mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		fmt.Fprintln(w, "ok")
	})

	mux.HandleFunc("/api/enhance", enhanceHandler)

	mux.Handle("/", http.FileServer(http.Dir("./web")))

	port := os.Getenv("PORT")
	if port == "" {
		port = "10000"
	}

	server := &http.Server{
		Addr:              ":" + port,
		Handler:           mux,
		ReadHeaderTimeout: 10 * time.Second,
		ReadTimeout:       30 * time.Second,
		WriteTimeout:      60 * time.Second,
		IdleTimeout:       60 * time.Second,
	}

	log.Printf("VIPS Image Lab listening on :%s", port)

	log.Fatal(server.ListenAndServe())
}

func enhanceHandler(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "POST required", http.StatusMethodNotAllowed)
		return
	}

	start := time.Now()

	r.Body = http.MaxBytesReader(w, r.Body, maxUploadSize+(1<<20))

	file, _, err := r.FormFile("image")
	if err != nil {
		http.Error(w, "Image upload failed or file too large", http.StatusBadRequest)
		return
	}
	defer file.Close()

	data, err := io.ReadAll(io.LimitReader(file, maxUploadSize+1))
	if err != nil || len(data) == 0 || len(data) > maxUploadSize {
		http.Error(w, "Invalid image or upload exceeds 20 MB", http.StatusBadRequest)
		return
	}

	scale := parseFloat(r.FormValue("scale"), 1.0)
	sharpen := parseFloat(r.FormValue("sharpen"), 0.6)

	if scale < 0.5 || scale > 2.0 {
		http.Error(w, "Scale must be between 0.5 and 2.0", http.StatusBadRequest)
		return
	}

	if sharpen < 0 || sharpen > 2.0 {
		http.Error(w, "Sharpen must be between 0 and 2", http.StatusBadRequest)
		return
	}

	img, err := vips.NewImageFromBuffer(data)
	if err != nil {
		http.Error(w, "Unsupported or invalid image", http.StatusBadRequest)
		return
	}
	defer img.Close()

	if err := img.AutoRotate(); err != nil {
		http.Error(w, "Could not rotate image", http.StatusBadRequest)
		return
	}

	width := img.Width()
	height := img.Height()

	if width <= 0 || height <= 0 ||
		int64(width)*int64(height) > maxPixels {
		http.Error(w, "Image dimensions exceed the 25 MP limit", http.StatusBadRequest)
		return
	}

	outputPixels := int64(float64(width) * scale) *
		int64(float64(height) * scale)

	if outputPixels > maxOutputPix {
		http.Error(w, "Output exceeds the 40 MP limit", http.StatusBadRequest)
		return
	}

	// High-quality Lanczos3 resizing.
	if scale != 1.0 {
		if err := img.Resize(scale, vips.KernelLanczos3); err != nil {
			http.Error(w, "Resize failed", http.StatusInternalServerError)
			return
		}
	}

	// Actual LibVIPS sharpening operation.
	if sharpen > 0 {
		if err := img.Sharpen(1.0, sharpen, 3.0); err != nil {
			http.Error(w, "Sharpening failed", http.StatusInternalServerError)
			return
		}
	}

	result, _, err := img.ExportPng(&vips.PngExportParams{
		Compression: 6,
	})

	if err != nil {
		http.Error(w, "Image export failed", http.StatusInternalServerError)
		return
	}

	elapsed := time.Since(start).Milliseconds()

	w.Header().Set("Content-Type", "image/png")
	w.Header().Set("Content-Disposition", "attachment; filename=enhanced.png")
	w.Header().Set("X-Processing-Millis", strconv.FormatInt(elapsed, 10))
	w.Header().Set("X-Image-Width", strconv.Itoa(img.Width()))
	w.Header().Set("X-Image-Height", strconv.Itoa(img.Height()))
	w.Header().Set("Cache-Control", "no-store")

	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(result)
}

func parseFloat(value string, fallback float64) float64 {
	if value == "" {
		return fallback
	}

	result, err := strconv.ParseFloat(value, 64)
	if err != nil {
		return fallback
	}

	return result
}
