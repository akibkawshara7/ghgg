package main

import (
	"bytes"
	"compress/flate"
	"container/list"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"html"
	"io"
	"log"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	cacheTTL          = 7 * 24 * time.Hour // 7 days in RAM
	maxImageSizeBytes = 15 * 1024 * 1024   // 15 MB max per image
	fetchTimeout      = 15 * time.Second
	maxDecodedURLLen  = 8 * 1024 // Safety limit against bad/zip-bomb codes
	maxUpscaledBytes  = 60 * 1024 * 1024
	upscaleTimeout    = 90 * time.Second
	upscalerURL       = "http://127.0.0.1:8091"
)

// Common anime image hosts get compressed down to 1 single byte so codes stay as short as possible.
var urlPrefixes = []string{
	"https://s4.anilist.co/file/anilistcdn/media/anime/",
	"https://s4.anilist.co/file/anilistcdn/",
	"https://artworks.thetvdb.com/banners/",
	"https://image.tmdb.org/t/p/",
	"https://cdn.myanimelist.net/images/",
	"https://media.kitsu.app/",
	"https://",
	"http://",
}

var secretKey = []byte("anikume-img-key-v1")

// ==========================================
// 1. Compact Unlimited-Length URL Codec
// ==========================================

func xorBytes(data, key []byte) []byte {
	out := make([]byte, len(data))
	for i := range data {
		out[i] = data[i] ^ key[i%len(key)]
	}
	return out
}

func encodeURL(rawURL string) (string, error) {
	u, err := url.Parse(rawURL)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return "", errors.New("invalid http/https url")
	}

	prefixIdx := byte(0x7F)
	rest := rawURL
	for i, p := range urlPrefixes {
		if strings.HasPrefix(rawURL, p) {
			prefixIdx = byte(i)
			rest = rawURL[len(p):]
			break
		}
	}

	rawRest := []byte(rest)
	var compressed bytes.Buffer
	w, err := flate.NewWriter(&compressed, flate.BestCompression)
	if err == nil {
		_, _ = w.Write(rawRest)
		_ = w.Close()
	}

	var payload []byte
	if compressed.Len() > 0 && compressed.Len() < len(rawRest) {
		// High bit (0x80) means the remainder is flate-compressed
		payload = make([]byte, 1+compressed.Len())
		payload[0] = prefixIdx | 0x80
		copy(payload[1:], compressed.Bytes())
	} else {
		payload = make([]byte, 1+len(rawRest))
		payload[0] = prefixIdx
		copy(payload[1:], rawRest)
	}

	obfuscated := xorBytes(payload, secretKey)
	return base64.RawURLEncoding.EncodeToString(obfuscated), nil
}

func decodeURL(code string) (string, error) {
	if code == "" {
		return "", errors.New("empty code")
	}

	obfuscated, err := base64.RawURLEncoding.DecodeString(code)
	if err != nil || len(obfuscated) < 2 {
		return "", errors.New("invalid code")
	}

	payload := xorBytes(obfuscated, secretKey)
	header := payload[0]
	isCompressed := (header & 0x80) != 0
	prefixIdx := int(header & 0x7F)
	body := payload[1:]

	var restBytes []byte
	if isCompressed {
		r := flate.NewReader(bytes.NewReader(body))
		defer r.Close()
		restBytes, err = io.ReadAll(io.LimitReader(r, maxDecodedURLLen))
		if err != nil {
			return "", errors.New("failed to decompress code")
		}
	} else {
		if len(body) > maxDecodedURLLen {
			return "", errors.New("decoded url too long")
		}
		restBytes = body
	}

	var fullURL string
	if prefixIdx == 0x7F {
		fullURL = string(restBytes)
	} else if prefixIdx >= 0 && prefixIdx < len(urlPrefixes) {
		fullURL = urlPrefixes[prefixIdx] + string(restBytes)
	} else {
		return "", errors.New("invalid prefix id")
	}

	u, err := url.Parse(fullURL)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return "", errors.New("decoded value is not a valid url")
	}
	return fullURL, nil
}

// ==========================================
// 2. 7-Day In-Memory LRU RAM Cache
// ==========================================

type cachedImage struct {
	key         string
	data        []byte
	contentType string
	etag        string
	expiresAt   time.Time
}

type ramCache struct {
	mu           sync.Mutex
	maxBytes     int64
	currentBytes int64
	items        map[string]*list.Element
	order        *list.List
}

func newRAMCache(maxBytes int64) *ramCache {
	c := &ramCache{
		maxBytes: maxBytes,
		items:    make(map[string]*list.Element),
		order:    list.New(),
	}
	go c.cleanupLoop()
	return c
}

func (c *ramCache) Get(key string) (*cachedImage, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()

	elem, ok := c.items[key]
	if !ok {
		return nil, false
	}

	entry := elem.Value.(*cachedImage)
	if time.Now().After(entry.expiresAt) {
		c.removeElementLocked(elem)
		return nil, false
	}

	c.order.MoveToFront(elem)
	return entry, true
}

func (c *ramCache) Set(key string, data []byte, contentType, etag string) *cachedImage {
	size := int64(len(data))
	entry := &cachedImage{
		key:         key,
		data:        data,
		contentType: contentType,
		etag:        etag,
		expiresAt:   time.Now().Add(cacheTTL),
	}

	if size > c.maxBytes || size > maxUpscaledBytes {
		return entry
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	if existing, ok := c.items[key]; ok {
		c.removeElementLocked(existing)
	}

	for c.currentBytes+size > c.maxBytes && c.order.Len() > 0 {
		oldest := c.order.Back()
		c.removeElementLocked(oldest)
	}

	elem := c.order.PushFront(entry)
	c.items[key] = elem
	c.currentBytes += size
	return entry
}

func (c *ramCache) removeElementLocked(elem *list.Element) {
	if elem == nil {
		return
	}
	entry := elem.Value.(*cachedImage)
	delete(c.items, entry.key)
	c.order.Remove(elem)
	c.currentBytes -= int64(len(entry.data))
}

func (c *ramCache) cleanupLoop() {
	ticker := time.NewTicker(30 * time.Minute)
	defer ticker.Stop()
	for range ticker.C {
		now := time.Now()
		c.mu.Lock()
		for elem := c.order.Back(); elem != nil; {
			prev := elem.Prev()
			entry := elem.Value.(*cachedImage)
			if now.After(entry.expiresAt) {
				c.removeElementLocked(elem)
			}
			elem = prev
		}
		c.mu.Unlock()
	}
}

// ==========================================
// 3. SSRF-Safe Upstream Fetcher + Singleflight
// ==========================================

func isBlockedIP(ip net.IP) bool {
	if ip == nil {
		return true
	}
	return ip.IsLoopback() ||
		ip.IsPrivate() ||
		ip.IsLinkLocalUnicast() ||
		ip.IsLinkLocalMulticast() ||
		ip.IsMulticast() ||
		ip.IsUnspecified()
}

func newSafeHTTPClient() *http.Client {
	dialer := &net.Dialer{
		Timeout:   8 * time.Second,
		KeepAlive: 30 * time.Second,
	}

	transport := &http.Transport{
		MaxIdleConns:        100,
		MaxIdleConnsPerHost: 20,
		IdleConnTimeout:     60 * time.Second,
		DialContext: func(ctx context.Context, network, addr string) (net.Conn, error) {
			host, port, err := net.SplitHostPort(addr)
			if err != nil {
				return nil, err
			}
			ips, err := net.DefaultResolver.LookupIPAddr(ctx, host)
			if err != nil || len(ips) == 0 {
				return nil, errors.New("dns lookup failed")
			}
			for _, ipAddr := range ips {
				if isBlockedIP(ipAddr.IP) {
					return nil, errors.New("blocked private/local host")
				}
			}
			return dialer.DialContext(ctx, network, net.JoinHostPort(ips[0].IP.String(), port))
		},
	}

	return &http.Client{
		Timeout:   fetchTimeout,
		Transport: transport,
		CheckRedirect: func(req *http.Request, via []*http.Request) error {
			if len(via) >= 5 {
				return errors.New("too many redirects")
			}
			if req.URL.Scheme != "http" && req.URL.Scheme != "https" {
				return errors.New("blocked redirect scheme")
			}
			return nil
		},
	}
}

type inflightCall struct {
	done  chan struct{}
	entry *cachedImage
	err   error
}

type imageProxy struct {
	cache      *ramCache
	client     *http.Client
	inflightMu sync.Mutex
	inflight   map[string]*inflightCall
}

func (p *imageProxy) fetchAndCache(ctx context.Context, targetURL string, upscale bool) (*cachedImage, bool, error) {
	cacheKey := targetURL + "|original"
	if upscale {
		cacheKey = targetURL + "|upscale4"
	}
	if cached, ok := p.cache.Get(cacheKey); ok {
		return cached, true, nil
	}

	p.inflightMu.Lock()
	if call, ok := p.inflight[cacheKey]; ok {
		p.inflightMu.Unlock()
		<-call.done
		return call.entry, false, call.err
	}
	call := &inflightCall{done: make(chan struct{})}
	p.inflight[cacheKey] = call
	p.inflightMu.Unlock()

	defer func() {
		p.inflightMu.Lock()
		delete(p.inflight, cacheKey)
		p.inflightMu.Unlock()
		close(call.done)
	}()

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, targetURL, nil)
	if err != nil {
		call.err = err
		return nil, false, err
	}
	req.Header.Set("User-Agent", "Mozilla/5.0 (compatible; ImageProxy/1.0)")
	req.Header.Set("Accept", "image/avif,image/webp,image/apng,image/*,*/*;q=0.8")

	resp, err := p.client.Do(req)
	if err != nil {
		call.err = err
		return nil, false, err
	}
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		call.err = fmt.Errorf("upstream returned %d", resp.StatusCode)
		return nil, false, call.err
	}

	data, err := io.ReadAll(io.LimitReader(resp.Body, maxImageSizeBytes+1))
	if err != nil {
		call.err = err
		return nil, false, err
	}
	if len(data) == 0 {
		call.err = errors.New("empty upstream body")
		return nil, false, call.err
	}
	if int64(len(data)) > maxImageSizeBytes {
		call.err = errors.New("image exceeds max size")
		return nil, false, call.err
	}

	ct := resp.Header.Get("Content-Type")
	if ct == "" || !strings.HasPrefix(strings.ToLower(ct), "image/") {
		detected := http.DetectContentType(data)
		if !strings.HasPrefix(strings.ToLower(detected), "image/") {
			call.err = errors.New("upstream url is not an image")
			return nil, false, call.err
		}
		ct = detected
	}

	if upscale {
		upscaled, upscaleErr := runUpscaler(ctx, data)
		if upscaleErr != nil {
			log.Printf("4x upscaling failed; serving original image: %v", upscaleErr)
		} else {
			data = upscaled.data
			ct = upscaled.contentType
		}
	}

	etag := fmt.Sprintf(`"%x-%d"`, len(data), time.Now().UnixNano())
	entry := p.cache.Set(cacheKey, data, ct, etag)
	call.entry = entry
	return entry, false, nil
}

// ==========================================
// 4. Right-Click-Blocked Tab Viewer Helper
// ==========================================

func wantsHTMLViewer(r *http.Request) bool {
	// ?raw=1 always returns the raw image bytes
	if r.URL.Query().Get("raw") == "1" {
		return false
	}

	// Modern browsers tell us directly if this is a full tab ("document") vs an <img> tag ("image")
	dest := strings.ToLower(strings.TrimSpace(r.Header.Get("Sec-Fetch-Dest")))
	if dest == "document" {
		return true
	}
	if dest != "" {
		return false
	}

	// Fallback for older browsers without Sec-Fetch-Dest
	accept := strings.ToLower(r.Header.Get("Accept"))
	return strings.Contains(accept, "text/html")
}

func serveProtectedViewer(w http.ResponseWriter, code string) {
	rawSrc := html.EscapeString("/img/" + url.PathEscape(code) + ".webp?raw=1")

	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	// Never let Cloudflare cache the HTML viewer as the image
	w.Header().Set("Cache-Control", "no-store, no-cache, must-revalidate, private")
	w.Header().Set("X-Content-Type-Options", "nosniff")

	fmt.Fprintf(w, `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Image</title>
<style>
  html, body {
    margin: 0;
    padding: 0;
    width: 100%%;
    height: 100%%;
    background: #0e0e10;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    user-select: none;
    -webkit-user-select: none;
  }
  img {
    max-width: 100vw;
    max-height: 100vh;
    object-fit: contain;
    -webkit-user-drag: none;
    user-select: none;
  }
</style>
</head>
<body>
  <img src="%s" alt="" draggable="false">
  <script>
    let lastPointer = "mouse";
    window.addEventListener("pointerdown", (e) => {
      lastPointer = e.pointerType || "mouse";
    }, { passive: true });
    window.addEventListener("contextmenu", (e) => {
      if (lastPointer !== "touch") {
        e.preventDefault();
      }
    });
    window.addEventListener("dragstart", (e) => {
      e.preventDefault();
    });
  </script>
</body>
</html>`, rawSrc)
}

// ==========================================
// 5. Persistent local ONNX upscaler process
// ==========================================

type upscaleResult struct {
	data        []byte
	contentType string
}

func startUpscaler() {
	python := strings.TrimSpace(os.Getenv("PYTHON_BIN"))
	if python == "" {
		python = ".venv/bin/python"
	}
	cmd := exec.Command(python, "upscale_worker.py")
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	if err := cmd.Start(); err != nil {
		log.Fatalf("could not start ONNX upscaler: %v", err)
	}

	client := &http.Client{Timeout: 2 * time.Second}
	deadline := time.Now().Add(4 * time.Minute)
	for time.Now().Before(deadline) {
		resp, err := client.Get(upscalerURL + "/health")
		if err == nil {
			_ = resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				log.Printf("4x ONNX upscaler is ready")
				return
			}
		}
		time.Sleep(1 * time.Second)
	}
	_ = cmd.Process.Kill()
	log.Fatalf("ONNX upscaler did not become ready within four minutes")
}

func runUpscaler(ctx context.Context, input []byte) (*upscaleResult, error) {
	ctx, cancel := context.WithTimeout(ctx, upscaleTimeout)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, upscalerURL+"/upscale", bytes.NewReader(input))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/octet-stream")
	client := &http.Client{Timeout: upscaleTimeout}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		return nil, fmt.Errorf("upscaler returned %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
	}
	data, err := io.ReadAll(io.LimitReader(resp.Body, maxUpscaledBytes+1))
	if err != nil {
		return nil, err
	}
	if len(data) == 0 || len(data) > maxUpscaledBytes {
		return nil, errors.New("invalid upscaler output size")
	}
	ct := resp.Header.Get("X-Image-Content-Type")
	if ct == "" {
		ct = "image/webp"
	}
	return &upscaleResult{data: data, contentType: ct}, nil
}

// ==========================================
// 6. HTTP Server & Routes
// ==========================================

func getEnvInt(name string, fallback int) int {
	v := strings.TrimSpace(os.Getenv(name))
	if v == "" {
		return fallback
	}
	n, err := strconv.Atoi(v)
	if err != nil || n <= 0 {
		return fallback
	}
	return n
}

func main() {
	if envKey := strings.TrimSpace(os.Getenv("SECRET_KEY")); envKey != "" {
		secretKey = []byte(envKey)
	}

	startUpscaler()

	// Keep cache modest because the ONNX model and inference tensors also use RAM.
	maxCacheMB := getEnvInt("MAX_CACHE_MB", 150)
	port := strings.TrimSpace(os.Getenv("PORT"))
	if port == "" {
		port = strings.TrimSpace(os.Getenv("SERVER_PORT"))
	}
	if port == "" {
		port = "8080"
	}

	proxy := &imageProxy{
		cache:    newRAMCache(int64(maxCacheMB) * 1024 * 1024),
		client:   newSafeHTTPClient(),
		inflight: make(map[string]*inflightCall),
	}

	mux := http.NewServeMux()

	// Health checks
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/plain; charset=utf-8")
		_, _ = w.Write([]byte("OK"))
	})
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "text/plain; charset=utf-8")
		_, _ = w.Write([]byte("OK"))
	})

	// /encode?url=https://... -> returns shortest encoded code + /img/<code>.webp
	mux.HandleFunc("/encode", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Access-Control-Allow-Origin", "*")
		rawURL := strings.TrimSpace(r.URL.Query().Get("url"))
		if rawURL == "" {
			http.Error(w, "missing ?url= parameter", http.StatusBadRequest)
			return
		}

		code, err := encodeURL(rawURL)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}

		scheme := "https"
		if r.TLS == nil && strings.HasPrefix(r.Host, "localhost") {
			scheme = "http"
		}
		imgPath := "/img/" + code + ".webp"
		fullURL := scheme + "://" + r.Host + imgPath

		w.Header().Set("Content-Type", "application/json; charset=utf-8")
		w.Header().Set("Cache-Control", "no-store")
		_ = json.NewEncoder(w).Encode(map[string]string{
			"code": code,
			"path": imgPath,
			"url":  fullURL,
		})
	})

	// /img/<code>.webp -> ignores .webp, decodes URL, serves from 7-day RAM cache
	mux.HandleFunc("/img/", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}

		code := strings.TrimPrefix(r.URL.Path, "/img/")
		if strings.HasSuffix(strings.ToLower(code), ".webp") {
			code = code[:len(code)-5]
		}
		code = strings.TrimSpace(code)

		targetURL, err := decodeURL(code)
		if err != nil {
			http.Error(w, "invalid image code", http.StatusBadRequest)
			return
		}

		// If opened directly in a browser tab (e.g. "Open image in new tab"),
		// show the exact image inside the right-click-blocked viewer.
		if r.Method == http.MethodGet && wantsHTMLViewer(r) {
			serveProtectedViewer(w, code)
			return
		}

		useUpscaler := r.URL.Query().Get("upscale") != "0"
		entry, hit, err := proxy.fetchAndCache(r.Context(), targetURL, useUpscaler)
		if err != nil {
			http.Error(w, "failed to load image", http.StatusBadGateway)
			return
		}

		w.Header().Set("Access-Control-Allow-Origin", "*")
		w.Header().Set("Content-Type", entry.contentType)
		w.Header().Set("Cache-Control", "public, max-age=604800, immutable")
		w.Header().Set("ETag", entry.etag)
		w.Header().Set("X-Content-Type-Options", "nosniff")
		if hit {
			w.Header().Set("X-Cache", "HIT")
		} else {
			w.Header().Set("X-Cache", "MISS")
		}

		if r.Header.Get("If-None-Match") == entry.etag {
			w.WriteHeader(http.StatusNotModified)
			return
		}

		w.WriteHeader(http.StatusOK)
		if r.Method == http.MethodGet {
			_, _ = w.Write(entry.data)
		}
	})

	server := &http.Server{
		Addr:              ":" + port,
		Handler:           mux,
		ReadHeaderTimeout: 5 * time.Second,
		WriteTimeout:      100 * time.Second,
		IdleTimeout:       60 * time.Second,
	}

	log.Printf("Image proxy listening on :%s (RAM cache limit: %d MB)", port, maxCacheMB)
	if err := server.ListenAndServe(); err != nil {
		log.Fatal(err)
	}
}
