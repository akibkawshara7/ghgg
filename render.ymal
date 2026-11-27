
services:
  - type: web
    name: vips-image-lab
    runtime: go
    plan: starter

    buildCommand: go mod tidy && go build -o server .
    startCommand: ./server

    healthCheckPath: /healthz

    envVars:
      - key: GO_VERSION
        value: 1.27.4
      - key: PORT
        value: 10000
