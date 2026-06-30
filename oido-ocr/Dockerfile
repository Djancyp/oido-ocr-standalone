# syntax=docker/dockerfile:1

FROM golang:1.26-bookworm AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

COPY go.mod go.sum ./
RUN go mod download

COPY . .

RUN CGO_ENABLED=1 go build -ldflags "-s -w" -o oido-ocr .

FROM debian:bookworm-slim

# poppler-utils provides pdftoppm, required for PDF input (image OCR works without it).
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    tzdata \
    libc6 \
    libgomp1 \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /build/oido-ocr /usr/local/bin/oido-ocr

VOLUME /app/data

EXPOSE 8080

ENTRYPOINT ["oido-ocr"]
