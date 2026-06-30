# Build + push the RunPod OCR worker image to Docker Hub.
IMAGE    ?= djanonurer/oido-ocr-runpod
TAG      ?= latest
PLATFORM ?= linux/amd64   # RunPod GPUs are amd64

.PHONY: build release push login

build:
	docker buildx build --platform $(PLATFORM) -f Dockerfile.runpod -t $(IMAGE):$(TAG) --load .

# build + push in one pass (buildx pushes the amd64 manifest directly)
release:
	docker buildx build --platform $(PLATFORM) -f Dockerfile.runpod -t $(IMAGE):$(TAG) --push .

push:
	docker push $(IMAGE):$(TAG)

login:
	docker login
