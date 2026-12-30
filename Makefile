# Canonical Vlang Science Makefile for llama.v
# Note: Run local V compiler commands under flock + systemd-run on constrained Linux hosts.

.PHONY: help install-locked build compat-bins install-compat-links test test-prod fmt-verify danger-test check

COMPAT_NAMES := llama-cli llama-server llama-bench llama-embedding llama-tokenize

help:
	@echo "Targets: install-locked, build, compat-bins, install-compat-links, test, test-prod, fmt-verify, danger-test, check"

install-locked:
	v install --locked

build:
	v -prod -o llama-v .

compat-bins: build
	for name in $(COMPAT_NAMES); do ln -sf llama-v $$name; done

install-compat-links: compat-bins
	@echo "Created llama.cpp drop-in symlinks: $(COMPAT_NAMES) -> llama-v"

test:
	v test .

test-prod:
	v -prod test .

fmt-verify:
	v fmt -verify *.v engine/*.v server/*.v

danger-test:
	node --test .github/danger/dangerfile.test.mjs

check: danger-test fmt-verify test-prod
