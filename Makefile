# Canonical Vlang Science Makefile for llama.v
# Note: Run local V compiler commands under flock + systemd-run on constrained Linux hosts.

.PHONY: help install-locked build test test-prod fmt-verify danger-test check

help:
	@echo "Targets: install-locked, build, test, test-prod, fmt-verify, danger-test, check"

install-locked:
	v install --locked

build:
	v -prod -o llama-v .

test:
	v test .

test-prod:
	v -prod test .

fmt-verify:
	v fmt -verify *.v engine/*.v

danger-test:
	node --test .github/danger/dangerfile.test.mjs

check: danger-test fmt-verify test-prod
