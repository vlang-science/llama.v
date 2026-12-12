import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
	LLAMA_V_DANGER_CONFIG,
	buildAutoCloseComment,
	detectNewTopLevelDirs,
	evaluatePr,
	hasLinkedIssue,
	isExemptBot,
	shouldAutoCloseMissingIssue,
	stripHtmlComments,
} from './danger-core.mjs';
import { runAutoClose } from './auto-close-unlinked-pr.mjs';

function runEval(prOverrides = {}, gitOverrides = {}) {
	const fails = [];
	const warnings = [];
	const messages = [];

	evaluatePr(
		{
			pr: {
				title: 'engine: fix GGUF validation',
				body: 'Closes #12\n\nAdded GGUF tensor check and verified locally.',
				additions: 20,
				deletions: 5,
				...prOverrides,
			},
			git: {
				created_files: [],
				modified_files: ['engine/gguf.v', 'engine/gguf_files_test.v'],
				deleted_files: [],
				...gitOverrides,
			},
			config: LLAMA_V_DANGER_CONFIG,
		},
		{
			fail: (text) => fails.push(text),
			warn: (text) => warnings.push(text),
			message: (text) => messages.push(text),
		}
	);

	return { fails, warnings, messages };
}

test('strips HTML comments before evaluating body content', () => {
	const stripped = stripHtmlComments('<!-- Closes #123 -->\nCloses #');
	assert.equal(stripped.trim(), 'Closes #');
	assert.equal(hasLinkedIssue('docs: update readme', stripped), false);
});

test('fails when PR lacks an issue number or uses blank template', () => {
	const resBlank = runEval({
		title: 'engine: add helper',
		body: '<!-- Closes #123 -->\nCloses #\n\nAdded a helper function and verified tests.',
	});
	assert.equal(resBlank.fails.length, 1);
	assert.match(resBlank.fails[0], /CONTRIBUTING\.md/);
});

test('passes issue gate for keyword + reference forms', () => {
	for (const body of [
		'Closes #123\n\nImplemented helper and ran local tests.',
		'Refs #456\n\nImplemented helper and ran local tests.',
		'Resolves vlang-science/llama.v#77 after discussion, tests pass locally.',
	]) {
		const res = runEval({ title: 'engine: add helper', body });
		assert.equal(res.fails.length, 0, `unexpected fail for ${body}`);
	}
});

test('warns on new top-level directories or new submodule v.mod files', () => {
	const resNewDir = runEval(
		{},
		{
			created_files: ['experimental_foo/bar.v'],
			modified_files: ['experimental_foo/bar_test.v'],
		}
	);
	assert.equal(resNewDir.warnings.length, 1);
	assert.match(resNewDir.warnings[0], /`experimental_foo`/);
});

test('does not warn on existing top-level directories', () => {
	const detected = detectNewTopLevelDirs(
		[
			'assets/llama-v-logo.svg',
			'engine/new_helper.v',
			'shaders/new_kernel.comp',
			'.github/workflows/ci.yml',
		],
		LLAMA_V_DANGER_CONFIG.knownTopLevelDirs
	);
	assert.deepEqual(detected.newTopLevelDirs, []);
	assert.deepEqual(detected.newSubmodules, []);

	const res = runEval(
		{},
		{
			created_files: ['assets/llama-v-logo.svg', 'engine/new_helper.v', 'engine/gguf_files_test.v'],
			modified_files: [],
		}
	);
	assert.equal(res.warnings.length, 0);
});

test('warns when non-test .v files change without *_test.v', () => {
	const resMissingTest = runEval(
		{},
		{
			created_files: [],
			modified_files: ['engine/gguf.v'],
		}
	);
	assert.ok(resMissingTest.warnings.some((w) => w.includes('*_test.v')));
	assert.ok(resMissingTest.messages.some((m) => m.includes('v fmt -verify')));
});

test('dangerfile.js stays fork-safe without child_process or PR head file reads', () => {
	const here = path.dirname(fileURLToPath(import.meta.url));
	const dangerfilePath = path.resolve(here, '../../dangerfile.js');
	const src = fs.readFileSync(dangerfilePath, 'utf8');
	assert.doesNotMatch(src, /child_process/);
	assert.doesNotMatch(src, /execSync|spawnSync|execFile/);
	assert.doesNotMatch(src, /readFileSync/);
});

test('exempts dependabot and auto-closes newly opened unlinked human PR', async () => {
	const depPr = {
		title: 'chore(deps): bump actions/checkout',
		body: 'Bumps actions/checkout.',
		user: { login: 'dependabot[bot]', type: 'Bot' },
	};
	assert.equal(isExemptBot(depPr), true);
	assert.equal(shouldAutoCloseMissingIssue({ eventAction: 'opened', pr: depPr }), false);

	const calls = [];
	const mockFetch = async (url, init) => {
		calls.push({ url, method: init.method, body: JSON.parse(init.body) });
		return { ok: true, status: 200 };
	};
	const result = await runAutoClose({
		eventPayload: {
			action: 'opened',
			repository: { full_name: 'vlang-science/llama.v' },
			pull_request: {
				number: 11,
				state: 'open',
				title: 'feat: unlinked change',
				body: 'No issue linked here.',
				user: { login: 'someone', type: 'User' },
			},
		},
		token: 'test-token',
		fetchImpl: mockFetch,
	});
	assert.deepEqual(result, { closed: true, prNumber: 11 });
	assert.equal(calls.length, 2);
	assert.match(buildAutoCloseComment('vlang-science/llama.v'), /CONTRIBUTING\.md/);
});
