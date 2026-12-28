export const LLAMA_V_DANGER_CONFIG = {
	repoName: 'vlang-science/llama.v',
	knownTopLevelDirs: [
		'.github',
		'assets',
		'docs',
		'engine',
		'licenses',
		'models',
		'server',
		'shaders',
		'tests',
	],
};

const ISSUE_KEYWORDS =
	'(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?|refs?|part\\s+of)';
const ISSUE_TARGET =
	'(?:#\\d+|[\\w.-]+\\/[\\w.-]+#\\d+|https:\\/\\/github\\.com\\/[\\w.-]+\\/[\\w.-]+\\/issues\\/\\d+)';
const ISSUE_REF_RE = new RegExp(
	`(?:^|[^\\w])${ISSUE_KEYWORDS}\\s*:?\\s+${ISSUE_TARGET}(?![\\w/])`,
	'i'
);

export function stripHtmlComments(text) {
	return String(text ?? '').replace(/<!--[\s\S]*?-->/g, '');
}

export function hasLinkedIssue(_title, strippedBody) {
	return ISSUE_REF_RE.test(String(strippedBody ?? ''));
}

const EXEMPT_BOT_LOGINS = new Set([
	'dependabot[bot]',
	'dependabot-preview[bot]',
	'renovate[bot]',
	'github-actions[bot]',
	'pre-commit-ci[bot]',
]);

export function isExemptBot(pr) {
	const user = pr?.user ?? {};
	const login = String(user.login ?? '').toLowerCase();
	const type = String(user.type ?? '').toLowerCase();
	return type === 'bot' || login.endsWith('[bot]') || EXEMPT_BOT_LOGINS.has(login);
}

export function shouldAutoCloseMissingIssue({ eventAction, pr }) {
	if (eventAction !== 'opened') {
		return false;
	}
	if (!pr || pr.state === 'closed') {
		return false;
	}
	if (isExemptBot(pr)) {
		return false;
	}
	const strippedBody = stripHtmlComments(pr.body ?? '');
	return !hasLinkedIssue(pr.title ?? '', strippedBody);
}

export function buildAutoCloseComment(repoName) {
	return [
		`Thank you for contributing to \`${repoName}\`!`,
		'',
		'We are automatically closing this pull request because its description does not link a GitHub issue with a closing or reference keyword.',
		'',
		'### Why?',
		`Every feature or bug fix in \`${repoName}\` must be tracked in an issue first (for suspected vulnerabilities, use private GitHub Security Advisories per \`SECURITY.md\`).`,
		'',
		'### How to reopen / proceed',
		`1. Find an existing issue in [Issues](https://github.com/${repoName}/issues), or open a new issue first.`,
		'2. Add a line such as `Closes #123`, `Fixes #123`, `Resolves #123`, `Refs #123`, or `Part of #123` to your PR description (outside HTML comments).',
		'3. Reopen this pull request (or open a new one with the linked issue).',
		'',
		`For full guidelines, see [\`CONTRIBUTING.md\`](https://github.com/${repoName}/blob/main/CONTRIBUTING.md) and [\`AGENTS.md\`](https://github.com/${repoName}/blob/main/AGENTS.md).`,
	].join('\n');
}

export function detectNewTopLevelDirs(createdFiles, knownTopLevelDirs) {
	const known = new Set(knownTopLevelDirs);
	const newTopLevelDirs = new Set();
	const newSubmodules = new Set();

	for (const rawFile of createdFiles ?? []) {
		const file = String(rawFile).replace(/\\/g, '/').replace(/^\.\//, '');
		if (!file) {
			continue;
		}
		if (file.includes('/')) {
			const top = file.split('/')[0];
			if (top && !known.has(top)) {
				newTopLevelDirs.add(top);
			}
			if (file.endsWith('/v.mod')) {
				newSubmodules.add(file);
			}
		}
	}

	return {
		newTopLevelDirs: [...newTopLevelDirs].sort(),
		newSubmodules: [...newSubmodules].sort(),
	};
}

export function isNonTestVSource(filePath) {
	const file = String(filePath).replace(/\\/g, '/').replace(/^\.\//, '');
	if (!file.endsWith('.v') || file.endsWith('_test.v')) {
		return false;
	}
	return true;
}

export function isTestVFile(filePath) {
	const file = String(filePath).replace(/\\/g, '/').replace(/^\.\//, '');
	return file.endsWith('_test.v');
}

export function evaluatePr({ pr, git, config = LLAMA_V_DANGER_CONFIG }, { fail, warn, message }) {
	const safePr = pr ?? {};
	const safeGit = git ?? {};
	const repoName = config?.repoName ?? LLAMA_V_DANGER_CONFIG.repoName;
	const knownTopLevelDirs = config?.knownTopLevelDirs ?? LLAMA_V_DANGER_CONFIG.knownTopLevelDirs;

	const title = String(safePr.title ?? '');
	const strippedBody = stripHtmlComments(safePr.body ?? '');

	if (!isExemptBot(safePr) && !hasLinkedIssue(title, strippedBody)) {
		fail(
			`This PR does not link an issue with a closing or reference keyword in its description. Every contribution in \`${repoName}\` must be discussed in an issue first. Add a line like \`Closes #123\` (or \`Fixes\`, \`Resolves\`, \`Refs\`, \`Part of\`) to the PR body outside HTML comments. See [\`CONTRIBUTING.md\`](CONTRIBUTING.md) and [\`AGENTS.md\`](AGENTS.md).`
		);
	}

	const createdFiles = Array.isArray(safeGit.created_files) ? safeGit.created_files : [];
	const modifiedFiles = Array.isArray(safeGit.modified_files) ? safeGit.modified_files : [];
	const deletedFiles = Array.isArray(safeGit.deleted_files) ? safeGit.deleted_files : [];

	const { newTopLevelDirs, newSubmodules } = detectNewTopLevelDirs(
		createdFiles,
		knownTopLevelDirs
	);
	const flaggedEntries = [...new Set([...newTopLevelDirs, ...newSubmodules])];
	if (flaggedEntries.length > 0) {
		warn(
			`This PR introduces a new top-level directory or submodule (${flaggedEntries.map((item) => `\`${item}\``).join(', ')}). Per \`AGENTS.md\`, new top-level directories require maintainer approval.`
		);
	}

	if (strippedBody.trim().length < 30) {
		warn(
			'Please add a short description explaining what this PR changes, why it is needed, and how you verified it locally.'
		);
	}

	const touchedFiles = [...new Set([...createdFiles, ...modifiedFiles])];
	const allChangedFiles = [...new Set([...touchedFiles, ...deletedFiles])];
	const additions = Number(safePr.additions ?? 0);
	const deletions = Number(safePr.deletions ?? 0);
	const totalLines = (Number.isFinite(additions) ? additions : 0) + (Number.isFinite(deletions) ? deletions : 0);
	if (totalLines > 800 || allChangedFiles.length > 20) {
		warn(
			`This PR is large (${totalLines} lines changed across ${allChangedFiles.length} files). Smaller, focused PRs are easier to review.`
		);
	}

	const nonTestVFiles = touchedFiles.filter(isNonTestVSource);
	const testVFiles = touchedFiles.filter(isTestVFile);
	if (nonTestVFiles.length > 0 && testVFiles.length === 0) {
		warn(
			'This PR modifies V source files without adding or updating any `*_test.v` file. Please add tests covering the changed behavior.'
		);
	}
	if (nonTestVFiles.length > 0) {
		message(
			'Reminder: run `v fmt -verify *.v engine/*.v` and `v -prod test .` locally.'
		);
	}
}
