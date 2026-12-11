'use strict';

const path = require('node:path');
const { pathToFileURL } = require('node:url');

schedule(async () => {
	const corePath = path.resolve(__dirname, '.github/danger/danger-core.mjs');
	const { evaluatePr, LLAMA_V_DANGER_CONFIG } = await import(pathToFileURL(corePath).href);

	evaluatePr(
		{
			pr: danger.github.pr,
			git: danger.git,
			config: LLAMA_V_DANGER_CONFIG,
		},
		{ fail, warn, message }
	);
});
