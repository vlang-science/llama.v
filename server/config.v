module server

import crypto.subtle
import engine
import os
import x.secret

// ServerConfig holds runtime settings for the HTTP/SSE inference server.
pub struct ServerConfig {
pub mut:
	host                 string = '127.0.0.1'
	port                 int    = 8080
	model_path           string
	alias                string
	ctx_size             int
	n_parallel           int = 1
	api_key              secret.Secret
	has_api_key          bool
	enable_metrics       bool = true
	enable_slots         bool = true
	embedding            bool
	embed_options        engine.EmbeddingOptions = engine.EmbeddingOptions{
		normalization: 2
	}
	model_options        engine.ModelOptions
	default_n_predict    int = 128
	no_warmup            bool
	show_startup_message bool = true
}

// set_api_key wraps a plaintext API key inside x.secret.Secret so it is always
// redacted in logs, formatting, and JSON serialization.
pub fn (mut cfg ServerConfig) set_api_key(key string) {
	if key == '' {
		cfg.api_key = secret.new('')
		cfg.has_api_key = false
		return
	}
	cfg.api_key = secret.new(key)
	cfg.has_api_key = true
}

// effective_alias returns the advertised model ID for /v1/models and /props.
pub fn (cfg &ServerConfig) effective_alias(model_name string) string {
	if cfg.alias != '' {
		return cfg.alias
	}
	if cfg.model_path != '' {
		base := os.base(cfg.model_path)
		if base != '' {
			return base
		}
	}
	return model_name
}

// verify_api_key performs a constant-time check of the Authorization Bearer
// token or x-api-key header against the configured secret.
pub fn verify_api_key(expected secret.Secret, has_key bool, auth_header string, x_api_key string) bool {
	if !has_key {
		return true
	}
	mut provided := ''
	trimmed := auth_header.trim_space()
	if trimmed.len > 7 && trimmed[..7].to_lower() == 'bearer ' {
		provided = trimmed[7..].trim_space()
	} else if x_api_key.trim_space() != '' {
		provided = x_api_key.trim_space()
	}
	if provided == '' {
		return false
	}
	secret_bytes := secret.reveal(expected).bytes()
	provided_bytes := provided.bytes()
	return subtle.constant_time_compare(secret_bytes, provided_bytes) == 1
}
