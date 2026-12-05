# Freesound audio sourcing

Freesound search is read-only. Acquisition fetches fresh metadata and the OAuth-protected
original, refuses unsupported licences, normalizes the audio to WAV, and registers it as
a project Asset with attribution and an acquisition manifest.

## Configure access

Put the OAuth client values in the operator's secret store or ignored `.env`, then export
the corresponding variables into the shell that starts the CLI or API. The CLI reads
environment variables; `settings.toml` contains only their names:

```toml
[credentials]
freesound_client_id = "FREESOUND_CLIENT_ID"
freesound_client_secret = "FREESOUND_API"

[freesound]
enabled = true
api_terms_basis = "non_commercial"
token_file = "C:/Users/<user>/.config/cctv-pipeline/freesound-tokens.json"
user_agent = "cctv-pipeline/0.1"
request_timeout_seconds = 30
max_attempts = 3
max_download_bytes = 104857600
```

Create the token file's parent directory first; on Linux or macOS make it private
(`chmod 700`), or token writes are refused. The path must be absolute, under the
current user's home directory, and outside the repository and every project root. Then
run the one-time login from the same configured shell:

```text
cctv-pipeline freesound-login
```

The command opens Freesound authorization, reads the one-time code without echoing it,
and saves the rotating OAuth tokens to `token_file`. Do not put token or client-secret
values in settings or project files.

`api_terms_basis = "non_commercial"` records the current non-commercial API use basis.
Freesound's API terms require a separate UPF licence for commercial API use; set
`"commercial_licence"` only after that licence is in place. A sound's Creative Commons
licence is recorded separately from the API terms basis. Only CC0, CC-BY-4.0 and
CC-BY-3.0 sounds can be acquired; CC-BY attribution remains attached to the Asset.

Use `search_freesound` to find sounds, then `acquire_freesound_sound` with its `sound_id`
and `expected_version: 0`. The acquired WAV is registered under `assets/audio/`; the
original bytes and allowlisted manifest are retained under `assets/provider_cache/`.
