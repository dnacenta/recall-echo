# Changelog

Release notes for tagged versions are generated on GitHub; this file records
changes a user has to know about before upgrading.

## [6.0.0] — 2026-12-14

**Breaking changes in this release:**

- The public `rebuild` function now returns `u32` (the forgotten skip count). Rust callers must update.
- `graph.alternative_details` now defaults to on. Set `alternative_details = false` to keep the old behaviour.

### Breaking

- The public `rebuild` function now returns `u32`, the forgotten skip count.

### Added

- `graph.drop_generic_uses`, default off. With it on, a session drops a decided `uses` edge whose role is `language` and that does not name a replacement, and a decided `release_status` whose trimmed value equals `planned`, ignoring ASCII case. A `uses` edge with any other role stays, including `ci` and `hosting`, as does a language-role `uses` that names a replacement. The same release's `release_contents` and `part_of` rows stay. Rules and settings stay. `generic_uses_drops` and `planned_release_drops` are omitted from reports when zero. `bench writes --drop-generic-uses` turns the flag on for one run and writes nothing else. With the flag off, config, reports and output stay as they are.
- `graph.consolidate_cross_key_replaces`, default off. With `graph.consolidate` also on, consolidation can close one earlier setting on the same subject when a new setting's `replaces` names that value under a different key. A same-key live match is left to the existing paths. Two matches close nothing (`cross_key_replaces_ambiguous`). Keys that name different units close nothing (`cross_key_replaces_unit_blocked`). `cross_key_replaces_closes` is omitted from the report when unset, as are the other two counters. `bench writes --consolidate-cross-key-replaces` turns the flag on for one run and implies consolidation. With the flag off, config, reports and output stay as they are.
- `graph.consolidate_rule_replaces`, default off. With `graph.consolidate` also on, consolidation can close one earlier rule when a new rule or setting's `replaces` names that rule exactly, or names the cut the known-facts block showed. Two matches close nothing (`rule_replaces_ambiguous`). `rule_replaces_closes` and `rule_replaces_ambiguous` are omitted from the report when unset. `bench writes --consolidate-rule-replaces` turns the flag on for one run and implies consolidation. With the flag off, config, reports and output stay as they are.
- `graph.known_long_values`, default off. With `graph.known_facts_context` also on, the known-facts block shows each value up to 200 characters instead of 80. Subject, key and role stay at 80, and the row and token caps do not change. `bench writes --known-long-values` writes only that key and implies nothing. With the flag off, the block stays as it is.
- `graph.extract_key_forms`, default off. With it on, pass-1 grounding binds a closed list of key-token forms: `min`/`minimum`, `max`/`maximum`, `width`/`wide`, and `license`/`licence` either way. The match is a whole token in the direct key check and the version stem. Value support is unchanged. `key_form_bound` counts a candidate kept by a form when no earlier key-binding rule did, and is omitted from the report when zero. The pass-1 prompt is unchanged. `bench writes --extract-key-forms` writes only that key. With the flag off, config, prompts, reports and output stay as they are.
- `graph.alternative_details`, on unless set to false. With it on, a newly created decided `uses` edge can store a related same-session rejected or considered `uses` alternative as an optional `details` string. The pair shares a role other than `other` or `none` on the same turn, or the decided object's name appears in the donor's cited sentence. A departing value, the same object, an ambiguous donor, a donor that already has a live `uses` edge, and a reinforce of an existing edge are not attached. The edge view and the bench snapshot show `<name> (<details>)`. The known-facts block does not, so the pass-1 prompt stays the same. Forget masking covers the field. `alternative_details_attached`, `alternative_details_ambiguous` and `alternative_details_skipped_existing` are omitted from reports when zero. `config set` rejects a non-bool. `bench writes --no-alternative-details` writes `alternative_details = false` for one run. `bench writes --alternative-details` writes only that key as true. With the flag off, reports and output stay as they were with the flag off.
- `graph.extract_value_details`, default off. With it on, pass 1 keeps stated details inside the fact that owns them: a rule says them in its own sentence, and a setting puts them after its value in one pair of parentheses. A decided rule that restates a same-subject setting together with a reason is dropped (`detail_echo`). A setting whose parenthesised tail fails grounding or breaks key binding keeps the bare value when that bare value passes the same checks (`detail_tail_stripped`, omitted from the report when zero). A tail that repeats `replaces` stays on the value. The flag implies nothing. `bench writes --extract-value-details` writes only that key. With the flag off, the prompt, reports and output stay as they are.
- `graph.consolidate_retire_reason`, default off. With `graph.consolidate` also on, consolidation can close one live rule when a setting on the same subject changes and the rule still names the old value but not the new one. The close is rule-only. `retire_reason_closes` and `retire_reason_ambiguous` are omitted from the report when unset. `bench writes --consolidate-retire-reason` turns the flag on for one run. With the flag off, config, reports and output stay as they are.
- `graph.consolidate_component_takeover`, default off. With `graph.consolidate` also on, consolidation can close one project `uses` edge when a component of that project starts using a different tool for the same job. The job is a shared word in a setting or rule cited with each tool. The close is rule-only and makes no model call. `component_takeover_closes` and `component_takeover_ambiguous` are omitted from the report when unset. `bench writes --consolidate-component-takeover` turns the flag on for one run. With the flag off, config, reports and output stay as they are.
- `graph.lasting_forget`, default off. With it on, a confirmed `graph correct --forget` still deletes the graph row and also records the decision in `memory/forgotten.jsonl` until `graph correct --unforget`. Matching later writes are skipped (`forgotten_skips`, omitted from reports when zero) and reads replace the forgotten value with `[forgotten]`. With the flag off, forget stays a hard delete and the file is not read or written.
- `graph.slot_forget`, default off. With `graph.lasting_forget` also on, `graph correct <subject> <REL> --forget` (no value) deletes every live value of that subject and relation or key and records one `kind: "slot"` row until `graph correct <subject> <REL> --unforget`. Any later value of that slot is skipped (`forgotten_skips`) and reads show `[forgotten]`. An exact-value unforget does not clear the slot. `bench writes --slot-forget` writes the key for one run and does not turn lasting forget on. With `slot_forget` off, forget stays the exact-value behaviour and a leftover slot row is ignored.
- `graph.consolidate_component_old_value`, default off. With `graph.consolidate` also on, consolidation can close a component's earlier copy of a project setting that a later setting replaced, including when the component is linked to the project after the change. `bench writes --consolidate-component-old-value` turns the flag on for one run. With the flag off, config, reports and output stay as they are.
- `graph.replaces_prefix`, default off. With `graph.consolidate` also on, a cut-off rule `replaces` counts as the match. `bench writes --replaces-prefix` turns the flag on for one run. With the flag off, config, reports and output stay as they are.
- `graph.value_suffix`, default off. A value token that misses the turn is also accepted when it differs only by a simple suffix variant. `bench writes --value-suffix` turns the flag on for one run. It implies nothing. With the flag off, config, reports and output stay as they are.
- `graph.quote_strip_code`, default off. A quote that misses the turn is retried with backticks ignored on both sides. `bench writes --quote-strip-code` turns the flag on for one run. It implies nothing. With the flag off, config, reports and output stay as they are.
- `graph.consolidate_near_key`, default off. With `graph.consolidate` also on, consolidation can close an earlier setting whose key abbreviates the new key. `bench writes --consolidate-near-key` turns the flag on for one run. With the flag off, config, reports and output stay as they are.
- `graph.open_loops`, default off. It implies nothing, including `consolidate` and `recover_turns`. With it on, pass 1 also reports pending work, unanswered questions, promised follow-ups and deferred decisions as issue records with `issue_status` `open` or `fixed`, and a later session that restates an item with no fix does not reopen a live `fixed` unless the cited turn says so (`reopen`, `reopened`, `open again`, `back to open` or `not fixed`). `what-do-you-know` and `recall_overview` list the live open items, oldest first. `recall-echo graph open-items` lists them whether or not the flag is on, and `--include-closed` adds the live `fixed` ones. With the flag off, the pass-1 prompt and schema, reports and output stay as they are.
- `RECALL_ECHO_MODELS_DIR`, one shared embedding model dir (#300). Set to a non-empty absolute path, every store keeps the model in that one dir instead of `<store>/models`, so the model downloads once per dir rather than once per store. The model cache is the first of `HF_HOME` (when set), `RECALL_ECHO_MODELS_DIR` (when set and not empty) and `<store>/models`. With the variable unset, paths stay as they are. See `docs/configuration.md`.

### Changed

- `graph.alternative_details` is on unless `alternative_details = false`. A rewrite keeps that false and leaves a true value out. A config that omits the key picks up the new default. `bench writes --no-alternative-details` writes the opt-out for one run. `bench writes --alternative-details` is still accepted and writes the key true.
- `HF_HUB_OFFLINE=1` (or `true`, `yes`, `on`) with an uncached embedding model now fails with `HF_HUB_OFFLINE is set and the embedding model is not cached in <dir>` instead of downloading the model.
- The detached daemon now inherits `HF_HOME`, `RECALL_ECHO_MODELS_DIR`, `HF_HUB_OFFLINE` and `HF_ENDPOINT`, so it uses the same model cache as a command that embeds in-process. A daemon started with `HF_HOME` set used to ignore it and download into `<store>/models`.
- Tests that need the embedding model are ignored unless `RECALL_ECHO_MODELS_DIR` is set when they are built, so a plain `cargo test` downloads nothing.

## [5.1.0] — 2026-11-17

### Breaking

- `ExtractOptions` has a new public field `force`. A struct literal that builds `ExtractOptions` no longer compiles until it sets `force` (#241).

### Added

- `--force` for `graph extract --rebuild`. A forced rebuild of a v2 store keeps the old store as `graph.v1-backup-<date>`, the same prefix as a v1 rebuild, so `newest_backup` and the rollback command are unchanged (#241).

### Fixed

- `graph extract --pipeline v2 --rebuild` refuses a `graph/` that is already a v2 store instead of re-extracting everything; pass `--force` to rebuild anyway (#241).
- A session that only had a PreCompact checkpoint is now captured in full by the capture sweep and `archive --all-unarchived` (#228).
- Two archives written at the same time (a session-end hook, the capture sweep, a PreCompact checkpoint) no longer take the same conversation number; the later one takes the next free number (#228).
- A `.recall-echo.toml` that fails to parse, or still sets a removed key, is now an error that names the file, instead of silently running on the defaults (grok and the full consolidation stack). `status`, `config show` and `config set` exit non-zero, and the removed-key message names the file. Unknown keys are reported as a warning (#243).
- Running `graph ingest` again on an archive that pipeline v2 already extracted no longer extracts it again; it prints that there is nothing to do (#231).
- `graph ingest --pipeline v2` no longer reports a log as already extracted when its episode chunks failed to write. Any episode write error now stops before extraction (no provider call, no fact write), names the failed chunks, prints the command to retry, and exits non-zero (#248).
- `graph extract --pipeline v2 --rebuild` reads the pipeline stamp from a copy of `graph/surreal/` only when `manifest/`, `sstables/`, `wal/` and `vlog/` are unchanged across the copy, including file bytes, and a second snapshot agrees. A torn or still-changing copy is retried, then refused: the error names `graph/` and tells you to stop whatever is writing it and retry, instead of failing at random or being treated as not a v2 store (#256).
- Two archives written at the same time no longer duplicate the ARCHIVE.md header or interleave their rows: the header check and the row are written in one piece under a lock on ARCHIVE.md (#250).
- Two archives written at the same time no longer drop each other's EPHEMERAL.md entry, and EPHEMERAL.md is replaced atomically, so the SessionStart hook never reads it half-written (#251).

### Changed

- The first `archive --all-unarchived` after upgrading captures every earlier checkpoint-only session whose transcript still exists, and each new archive is extracted on your configured provider: expect a one-time burst of extraction. The capture sweep only picks up sessions newer than its watermark (#228).
- On a malformed config the SessionEnd and PreCompact hooks still write the archive, skip graph ingest, extraction and consolidation, report the error with the file path, and exit non-zero (#243).
- Archive writes take an advisory lock on ARCHIVE.md and on a new hidden `memory/.EPHEMERAL.lock`, and wait up to 10 s for it. On a timeout the conversation file is kept, the error names the file, and the hook exits non-zero. The locks do not cover NFS (#250, #251).

## [5.0.0] — 2026-11-16

### Added

- Consolidation pass after a session write (`[graph] consolidate`, `--consolidate`), on by default since 5.0.0 (see Changed). The judge reply is one JSON object; a fenced or wrapped object is read and prose is not (#182, #184).
- With consolidation on, a verdict a guard does not apply is counted by reason (`consolidate.dropped`, summed as `consolidate_drops`). Off, the bench report is unchanged (#186).

### Breaking

- The local-model path is removed. `num_ctx` and `api_style` are refused, and `provider = "ollama"` is refused. OpenAI-compatible HTTP requires `api_base`, `model`, and `OPENAI_API_KEY`, with no default endpoint or model.
- Rust API: `ApiStyle` is removed. `LlmSection` and `HttpConfig` lost `num_ctx`, `api_style`, and the local-model fields.
- The default extraction provider is grok. A config with no `provider` key uses grok. Set `provider = "claude-code"` to keep the previous default.

### Changed

- The measured consolidation stack is on unless `<key> = false`. A rewrite keeps that false and leaves a true value out. `recover_turns` stays off, because it makes extra model calls. A config that omits a key picks up the new default. The `--no-*` opt-outs are `bench writes` flags.
  - `consolidate` (`bench writes --no-consolidate`)
  - `consolidate_hold` (`bench writes --no-consolidate-hold`)
  - `drop_restatements` (`bench writes --no-drop-restatements`)
  - `consolidate_links` (`bench writes --no-consolidate-links`)
  - `consolidate_components` (`bench writes --no-consolidate-components`)
  - `ground_component_edges` (`bench writes --no-ground-component-edges`)
  - `consolidate_key_rename` (`bench writes --no-consolidate-key-rename`)
  - `consolidate_replaces_cue` (`bench writes --no-consolidate-replaces-cue`)
  - `known_facts_context` (`bench writes --no-known-facts-context`)
  - `consolidate_replaces_departure` (`bench writes --no-consolidate-replaces-departure`)
  - `known_key_binding` (`bench writes --no-known-key-binding`)
  - `consolidate_orphan_sweep` (`bench writes --no-consolidate-orphan-sweep`)
  - `consolidate_rule_fragments` (`bench writes --no-consolidate-rule-fragments`)
  - `consolidate_retire_component` (`bench writes --no-consolidate-retire-component`)

### Fixed

- The grok preset passes `--reasoning-effort low --no-subagents --disable-web-search --max-turns 1` and runs in an empty directory, because the default reasoning effort is too slow for extraction (#180).

## [4.8.0] — 2026-10-17

### Fixed

- MEMORY.md now reaches Claude Code sessions (#75). Before, nothing loaded
  it: the SessionStart hook printed EPHEMERAL.md only, and the rules template
  that claimed MEMORY.md was "auto-loaded" was never installed. `init` now
  writes `~/.claude/rules/recall-echo.md`, a memory file whose single `@`
  import is the store's `memory/MEMORY.md`. Claude Code inlines it whole on
  every startup, resume and `/clear`. The hook could not carry it: Claude Code
  inlines hook output only up to about 10,000 characters and replaces the
  rest with a preview and a file path.
  - The file is 0600, in a `rules/` directory created 0700. `init` warns
    when an existing `rules/` is writable by others or owned by another uid.
  - It is written only when the root, `memory/` and MEMORY.md are this
    user's alone: owned by them, writable by nobody else, and MEMORY.md a
    regular file rather than a symlink. Group-write is fine when the group is
    the user's private group (Ubuntu and Fedora, umask 0002). Each refusal
    prints the `chmod g-w,o-w` that fixes it. `init` creates `memory/` 0700
    and its files 0600 whatever the umask, and `status` reports a store that
    would be refused. A root with whitespace, control characters, a backslash
    or invisible format characters is refused too.
  - When the rules step is refused, or skipped for a pulse, a managed rules
    file that imports this store is removed, and `init` says so.
  - A file counts as managed when its first line starts with
    `<!-- recall-echo:managed`. A hand-written file is never touched; `init`
    says whether it already imports this MEMORY.md or prints the line to add.
    A symlink or FIFO at that path is never read or replaced.
- The SessionStart hook also fires on `/clear`, so a cleared session still
  gets the recent-session summaries.
- The rules template matches the 4.x layout. It used to point at
  `~/.claude/EPHEMERAL.md` and `~/.claude/conversations/` and describe
  checkpoint steps that `checkpoint` now does itself. It now also tells the
  model never to put secrets or `@` lines in MEMORY.md.

### Added

- `status`, `distill` and `init` warn when MEMORY.md carries `@` import
  lines. MEMORY.md is imported into every session, and Claude Code follows
  imports inside it.
- `init` and `status` report MEMORY.md's size in bytes and approximate
  tokens. `distill` suggests distilling above 25 KB as well as at 140 lines.
- `init` warns when a skipped or refused run leaves a managed rules file
  importing a different store's MEMORY.md, and leaves that file in place.

### Changed

- When Claude Code's built-in auto-memory is on, `init` asks once whether to
  turn it off, so there is one curated store. Enter or `y` writes
  `"autoMemoryEnabled": false` to `~/.claude/settings.json`; `n` or end of
  input leaves it on. `init` asks only when stdin and stderr are both
  terminals; otherwise it never changes the setting and prints a notice
  (this also applies to the provider menu). Notes already under
  `~/.claude/projects/*/memory/` are not moved.
- `init` reads settings.json once and writes it at most once, after every
  step. The bytes it replaces are kept as `settings.json.bak`. If the file
  changes while `init` is running, the new content is kept and the changes
  are applied to it again; if it is no longer valid JSON, nothing is written.
  The backup is owner-only and never written through a symlink. A
  settings.json that is a symlink, or becomes one during the prompt, is never
  replaced; `init` prints what to add instead.

### Upgrading

- Re-run `recall-echo init` to get the rules file and the new hook matcher.
- A hand-written `~/.claude/rules/recall-echo.md` (no
  `recall-echo:managed` first line) is left alone. To switch to the managed
  file, move yours aside and re-run `init`.
- Pulse-null pulses are unaffected. `init` writes no rules file and asks no
  auto-memory question for a root holding `pulse-null.toml`, or for a user
  whose home holds pulses (`~/pulse-null/<n>`, `~/pulse-null/pulses/<n>`,
  `~/pulse-null/entities/<n>` or `~/entity`), and says why. For such a user's
  own `~/.claude` it writes no user-level hooks either: they would fire for
  every pulse. `consume` prints exactly what it printed before.

## [4.7.0] — 2026-10-17

### Fixed

- Claude Code subagent runs are no longer archived as sessions (#74). On one
  install 156 of 251 archives were subagents: the capture sweep and `ingest`
  took every `*.jsonl` under `projects/`, including
  `<session>/subagents/agent-<id>.jsonl`. They crowded the five-slot
  EPHEMERAL.md window and entered the parent model's prompts into the graph
  as `user` evidence.
  - A transcript is a subagent's when its directory is `subagents`, or when
    the first entry carrying `isSidechain` has it `true` (a fork's
    transcript opens with an unflagged `fork-context-ref`). The read is
    bounded: 64 lines, blank ones included, and 256 KiB; only lines
    mentioning `"isSidechain"` are parsed, and an undecodable line is
    skipped rather than ending the read.
  - Discovery sets aside `subagents/` files by layout, unread. The flag is
    read only for transcripts not already archived, so finished sessions
    are not re-read on every sweep. Capture, `ingest` and
    `archive --all-unarchived` skip both kinds; the SessionEnd and
    PreCompact hooks decline them with one stderr line and exit 0.
  - Already-written subagent archives are left in place; pruning them is
    #76. EPHEMERAL.md clears itself within five real sessions.
- `archive --all-unarchived` writes into `--pulse-root`, `RECALL_ECHO_HOME`
  or the root `init` persisted, and never takes its store from the current
  directory, so a cloned repo that looks initialised cannot steer it. With
  none of those pinned it falls back to the legacy `~/.claude`, and says so
  on stderr. It names the store and why before writing. It used to write
  `~/.claude/conversations` unconditionally, which on a 4.x install failed
  with "conversations/ directory not found".
- Claude Code discovery reads regular files only: a FIFO or a link to a
  device named `*.jsonl` is skipped instead of hanging the sweep.

### Added

- `archive --all-unarchived --pulse-root <dir>` (alias `--entity-root`).
- Skipped subagent runs are counted: `Pending::subagents_skipped`,
  `CaptureReport::subagents_skipped`, shown by `ingest` and
  `archive --all-unarchived`. With `RECALL_ECHO_DEBUG` set, each skip is
  named on stderr with the signal that caught it.
- `jsonl::is_subagent_transcript`, `Transcript::is_sub_run`,
  `Transcript::discover_with_skipped` (both provided),
  `archive::archive_all_with` (returns `archive::BatchArchiveReport`,
  `#[non_exhaustive]`), `archive::archive_all_unarchived_at`,
  `checkpoint::run_with_hook_input`.

### Changed

- `capture::pending` checks the archive before the settle time: a live
  transcript whose session is already archived counts as a duplicate, not
  as active.
- **Source-breaking for struct literals:** `capture::Pending` and
  `capture::CaptureReport` gain a public `subagents_skipped` field. Both have
  only public fields and no `#[non_exhaustive]`, so code that builds either
  with a struct literal not ending in `..Default::default()` stops
  compiling. Field access and `Default` are unaffected. Both become
  `#[non_exhaustive]` in v5.

### Deprecated

- `archive::archive_all_with_base`: use `archive_all_with`, which takes the
  store and the transcripts separately.

## [4.6.2] — 2026-09-25

### Fixed

- Extraction no longer drops a whole chunk over one bad answer. Measured on a
  real 54-chunk archive (claude-code, sonnet): 3 of 54 first answers were
  rejected by 4.6.1 and contributed nothing — two with `"relationships": [[]]`
  (once followed by `.length ? null : null`), one with an entity typed
  `artifact`. Now 54 of 54 extract.
  - The answer is read with a real JSON parser from its first `{`: fences and
    prose around the object are ignored, and a `}` inside a string no longer
    ends it early.
  - Arrays are read element by element. A malformed element costs itself;
    `null`/`[]`/`{}` placeholders are skipped; an entity type outside the
    schema is kept as `concept`.
  - An unusable answer gets exactly one retry: a truncated answer is asked
    again as two halves of the chunk, anything else is asked again whole. If
    the retry fails too, the complete leading elements of a truncated answer
    are salvaged (the cut is closed and re-parsed — never guessed).
  - Warnings name the failure class (no JSON / truncated / invalid JSON /
    unexpected shape), the parser's position and the answer's size, instead
    of quoting its first 200 characters. A chunk recovered with loss is
    reported as `extraction chunk N (recovered): …`.
  - Calls that yielded nothing are billed: an archive whose every chunk
    failed reports what those calls cost.
- Dedup decisions wrapped in prose were rejected even when the JSON object in
  them was valid.
- Relationships are no longer lost to dedup. Replaying the same archive, 55
  of 395 extracted relationships failed with `entity not found` although 51
  of them named an entity the run had extracted; now 4 warnings remain, each
  for an endpoint no chunk ever extracted (`User`, `Rust`).
  - Every candidate name is recorded, case-folded, against the stored entity
    it resolved to — created, merged, or skipped as a duplicate — and
    relationship endpoints resolve through that before the store is asked.
    `synth` finds `Synth`; a skipped `Synth pulse` finds the `Synth` it
    duplicates.
  - An endpoint from an earlier archive is found in any case.
  - A relationship whose endpoints resolve to one entity is dropped.
  - The warning says whether the endpoint was never extracted or was
    extracted and failed dedup.
- Chunk answers are deduplicated in transcript order, not in the order the
  model finished them, so an archive resolves the same way on every run.

### Added

- `graph::extract::extract_chunk`, returning `ChunkExtraction` (result,
  usage, calls, recovery notes) or `ChunkFailure` (error, usage, calls).
  `extract_from_chunk` keeps its signature.
- `graph::llm_json`: `first_json_object`, `salvage_truncated`, `JsonFailure`.
- `ExtractionResult::element_count` and `ExtractionResult::append`.
- `graph::aliases::EntityAliases`, `GraphMemory::get_entity_ignoring_case`.

### Changed

- `dedup::ResolvedEntity::Skipped` carries the stored entity the candidate
  duplicates (`Skipped(Entity)`). A model-issued skip names no target; the
  nearest neighbour it was shown is taken.

## [4.6.1] — 2026-09-25

### Fixed

- Extraction finds `grok` in `~/.grok/bin`, where its official installer puts
  it. The installer only adds that directory to the shell's rc file, so a
  service or background process never had it on `PATH` and every extraction
  failed with "grok not found". The directory is searched for `grok` alone.
- A CLI provider that exits non-zero with nothing on stderr reports the first
  line of its stdout instead: `claude -p` says "Not logged in" there and
  nowhere else, and "exited 1:" alone could not be diagnosed.

### Added

- `archive_extract::extract_archive(memory_dir, log, &CliOverrides)` (feature
  `llm`): extract one archive with the provider `.recall-echo.toml`
  configures, in either graph mode, without handing recall-echo a model.
  For hosts that archive their own conversations (pulse-null) and so know
  when an archive needs extracting — `[graph] mode = "server"` has no daemon
  to do it in the background. One call is one attempt; it reports the tokens
  spent, skips an archive with nothing pending, and leaves an archive pending
  when every chunk failed.
- `CliOverrides` — how a host wants the CLI spawned: `command` (wins over
  `[llm.cli] command`, `*_BIN` and the search), `env` (the child's entire
  environment, for a host that allowlists what its agent CLI sees, login
  included) and `current_dir` (agent CLIs read project instructions and hooks
  from it). All `None` is exactly what `graph extract` does.
- `llm_provider::create_provider_with_overrides` and
  `GraphMemory::log_awaits_extraction`, which the above is built on.

The binary a CLI provider spawns can already be pinned in config, and still
wins over the search: `[llm.cli] command = "/home/you/.grok/bin/grok"`.

## [4.6.0] — 2026-09-25

The agent home recall-echo serves is now called a **pulse** (a pulse-null
pulse such as Echo or Synth). The knowledge-graph *entity* — what extraction
pulls out of conversations — is unchanged.

### Changed

- `--entity-root` is now `--pulse-root` on every command that takes it
  (`archive-session`, `checkpoint`, `config`, `mcp`, `what-do-you-know`,
  `graph`, `bench ingest|answer`). Positional roots (`init`, `status`,
  `distill`, `consume`, `dashboard`) are unchanged apart from their help text.
- `init` persists the root to `~/.config/recall-echo/pulse-root`
  (`$XDG_CONFIG_HOME` honoured) and writes `--pulse-root` into the Claude Code
  hooks and MCP registrations it installs. Re-running `init` rewrites plain
  `--entity-root` hooks in place; customised ones (`|| true`, wrappers) are
  reported and left alone.
- Archives written for a pulse-null session record the pulse as `pulse:` in
  their frontmatter.
- The pulse-null plugin's setup prompt key is `pulse_root`.
- Library: `paths::pulse_root`, `paths::pulse_root_described`,
  `paths::persisted_pulse_root`, `paths::hook_pulse_root`,
  `ConfigRoots::{pulse_root_file, persist_pulse_root}` and
  `RecallEcho::pulse_root` replace their `entity_*` names;
  `SessionMetadata::entity_name` is now `pulse_name`.

### Deprecated — still accepted

- `--entity-root`, as a hidden alias of `--pulse-root`.
- `~/.config/recall-echo/entity-root`, read when no `pulse-root` file exists
  (with a one-line stderr note, and `status` labels the root as coming from
  the legacy file). It is never written, and never deleted.
- The `entity:` frontmatter key, read as the pulse when no `pulse:` is present.
- The plugin config key `entity_root`.
- The library's `entity_*` functions and methods, as `#[deprecated]` wrappers.
