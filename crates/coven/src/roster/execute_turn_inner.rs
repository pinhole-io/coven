use super::bot::{TurnExecParams, truncate_chat_before_user};
use super::wake::turn_messages_from_transcript;
use super::*;

impl BotRoster {
    pub(super) async fn execute_turn_inner(
        &self,
        params: TurnExecParams<'_>,
    ) -> Result<BotTurnOutcome> {
        let TurnExecParams {
            spec,
            thread_id,
            user_text,
            unattended,
            approval_override,
            callbacks_override,
            resume_user,
            cancel,
        } = params;
        let bot_id = spec.id.clone();

        if let Some(user_index) = resume_user {
            self.store
                .truncate_thread_before_user(&bot_id, thread_id, user_index)
                .await?;
            self.live_loops
                .lock()
                .await
                .remove(&(bot_id.clone(), thread_id.to_owned()));
        }

        // Load prior transcript (preferring in-memory 3-screenshot sliding window; falling back to SQLite scrubbed rows).
        let mut prior_transcript = {
            let live = self.live_transcripts.lock().await;
            live.get(&(bot_id.clone(), thread_id.to_owned())).cloned()
        };
        let mut prior_transcript = match prior_transcript.take() {
            Some(mut cached) => {
                prune_inline_screenshots(&mut cached, DEFAULT_KEEP_LATEST_SCREENSHOTS);
                cached
            }
            None => {
                self.store
                    .load_thread_transcript(&bot_id, thread_id)
                    .await?
            }
        };
        prune_inline_screenshots(&mut prior_transcript, DEFAULT_KEEP_LATEST_SCREENSHOTS);
        if let Some(user_index) = resume_user {
            truncate_chat_before_user(&mut prior_transcript, user_index);
            self.live_transcripts.lock().await.insert(
                (bot_id.clone(), thread_id.to_owned()),
                prior_transcript.clone(),
            );
        }
        let prior_history = turn_messages_from_transcript(&prior_transcript);
        let prior_loop = if resume_user.is_some() {
            None
        } else {
            self.live_loops
                .lock()
                .await
                .get(&(bot_id.clone(), thread_id.to_owned()))
                .cloned()
        };

        let sleep_slot = SleepSlot::new();
        let screenshots = ScreenshotQueue::new();
        let vm_provider = self.vm_manager.provider_for(spec.clone());

        let has_custom_callbacks = callbacks_override.is_some();
        let inner_approval =
            approval_override.unwrap_or_else(|| Arc::clone(&self.default_approval));
        let inner_callbacks = if unattended && callbacks_override.is_none() {
            Arc::new(UnattendedCallbacks) as Arc<dyn BotHostCallbacks>
        } else {
            callbacks_override.unwrap_or_else(|| Arc::clone(&self.default_callbacks))
        };

        let approval: Arc<dyn ApprovalSink> = Arc::new(RosterApprovalSink {
            bot_id: bot_id.clone(),
            store: self.store.clone(),
            inner: inner_approval,
            event_tx: self.event_tx.clone(),
            unattended,
        });
        let callbacks: Arc<dyn BotHostCallbacks> = Arc::new(RosterHostCallbacks {
            bot_id: bot_id.clone(),
            store: self.store.clone(),
            vm_manager: Arc::clone(&self.vm_manager),
            inner: inner_callbacks,
            has_custom_callbacks,
            unattended,
            event_tx: self.event_tx.clone(),
        });

        let model = spec
            .model
            .as_deref()
            .unwrap_or(&self.config.default_model)
            .to_owned();
        let thinking = spec
            .thinking
            .as_deref()
            .unwrap_or(&self.config.default_thinking)
            .to_owned();

        let tools = ToolRegistry::new();
        register_autonomy_tools(&tools, sleep_slot.clone(), Arc::clone(&callbacks))
            .await
            .map_err(|err| CovenError::Turn(err.to_string()))?;

        if spec.vm_mode.supports_coding() {
            register_coding_tools(
                &tools,
                CodingToolsConfig {
                    vm: Arc::clone(&vm_provider),
                    approval: Arc::clone(&approval),
                    host_worktree_dir: spec.worktree_path.clone(),
                },
            )
            .await
            .map_err(|err| CovenError::Turn(err.to_string()))?;
        }

        if spec.vm_mode.supports_browser_desktop() {
            let mut chat_opts = ChatOptions::new(&self.base_url, "", &model);
            chat_opts.provider_credentials = Some(Arc::new(self.snapshot_credentials()));
            let llm_ctx = ToolLlmContext {
                http: self.http.clone(),
                hooks: self.completer.hooks_handle(),
                guardrails: self.completer.guardrails_handle(),
                options: chat_opts,
            };
            register_browser_dom_tools(
                &tools,
                BrowserToolsConfig {
                    vm: Arc::clone(&vm_provider),
                    http: self.http.clone(),
                    approval: Arc::clone(&approval),
                    lockbox: self.lockbox.clone(),
                    credential_aliases: spec.credential_aliases.clone(),
                    llm_context: Some(llm_ctx),
                    cancel: cancel.clone(),
                    search_config: search_config_from_env().unwrap_or_default(),
                    limits: CharlotteToolLimits::default(),
                },
            )
            .await
            .map_err(|err| CovenError::Turn(err.to_string()))?;

            if spec.vm_mode == VmMode::Hybrid {
                register_desktop_tools(
                    &tools,
                    Arc::clone(&vm_provider),
                    screenshots.clone(),
                    Some(Arc::clone(&approval)),
                    Arc::clone(&callbacks),
                    cancel.clone(),
                )
                .await
                .map_err(|err| CovenError::Turn(err.to_string()))?;
            } else {
                register_takeover_tool(
                    &tools,
                    Arc::clone(&vm_provider),
                    Some(Arc::clone(&approval)),
                    Arc::clone(&callbacks),
                    cancel.clone(),
                )
                .await
                .map_err(|err| CovenError::Turn(err.to_string()))?;
            }
        }

        // Optional `porque` memory retrieval under disjoint `AgentScope::Bot(bot_id)`.
        // A missing System One client, embedder, or store must not stall the bot turn.
        let porque_session_id = porque_session_uuid(&bot_id, thread_id);
        let porque_scope = bot_id.porque_scope()?;
        let modality = if unattended { "wake" } else { "text" };
        let porque_packet = if let Some(porque_state) = &self.porque {
            match porque_state
                .turn_engine
                .ensure_session(
                    &porque_scope,
                    porque_session_id,
                    serde_json::json!({
                        "bot_id": bot_id.as_str(),
                        "thread_id": thread_id,
                    }),
                )
                .await
            {
                Ok(_) => match porque_state
                    .turn_engine
                    .prepare_turn_context(
                        &porque_scope,
                        porque_session_id,
                        user_text,
                        modality,
                        None,
                        &[],
                        &[],
                    )
                    .await
                {
                    Ok(packet) => Some(packet),
                    Err(err) => {
                        tracing::warn!(
                            bot_id = %bot_id,
                            error = %err,
                            "porque memory retrieval failed"
                        );
                        None
                    }
                },
                Err(err) => {
                    tracing::warn!(
                        bot_id = %bot_id,
                        error = %err,
                        "porque session ensure failed"
                    );
                    None
                }
            }
        } else {
            None
        };

        let stable = build_stable_blocks(spec, self.lockbox.as_deref());
        let volatile = build_volatile_blocks(
            porque_packet
                .as_ref()
                .map(|pkt| pkt.dynamic_prompt_md.as_str()),
            unattended,
        );

        let creds_snapshot = self.snapshot_credentials();
        let use_multi_lane =
            !self.config.force_sole_driver && creds_snapshot.has_key(ProviderId::TypeSafe);
        let drivers = if use_multi_lane {
            build_multi_lane_drivers(self.config.max_tool_rounds)
        } else {
            build_sole_tool_driver(spec.vm_mode, self.config.max_tool_rounds)
        };
        let workflows = build_coven_workflows(self.config.max_tool_rounds);
        let verifiers = VerifierRegistry::with_builtins();
        let agent_spec = agent_spec_for_mode(spec.vm_mode);

        let mut recorded_entries = vec![TranscriptEntry {
            role: TranscriptRole::User,
            content: user_text.to_owned(),
            tool_name: None,
            tool_ok: None,
            created_at_unix: now_unix(),
        }];

        let event_tx = self.event_tx.clone();
        let stream_bot_id = bot_id.clone();
        let run_outcome = AgentRunner::run(
            &self.completer,
            TurnInput {
                spec: agent_spec,
                drivers: &drivers,
                workflows: &workflows,
                verifiers: &verifiers,
                tools: &tools,
                history: &prior_history,
                transcript: &prior_transcript,
                user_text,
                stable: &stable,
                volatile: &volatile,
                cancel: cancel.clone(),
                single: true,
                unattended,
                server_rounds: self.config.max_tool_rounds,
                swarm_steps: self.config.max_tool_rounds,
                model: &model,
                thinking: &thinking,
                temperature: None,
                steering: Some(screenshots.round_boundary(DEFAULT_KEEP_LATEST_SCREENSHOTS)),
                loop_state: prior_loop,
                engineering: true,
                resume_user,
            },
            |piece| match piece {
                StreamPiece::Text(delta) => {
                    let _ = event_tx.send(BotTurnEvent::TextDelta {
                        bot_id: stream_bot_id.clone(),
                        delta,
                    });
                }
                StreamPiece::Reasoning(delta) => {
                    let _ = event_tx.send(BotTurnEvent::ReasoningDelta {
                        bot_id: stream_bot_id.clone(),
                        delta,
                    });
                }
                StreamPiece::Tool(tool_piece) => match tool_piece.point {
                    ToolPoint::Call => {
                        let _ = event_tx.send(BotTurnEvent::ToolCallStarted {
                            bot_id: stream_bot_id.clone(),
                            call_id: tool_piece.call_id,
                            tool_name: tool_piece.name,
                            arguments: tool_piece.arguments,
                        });
                    }
                    ToolPoint::Result | ToolPoint::Blocked => {
                        let ok = matches!(tool_piece.point, ToolPoint::Result) && tool_piece.ok;
                        recorded_entries.push(TranscriptEntry {
                            role: TranscriptRole::Tool,
                            content: if ok {
                                tool_piece.result.clone()
                            } else {
                                tool_piece.error.clone()
                            },
                            tool_name: Some(tool_piece.name.clone()),
                            tool_ok: Some(ok),
                            created_at_unix: now_unix(),
                        });
                        let _ = event_tx.send(BotTurnEvent::ToolCallFinished {
                            bot_id: stream_bot_id.clone(),
                            call_id: tool_piece.call_id,
                            tool_name: tool_piece.name,
                            ok,
                            result: tool_piece.result,
                            error: tool_piece.error,
                        });
                    }
                },
            },
        )
        .await
        .map_err(|err| match err {
            TurnError::Cancelled => CovenError::Cancelled,
            TurnError::Prompt(reason) => CovenError::Turn(reason.to_owned()),
            TurnError::Failed(reason) => CovenError::Turn(sanitize_error_message(&reason)),
        })?;

        recorded_entries.push(TranscriptEntry {
            role: TranscriptRole::Assistant,
            content: run_outcome.reply.clone(),
            tool_name: None,
            tool_ok: None,
            created_at_unix: now_unix(),
        });

        // Sliding-window prune live transcript to latest 3 inline screenshots, then scrub all base64 for SQLite.
        let mut live_transcript = run_outcome.transcript;
        prune_inline_screenshots(&mut live_transcript, DEFAULT_KEEP_LATEST_SCREENSHOTS);

        self.store
            .save_turn_transcript(
                &bot_id,
                thread_id,
                &spec.name,
                &recorded_entries,
                &live_transcript,
            )
            .await?;

        self.live_transcripts.lock().await.insert(
            (bot_id.clone(), thread_id.to_owned()),
            live_transcript.clone(),
        );
        self.live_loops.lock().await.insert(
            (bot_id.clone(), thread_id.to_owned()),
            run_outcome.loop_state,
        );

        if let (Some(porque_state), Some(pkt)) = (&self.porque, porque_packet.as_ref())
            && let Err(err) = porque_state
                .turn_engine
                .persist_external_turn(
                    &porque_scope,
                    porque_session_id,
                    bot_id.as_str(),
                    user_text,
                    &run_outcome.reply,
                    modality,
                    pkt,
                )
                .await
        {
            tracing::warn!(
                bot_id = %bot_id,
                error = %err,
                "porque memory persist failed"
            );
        }

        let sleep_directive = sleep_slot.take();
        let (final_presence, long_sleep) = match &sleep_directive {
            Some(directive) => {
                self.store
                    .schedule_wake(&bot_id, directive.wake_unix, &directive.note)
                    .await?;
                let now = now_unix();
                let delay = directive.wake_unix.saturating_sub(now);
                let is_long = delay >= self.config.long_sleep_threshold_secs;
                (
                    BotPresence::Sleeping {
                        wake_unix: directive.wake_unix,
                        note: directive.note.clone(),
                    },
                    is_long,
                )
            }
            None => {
                self.store.cancel_wake(&bot_id).await?;
                (BotPresence::Idle, false)
            }
        };

        self.vm_manager.park_after_turn(&bot_id, long_sleep).await?;
        self.set_and_emit_presence(&bot_id, final_presence.clone())
            .await?;

        let _ = self.event_tx.send(BotTurnEvent::TurnFinished {
            bot_id,
            thread_id: thread_id.to_owned(),
            lane: run_outcome.lane.clone(),
            reply: run_outcome.reply.clone(),
        });

        Ok(BotTurnOutcome {
            reply: run_outcome.reply,
            reasoning: run_outcome.reasoning,
            lane: run_outcome.lane,
            workflow_id: run_outcome.workflow_id,
            sleep: sleep_directive,
            presence: final_presence,
            live_transcript,
            usage: run_outcome.usage,
        })
    }
}
