# ADR 0033: Stop the local server after the last tab closes

Status: accepted

## Context

The owner asked for closing the browser or tab to stop the server (R07, R10). The page already tracks tabs through Gradio 6.30.0 load, status, and unload handlers. Its extra-tab warning expires silent tabs after 90 seconds, which is unsuitable for shutdown because browsers throttle background timers.

## Decision

Keep a separate set of connected sessions under the page's tab lock. Register sessions on load and status requests, and remove them on Gradio's unload event, which is driven by a disconnected heartbeat stream. Stop the local server eight seconds after the last known session disconnects. A reconnect cancels shutdown, allowing a normal refresh. Unknown and duplicate unloads do not start or postpone shutdown.

Poll this state in the main serving loop, close Gradio in its final cleanup, and return to the CLI's existing controller cleanup. Cancel the delayed browser opener at shutdown, and never reopen a tab deliberately closed during startup. Ctrl+C also closes the server. Do not shut down before any tab has connected, or while another session remains connected.

## Consequences

Closing the last tab frees the listening port and lets the CLI save pending drawing records and close its generator. An open drawing stays open on disk rather than acquiring a fabricated final capture. Temporary runs retain their existing deletion-on-exit behavior.

Shutdown depends on Gradio detecting the heartbeat disconnect. A lost network connection can count as closing a tab, and reconnecting after the grace period requires restarting the app. Silent or hidden tabs alone do not trigger shutdown. There is no new dependency or record format.

Offline tests cover multiple tabs, startup, refresh, silent tabs, repeated disconnects, and the serving cleanup. A local HTTP smoke check exercises a real Gradio heartbeat disconnect. Browser-window verification remains a separate manual check.
