import { useEffect, useRef, useState } from "react";
import { api, message } from "../api";
import { useAction, useResource } from "../hooks";
import { ErrorNotice, Loading, PageTitle } from "../components/ui";
import type { ActivityEvent, ActivityFeed } from "../types";

const sources: Record<string, string> = {
  generation: "Story generation",
  "page-prompts": "Page prompts",
  "local-manga": "Local manga",
  manga: "Manga",
  render: "Image rendering",
  models: "Models",
  vision: "Vision",
  polish: "Polish",
  premise: "Premise",
  memory: "Story memory",
  api: "Requests",
  system: "System",
};
const rawSources = {
  app: "Application",
  llm: "Model calls",
  error: "Warnings & errors",
  comfyui: "ComfyUI",
  llama: "llama-server",
};
const time = (value: string) =>
  new Date(value).toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
const date = (value: string) => new Date(value).toLocaleString();

export function Logs({
  project,
  active,
}: {
  project: string;
  active: boolean;
}) {
  const [search, setSearch] = useState("");
  const [query, setQuery] = useState("");
  const [source, setSource] = useState("");
  const [level, setLevel] = useState("");
  const [scope, setScope] = useState("");
  const [paused, setPaused] = useState(false);
  const [tab, setTab] = useState<"events" | "raw">("events");
  const [rawSource, setRawSource] = useState("app");
  const [revision, setRevision] = useState(0);
  const [events, setEvents] = useState<ActivityEvent[]>([]);
  const [feed, setFeed] = useState<ActivityFeed>();
  const [before, setBefore] = useState<number | null>(null);
  const [more, setMore] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [updated, setUpdated] = useState("");
  const action = useAction();
  const lastQuery = useRef("");
  const historical = useRef(false);
  const [viewingOlder, setViewingOlder] = useState(false);
  const params = new URLSearchParams({
    ...(query ? { q: query } : {}),
    ...(source ? { source } : {}),
    ...(level ? { level } : {}),
    ...(scope ? { project: scope } : {}),
  });
  const url = `/api/activity?${params}`;
  const raw = useResource<{
    lines: string[];
    available: boolean;
    file: string;
    notice: string;
  }>(active && tab === "raw" ? `/api/activity/raw?source=${rawSource}` : null);
  const jobs = useResource<{
    jobs: {
      project: string;
      status: string;
      target_chapter: number | null;
      attempts: number;
      retry_at: number;
    }[];
  }>(active ? "/api/jobs" : null);
  useEffect(() => {
    const timer = setTimeout(() => setQuery(search), 250);
    return () => clearTimeout(timer);
  }, [search]);
  useEffect(() => {
    if (!active) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    if (lastQuery.current !== url) {
      setEvents([]);
      historical.current = false;
      setViewingOlder(false);
      setBefore(null);
      setMore(false);
    }
    lastQuery.current = url;
    const poll = async () => {
      setLoading(true);
      try {
        const data = await api<ActivityFeed>(url, {
          signal: controller.signal,
        });
        if (!controller.signal.aborted) {
          setFeed(data);
          if (!historical.current) {
            setEvents(data.events || []);
            setBefore(data.next_before);
            setMore(data.has_more);
          }
          setUpdated(data.server_time);
          setError("");
        }
      } catch (e) {
        if (!controller.signal.aborted) setError(message(e));
      } finally {
        if (!controller.signal.aborted) {
          setLoading(false);
          if (!paused) timer = setTimeout(poll, 2000);
        }
      }
    };
    void poll();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [active, url, paused, revision]);
  useEffect(() => {
    if (!active || paused || tab !== "raw") return;
    const timer = setTimeout(raw.reload, 2000);
    return () => clearTimeout(timer);
  }, [active, paused, tab, raw.data, raw.reload]);
  const older = () =>
    action.run(async () => {
      historical.current = true;
      const data = await api<ActivityFeed>(`${url}&before=${before}`);
      if (lastQuery.current !== url) return;
      setEvents(data.events);
      setViewingOlder(true);
      setBefore(data.next_before);
      setMore(data.has_more);
    });
  const operations = feed?.active || [];
  const savedJobs = (jobs.data?.jobs || []).filter((job) =>
    ["running", "retry"].includes(job.status),
  );
  return (
    <>
      <PageTitle eyebrow="Activity" title="Across the studio.">
        <div className="actions activity-actions">
          <button aria-pressed={paused} onClick={() => setPaused(!paused)}>
            {paused ? "Resume live updates" : "Pause live updates"}
          </button>
          <button
            onClick={() => {
              setRevision((n) => n + 1);
              jobs.reload();
              raw.reload();
            }}
          >
            Refresh
          </button>
          <a
            className="button"
            download
            href={`/api/activity/export?${params}&limit=5000`}
          >
            Download logs
          </a>
        </div>
      </PageTitle>
      <div className="activity-intro">
        <p>
          Every part of the system, with history that stays after you close this
          page.
        </p>
        <span className="activity-connection" role="status">
          <span className={`status-dot ${!paused && !error ? "busy" : ""}`} />
          {error
            ? "Connection interrupted"
            : paused
              ? "Live updates paused"
              : "Updating every 2 seconds"}
          {updated && <small>Last checked {time(updated)}</small>}
        </span>
      </div>
      <section className="activity-running" aria-label="Running operations">
        <div className="section-heading">
          <h2>
            Running now{" "}
            <span className="activity-count">{operations.length}</span>
          </h2>
          <span>
            {operations.length
              ? "Latest reported progress"
              : "No operations are currently running"}
          </span>
        </div>
        {operations.map((op) => (
          <article className="activity-operation" key={op.id}>
            <div>
              <span className="tag">{sources[op.source] || op.source}</span>
              <span className="muted">{op.project || "System"}</span>
            </div>
            <h3>{op.title}</h3>
            <p>{op.message}</p>
            <small className="muted">
              Started {time(new Date(op.started * 1000).toISOString())} · Last
              update {time(new Date(op.updated * 1000).toISOString())}
              {op.status === "stopping" ? " · Stopping after current step" : ""}
            </small>
            {Object.keys(op.details || {}).length > 0 && (
              <details>
                <summary>Progress details</summary>
                <pre className="prompt">
                  {JSON.stringify(op.details, null, 2)}
                </pre>
              </details>
            )}
          </article>
        ))}
      </section>
      <div className="activity-tabs" role="group" aria-label="Activity views">
        <button
          aria-pressed={tab === "events"}
          onClick={() => setTab("events")}
        >
          Event history
        </button>
        <button aria-pressed={tab === "raw"} onClick={() => setTab("raw")}>
          Diagnostic files
        </button>
        <span className="muted">
          {(feed?.counts?.warning || 0).toLocaleString()} warnings ·{" "}
          {(
            (feed?.counts?.error || 0) + (feed?.counts?.critical || 0)
          ).toLocaleString()}{" "}
          errors in saved history
        </span>
      </div>
      <ErrorNotice
        error={error || action.error}
        retry={() => setRevision((n) => n + 1)}
      />
      {tab === "events" ? (
        <>
          <div className="activity-filters">
            <label className="activity-search">
              Search events
              <input
                aria-label="Search system activity"
                type="search"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Find a message, model, agent or error…"
              />
            </label>
            <label>
              Project
              <select
                aria-label="Activity project"
                value={scope}
                onChange={(e) => setScope(e.target.value)}
              >
                <option value="">All projects + system</option>
                {[...new Set([project, ...(feed?.projects || [])])]
                  .filter(Boolean)
                  .map((name) => (
                    <option key={name} value={name}>
                      {name}
                    </option>
                  ))}
              </select>
            </label>
            <label>
              Source
              <select
                aria-label="Activity source"
                value={source}
                onChange={(e) => setSource(e.target.value)}
              >
                <option value="">All sources</option>
                {Object.entries(sources).map(([key, label]) => (
                  <option key={key} value={key}>
                    {label}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Level
              <select
                aria-label="Activity level"
                value={level}
                onChange={(e) => setLevel(e.target.value)}
              >
                <option value="">All levels</option>
                {["debug", "info", "warning", "error", "critical"].map(
                  (name) => (
                    <option key={name} value={name}>
                      {name}
                    </option>
                  ),
                )}
              </select>
            </label>
          </div>
          <div className="activity-history-heading">
            <h2>Event history</h2>
            <span className="muted">Newest first · {events.length} shown</span>
          </div>
          {loading && !events.length && <Loading />}
          <ol className="activity-events" aria-label="System events">
            {events.map((event) => (
              <li key={event.id}>
                <details className={`activity-event level-${event.level}`}>
                  <summary>
                    <time
                      title={date(event.timestamp)}
                      dateTime={event.timestamp}
                    >
                      {time(event.timestamp)}
                      <small>
                        {new Date(event.timestamp).toLocaleDateString()}
                      </small>
                    </time>
                    <span className="activity-event-meta">
                      <span className="activity-level">{event.level}</span>
                      <span>{sources[event.source] || event.source}</span>
                      <small>{event.project || "System"}</small>
                    </span>
                    <span className="activity-message">{event.message}</span>
                    <span className="activity-expand" aria-hidden="true">
                      +
                    </span>
                  </summary>
                  <div className="activity-event-details">
                    <p>
                      {date(event.timestamp)}
                      {event.operation &&
                        ` · Operation ${event.operation.slice(0, 8)}`}
                    </p>
                    <pre>{JSON.stringify(event.details, null, 2)}</pre>
                  </div>
                </details>
              </li>
            ))}
          </ol>
          {!loading && !events.length && (
            <div className="activity-empty">
              <h3>
                {query || source || level || scope
                  ? "No matching activity"
                  : "No activity has been recorded yet"}
              </h3>
              <p>
                {query || source || level || scope
                  ? "Try another source, level or search."
                  : "Start a task in the studio. Its progress and model calls will appear here."}
              </p>
            </div>
          )}
          <div className="actions">
            {more && (
              <button disabled={action.busy || !before} onClick={older}>
                Older events
              </button>
            )}
            {viewingOlder && (
              <button
                onClick={() => {
                  historical.current = false;
                  setViewingOlder(false);
                  setRevision((n) => n + 1);
                }}
              >
                Back to latest events
              </button>
            )}
          </div>
        </>
      ) : (
        <section aria-label="Diagnostic files">
          <div className="toolbar">
            <label>
              Log file
              <select
                aria-label="Diagnostic log file"
                value={rawSource}
                onChange={(e) => setRawSource(e.target.value)}
              >
                {Object.entries(rawSources).map(([key, name]) => (
                  <option key={key} value={key}>
                    {name}
                  </option>
                ))}
              </select>
            </label>
            <span className="muted">
              {raw.data?.file} · {raw.data?.notice}
            </span>
          </div>
          <ErrorNotice error={raw.error} retry={raw.reload} />
          <pre className="activity-raw" aria-label="Diagnostic log output">
            {raw.data?.lines?.join("\n") ||
              (raw.loading
                ? "Reading log…"
                : "This log file has no output yet.")}
          </pre>
        </section>
      )}
      <section className="activity-jobs" aria-label="Recoverable jobs">
        <div className="section-heading">
          <h2>Recoverable jobs</h2>
          <button onClick={jobs.reload}>Refresh jobs</button>
        </div>
        <ErrorNotice error={jobs.error} />
        {savedJobs.length ? (
          savedJobs.map((job) => (
            <div className="activity-job" key={job.project}>
              <strong>{job.project}</strong>
              <span>
                {job.status === "retry"
                  ? "Waiting to retry"
                  : "Running or awaiting recovery"}
              </span>
              <span>
                Target:{" "}
                {job.target_chapter
                  ? `chapter ${job.target_chapter}`
                  : "whole story"}{" "}
                · {job.attempts} retries
              </span>
              {job.status === "retry" && job.retry_at > 0 && (
                <time>
                  Retry after{" "}
                  {time(new Date(job.retry_at * 1000).toISOString())}
                </time>
              )}
            </div>
          ))
        ) : (
          <p className="muted">No story jobs are waiting for recovery.</p>
        )}
      </section>
    </>
  );
}
