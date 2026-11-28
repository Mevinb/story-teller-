import { useEffect, useRef, useState } from "react";
import { api, projectUrl, send, splitList } from "../api";
import { useAction, useResource } from "../hooks";
import {
  Empty,
  ErrorNotice,
  Field,
  Loading,
  PageTitle,
  useUi,
} from "../components/ui";
import {
  identityFields,
  lineTypes,
  panelAngles,
  panelShots,
  panelSizes,
  type CastEntry,
  type Chapter,
  type ComfyStatus,
  type ComfySettings,
  type LetteredPage,
  type MangaBatch,
  type RenderJob,
  type MangaChapter,
  type MangaLine,
  type MangaPage,
  type MangaPanel,
  type MangaStyle,
} from "../types";

type Tab = "storyboard" | "cast" | "style";
type EditOp = "update" | "insert" | "delete" | "move" | "reroll";
type Edit = (
  op: EditOp,
  page: number,
  panel: number,
  data?: Record<string, unknown>,
) => void;
type BubbleMove = (
  page: number,
  panel: number,
  line: number,
  pos: [number, number] | null,
) => void;
const MAX_PANELS = 8,
  MAX_LINES = 6;
const label = (key: string) => key.replaceAll("_", " ");
function Choice({
  name,
  value,
  options,
  onChange,
  none,
  missing = " (not in ComfyUI)",
}: {
  name: string;
  value: string;
  options: readonly string[];
  onChange: (value: string) => void;
  none?: string;
  missing?: string;
}) {
  const all = value && !options.includes(value) ? [value, ...options] : options;
  return (
    <Field label={name}>
      <select value={value} onChange={(e) => onChange(e.target.value)}>
        {none !== undefined && <option value="">{none}</option>}
        {all.map((o) => (
          <option key={o} value={o}>
            {o}
            {options.length && !options.includes(o) ? missing : ""}
          </option>
        ))}
      </select>
    </Field>
  );
}
function useCopy() {
  const ui = useUi();
  return async (text: string, what = "Prompt") => {
    await navigator.clipboard.writeText(text);
    ui.notify(`${what} copied.`);
  };
}
export function Manga({
  project,
  active,
  chapter: requested,
}: {
  project: string;
  active: boolean;
  chapter?: { number: number };
}) {
  const [tab, setTab] = useState<Tab>("storyboard");
  const overview = useResource<{ cast: CastEntry[]; style: MangaStyle }>(
    projectUrl(project, "/manga"),
  );
  const comfy = useResource<ComfyStatus>("/api/manga/comfy/status");
  useEffect(() => {
    if (active) overview.reload();
  }, [active, overview.reload]);
  return (
    <>
      <PageTitle eyebrow="Manga adaptation" title="From prose to panels." />
      <BatchPanel project={project} active={active} />
      <div className="segmented" role="group" aria-label="Manga sections">
        {(["storyboard", "cast", "style"] as const).map((t) => (
          <button key={t} aria-pressed={tab === t} onClick={() => setTab(t)}>
            {t === "cast" ? "Cast sheet" : t}
          </button>
        ))}
      </div>
      <ErrorNotice error={overview.error} retry={overview.reload} />
      <div hidden={tab !== "storyboard"}>
        <Storyboard
          project={project}
          active={active}
          requested={requested}
          missing={(overview.data?.cast || [])
            .filter((c) => !c.reference && !c.lora?.name)
            .map((c) => c.name)}
          castNames={(overview.data?.cast || []).map((c) => c.name)}
          engine={overview.data?.style.comfy.engine || "noobai"}
          comfy={comfy.data}
          reloadComfy={comfy.reload}
        />
      </div>
      {tab === "cast" && overview.data && (
        <Cast
          project={project}
          cast={overview.data.cast}
          loras={comfy.data?.loras || []}
          reload={overview.reload}
        />
      )}
      {tab === "style" && overview.data && (
        <StyleForm
          project={project}
          style={overview.data.style}
          comfy={comfy.data}
          reload={overview.reload}
        />
      )}
    </>
  );
}
const batchLabels: Record<MangaBatch["status"], string> = {
  idle: "Not started",
  running: "Running",
  stopping: "Stopping after this step",
  stopped: "Stopped",
  done: "Done",
  failed: "Stopped on an error",
};
function BatchPanel({ project, active }: { project: string; active: boolean }) {
  const url = projectUrl(project, "/manga/batch");
  const batch = useResource<{ batch: MangaBatch }>(url);
  const action = useAction();
  const state = batch.data?.batch;
  const live = state?.status === "running" || state?.status === "stopping";
  useEffect(() => {
    if (active) batch.reload();
  }, [active, batch.reload]);
  useEffect(() => {
    if (live) {
      const timer = setTimeout(batch.reload, 3000);
      return () => clearTimeout(timer);
    }
  }, [batch.data, batch.reload, live]);
  const act = (name: "start" | "stop") =>
    action.run(async () => {
      batch.setData(await send<{ batch: MangaBatch }>(url, { action: name }));
    });
  const resumable = state?.status === "stopped" || state?.status === "failed";
  return (
    <section className="panel batch-panel" aria-label="Make manga">
      <div className="section-heading">
        <h2>Make manga</h2>
        <span className={`tag batch-${state?.status || "idle"}`}>
          {batchLabels[state?.status || "idle"]}
        </span>
      </div>
      <p className="muted">
        Storyboards, renders and letters every chapter in order with this
        project&apos;s ComfyUI settings, starting ComfyUI if it isn&apos;t
        running. Stop lets the current page finish; Start picks up at the first
        page that isn&apos;t done yet.
      </p>
      {state && state.status !== "idle" && (
        <p role="status" className="batch-progress">
          {state.chapter
            ? `Chapter ${state.chapter}${state.chapters ? ` (${state.chapter_index ?? "?"} of ${state.chapters})` : ""}${state.page ? ` · page ${state.page}${state.pages ? ` of ${state.pages}` : ""}` : ""} · `
            : ""}
          {state.message} · {state.pages_done ?? 0} page
          {state.pages_done === 1 ? "" : "s"} done, {state.pages_rendered ?? 0}{" "}
          rendered this run
        </p>
      )}
      {state?.error && (
        <p role="alert" className="notice error">
          {state.error}
        </p>
      )}
      {!!state?.skipped?.length && (
        <details>
          <summary>Skipped chapters ({state.skipped.length})</summary>
          <ul>
            {state.skipped.map((s) => (
              <li key={s}>{s}</li>
            ))}
          </ul>
        </details>
      )}
      <ErrorNotice error={batch.error || action.error} retry={batch.reload} />
      <div className="actions">
        <button
          className="primary"
          disabled={!state || live || action.busy}
          onClick={() => act("start")}
        >
          {resumable ? "Resume making manga" : "Start making manga"}
        </button>
        <button
          disabled={state?.status !== "running" || action.busy}
          onClick={() => act("stop")}
        >
          Stop
        </button>
      </div>
    </section>
  );
}
function Storyboard({
  project,
  active,
  requested,
  missing,
  castNames,
  engine,
  comfy,
  reloadComfy,
}: {
  project: string;
  active: boolean;
  requested?: { number: number };
  missing: string[];
  castNames: string[];
  engine: ComfySettings["engine"];
  comfy?: ComfyStatus;
  reloadComfy: () => void;
}) {
  const list = useResource<{ chapters: Chapter[] }>(
    projectUrl(project, "/chapters"),
  );
  const [number, setNumber] = useState<number>();
  const [format, setFormat] = useState<"natural" | "tags">("natural");
  const [unit, setUnit] = useState<"page" | "panel">("page");
  const base = number ? projectUrl(project, `/manga/chapter/${number}`) : null;
  const board = useResource<MangaChapter>(base);
  const action = useAction(),
    renderAction = useAction(),
    editAction = useAction(),
    ui = useUi();
  useEffect(() => {
    if (requested) setNumber(requested.number);
  }, [requested]);
  useEffect(() => {
    if (!list.data) return;
    const chapters = list.data.chapters.filter((c) => c.status !== "writing");
    setNumber((n) =>
      chapters.some((c) => c.number === n) ? n : chapters[0]?.number,
    );
  }, [list.data]);
  useEffect(() => {
    if (active) {
      list.reload();
      board.reload();
    }
  }, [active, list.reload, board.reload]);
  useEffect(() => {
    if (board.data?.status === "generating") {
      const timer = setTimeout(board.reload, 2000);
      return () => clearTimeout(timer);
    }
  }, [board.data, board.reload]);
  const generating = board.data?.status === "generating";
  const pages = board.data?.pages || [],
    scenes = board.data?.scenes || [],
    warnings = board.data?.warnings || [];
  const renders = useResource<{
    reachable: boolean;
    jobs: RenderJob[];
    lettered?: LetteredPage[];
  }>(base && pages.length ? `${base}/render` : null);
  const jobs = renders.data?.jobs || [];
  const applyEdit = async (
    op: EditOp,
    page: number,
    panel: number,
    data: Record<string, unknown> = {},
  ) =>
    board.setData(
      await send<MangaChapter>(`${base}/edit`, { op, page, panel, ...data }),
    );
  const edit: Edit = (op, page, panel, data) =>
    editAction.run(async () => {
      await applyEdit(op, page, panel, data);
      renders.reload();
    });
  const letter = (page: number) =>
    editAction.run(async () => {
      await send(`${base}/lettered`, { page });
      renders.reload();
    });
  const moveBubble: BubbleMove = (page, panelNo, line, pos) =>
    editAction.run(async () => {
      const panel = pages.find((p) => p.number === page)!.panels[panelNo - 1];
      const dialogue = panel.dialogue.map((l, i) =>
        i !== line
          ? l
          : pos
            ? { ...l, pos }
            : { speaker: l.speaker, type: l.type, text: l.text },
      );
      await applyEdit("update", page, panelNo, { dialogue });
      await send(`${base}/lettered`, { page });
      renders.reload();
    });
  useEffect(() => {
    if (jobs.some((j) => j.status === "queued" || j.status === "running")) {
      const timer = setTimeout(renders.reload, 3000);
      return () => clearTimeout(timer);
    }
  }, [renders.data, renders.reload]);
  const render = (page: number, panel?: number) =>
    renderAction.run(async () => {
      await send(`${base}/render`, panel ? { page, panel } : { page });
      renders.reload();
    });
  const workflowUrl = (page: number, panel?: number) =>
    `${base}/workflow?page=${page}${panel ? `&panel=${panel}` : ""}`;
  const start = (scene?: number) =>
    action.run(async () => {
      if (
        pages.length &&
        !(await ui.confirm(
          `Regenerate ${scene === undefined ? "every page" : `scene ${scene + 1}`}? Hand edits to ${scene === undefined ? "these pages" : "its pages"} will be replaced.`,
        ))
      )
        return;
      await send(base!, scene === undefined ? {} : { scene });
      board.reload();
    });
  const exportUrl = (query: string) => `${base}/export?${query}`;
  if (list.data && !list.data.chapters.length)
    return (
      <Empty title="No chapters yet.">
        <p>Write a chapter first, then storyboard it as manga pages.</p>
      </Empty>
    );
  return (
    <section className="panel">
      <div className="toolbar manga-toolbar">
        <Field label="Chapter">
          <select
            value={number || ""}
            onChange={(e) => setNumber(Number(e.target.value))}
          >
            {list.data?.chapters
              .filter((c) => c.status !== "writing")
              .map((c) => (
                <option key={c.number} value={c.number}>
                  {c.title}
                </option>
              ))}
          </select>
        </Field>
        <button
          className="primary"
          disabled={!base || action.busy || generating}
          onClick={() => start()}
        >
          {generating
            ? "Storyboarding…"
            : pages.length
              ? "Regenerate pages"
              : "Generate manga pages"}
        </button>
      </div>
      <p className="muted">
        The model storyboards each scene once. Faces and bodies come from your
        cast sheet reference images; clothing, poses and staging come from the
        prose.
      </p>
      <ErrorNotice
        error={list.error || board.error || action.error}
        retry={board.reload}
      />
      {board.loading && !board.data && <Loading />}
      {board.data?.status === "failed" && (
        <p role="alert" className="notice error">
          {board.data.error || "Storyboarding failed. Try again."}
        </p>
      )}
      {!!missing.length && (
        <p className="notice">
          No reference image or LoRA yet for {missing.join(", ")}. Add one in
          the cast sheet to keep faces and bodies consistent.
        </p>
      )}
      {!!pages.length && (
        <div className="comfy-status" role="status">
          <span className={`status-dot ${comfy?.reachable ? "" : "offline"}`} />
          {comfy?.reachable
            ? `ComfyUI connected at ${comfy.url}`
            : `ComfyUI is not reachable${comfy?.url ? ` at ${comfy.url}` : ""}. Start it to render pages; workflows can still be downloaded.`}
          <button onClick={reloadComfy}>Check ComfyUI</button>
        </div>
      )}
      <ErrorNotice
        error={renders.error || renderAction.error || editAction.error}
      />
      {!!warnings.length && (
        <details>
          <summary>Notes ({warnings.length})</summary>
          <ul>
            {warnings.map((w) => (
              <li key={w}>{w}</li>
            ))}
          </ul>
        </details>
      )}
      {!!pages.length && (
        <>
          <div className="toolbar manga-toolbar">
            <div className="segmented" role="group" aria-label="Prompt format">
              <button
                aria-pressed={format === "natural"}
                onClick={() => setFormat("natural")}
              >
                Natural language
              </button>
              <button
                aria-pressed={format === "tags"}
                onClick={() => setFormat("tags")}
              >
                SD tags
              </button>
            </div>
            <div className="segmented" role="group" aria-label="Prompt unit">
              <button
                aria-pressed={unit === "page"}
                onClick={() => setUnit("page")}
              >
                Full pages
              </button>
              <button
                aria-pressed={unit === "panel"}
                onClick={() => setUnit("panel")}
              >
                Panels
              </button>
            </div>
            <div className="actions push-right">
              <a
                className="button"
                download
                href={exportUrl(`format=${format}&unit=${unit}`)}
              >
                Download prompts
              </a>
              <a className="button" download href={exportUrl("format=zip")}>
                Download bundle
              </a>
            </div>
          </div>
          <details>
            <summary>Scenes ({scenes.length})</summary>
            {scenes.map((s) => (
              <div className="manga-scene" key={s.index}>
                <p>
                  <strong>Scene {s.index + 1}</strong> · {s.pages} page
                  {s.pages === 1 ? "" : "s"} — <em>{s.excerpt}</em>
                </p>
                <button
                  disabled={action.busy || generating}
                  onClick={() => start(s.index)}
                >
                  Regenerate scene {s.index + 1}
                </button>
              </div>
            ))}
          </details>
          {pages.map((page) => (
            <PageCard
              key={page.number}
              page={page}
              format={format}
              unit={unit}
              engine={engine}
              castNames={castNames}
              jobs={jobs.filter((j) => j.page === page.number)}
              lettered={renders.data?.lettered?.find(
                (l) => l.page === page.number,
              )}
              busy={renderAction.busy}
              editing={editAction.busy || generating}
              render={render}
              edit={edit}
              letter={letter}
              moveBubble={moveBubble}
              workflowUrl={workflowUrl}
            />
          ))}
        </>
      )}
    </section>
  );
}
function RenderResult({ job, label }: { job?: RenderJob; label: string }) {
  if (!job) return null;
  return (
    <div className="render-result">
      <span className="tag">
        {label}: {job.status}
      </span>
      {job.stale && (
        <small className="muted"> Storyboard changed since this render.</small>
      )}
      {job.status === "failed" && <p role="alert">{job.error}</p>}
      {job.url && (
        <a href={job.url} target="_blank" rel="noreferrer">
          <img className="render-thumb" src={job.url} alt={`${label} render`} />
        </a>
      )}
    </div>
  );
}
const editable = (panel: MangaPanel) => ({
  size: panel.size,
  shot: panel.shot,
  angle: panel.angle,
  setting: panel.setting || "",
  lighting: panel.lighting || "",
  description: panel.description,
  extras: panel.extras || "",
  characters: panel.characters || [],
  dialogue: panel.dialogue,
});
type PanelDraft = ReturnType<typeof editable>;
function PanelRow({
  panel,
  page,
  count,
  castNames,
  busy,
  edit,
}: {
  panel: MangaPanel;
  page: number;
  count: number;
  castNames: string[];
  busy: boolean;
  edit: Edit;
}) {
  const [open, setOpen] = useState(false);
  const ui = useUi();
  const n = panel.index;
  return (
    <div className="panel-edit" aria-label={`Panel ${n} editor`} role="group">
      <div className="section-heading">
        <h4>Panel {n}</h4>
        <span>
          {panel.size} · {label(panel.shot)} ·{" "}
          {panel.seed === undefined ? "auto seed" : `seed ${panel.seed}`}
        </span>
      </div>
      {open ? (
        <PanelForm
          panel={panel}
          castNames={castNames}
          busy={busy}
          onCancel={() => setOpen(false)}
          onSave={(draft) => edit("update", page, n, draft)}
        />
      ) : (
        <>
          <p>{panel.description}</p>
          <div className="actions">
            <button disabled={busy} onClick={() => setOpen(true)}>
              Edit panel {n}
            </button>
            <button disabled={busy} onClick={() => edit("reroll", page, n)}>
              Reroll panel {n}
            </button>
            <button
              disabled={busy || n === 1}
              onClick={() => edit("move", page, n, { direction: "up" })}
            >
              Move panel {n} up
            </button>
            <button
              disabled={busy || n === count}
              onClick={() => edit("move", page, n, { direction: "down" })}
            >
              Move panel {n} down
            </button>
            <button
              disabled={busy || count >= MAX_PANELS}
              onClick={() => edit("insert", page, n)}
            >
              Add panel after {n}
            </button>
            <button
              className="danger"
              disabled={busy || count === 1}
              onClick={async () => {
                if (await ui.confirm(`Delete panel ${n} from page ${page}?`))
                  edit("delete", page, n);
              }}
            >
              Delete panel {n}
            </button>
          </div>
        </>
      )}
    </div>
  );
}
function PanelForm({
  panel,
  castNames,
  busy,
  onSave,
  onCancel,
}: {
  panel: MangaPanel;
  castNames: string[];
  busy: boolean;
  onSave: (draft: PanelDraft) => void;
  onCancel: () => void;
}) {
  const [draft, setDraft] = useState(() => editable(panel));
  const set = (patch: Partial<PanelDraft>) => setDraft({ ...draft, ...patch });
  const setLine = (i: number, patch: Partial<MangaLine>) =>
    set({
      dialogue: draft.dialogue.map((l, j) =>
        j === i ? { ...l, ...patch } : l,
      ),
    });
  const unused = castNames.filter(
    (name) => !draft.characters.some((c) => c.name === name),
  );
  const text = (key: "setting" | "lighting" | "extras", name: string) => (
    <Field label={name}>
      <input
        value={draft[key]}
        onChange={(e) => set({ [key]: e.target.value })}
      />
    </Field>
  );
  return (
    <form
      className="panel-form"
      aria-label={`Edit panel ${panel.index}`}
      onSubmit={(e) => {
        e.preventDefault();
        onSave(draft);
      }}
    >
      <div className="three-col">
        <Choice
          name="Size"
          value={draft.size}
          options={panelSizes}
          onChange={(size) => set({ size })}
        />
        <Choice
          name="Shot"
          value={draft.shot}
          options={panelShots}
          onChange={(shot) => set({ shot })}
        />
        <Choice
          name="Angle"
          value={draft.angle}
          options={panelAngles}
          onChange={(angle) => set({ angle })}
        />
      </div>
      <Field label="Description">
        <textarea
          value={draft.description}
          onChange={(e) => set({ description: e.target.value })}
        />
      </Field>
      <div className="three-col">
        {text("setting", "Setting")}
        {text("lighting", "Lighting")}
        {text("extras", "Background figures")}
      </div>
      <p className="muted">
        Faces, hair, eyes and build always come from the cast sheet, so those
        words are dropped from panel text.
      </p>
      {draft.characters.map((c, i) => (
        <fieldset key={c.name} className="panel-form-group">
          <legend>{c.name}</legend>
          <div className="two-col">
            {(["expression", "pose", "action", "outfit"] as const).map(
              (key) => (
                <Field key={key} label={`${c.name} ${key}`}>
                  <input
                    value={c[key]}
                    onChange={(e) =>
                      set({
                        characters: draft.characters.map((o, j) =>
                          j === i ? { ...o, [key]: e.target.value } : o,
                        ),
                      })
                    }
                  />
                </Field>
              ),
            )}
          </div>
          <button
            type="button"
            onClick={() =>
              set({ characters: draft.characters.filter((_, j) => j !== i) })
            }
          >
            Remove {c.name}
          </button>
        </fieldset>
      ))}
      {!!unused.length && (
        <Choice
          name="Add character"
          value=""
          options={unused}
          none="Choose a cast member"
          onChange={(name) =>
            name &&
            set({
              characters: [
                ...draft.characters,
                { name, expression: "", pose: "", action: "", outfit: "" },
              ],
            })
          }
        />
      )}
      {draft.dialogue.map((line, i) => (
        <fieldset key={i} className="panel-form-group">
          <legend>Line {i + 1}</legend>
          <div className="three-col">
            <Choice
              name={`Line ${i + 1} type`}
              value={line.type}
              options={lineTypes}
              onChange={(type) =>
                setLine(i, { type: type as MangaLine["type"] })
              }
            />
            <Choice
              name={`Line ${i + 1} speaker`}
              value={line.speaker}
              options={castNames}
              none="No speaker"
              missing=""
              onChange={(speaker) => setLine(i, { speaker })}
            />
            <Field label={`Line ${i + 1} text`}>
              <input
                value={line.text}
                onChange={(e) => setLine(i, { text: e.target.value })}
              />
            </Field>
          </div>
          <button
            type="button"
            onClick={() =>
              set({ dialogue: draft.dialogue.filter((_, j) => j !== i) })
            }
          >
            Remove line {i + 1}
          </button>
        </fieldset>
      ))}
      <div className="actions">
        <button
          type="button"
          disabled={draft.dialogue.length >= MAX_LINES}
          onClick={() =>
            set({
              dialogue: [
                ...draft.dialogue,
                { speaker: "", type: "speech", text: "" },
              ],
            })
          }
        >
          Add line
        </button>
        <button
          className="primary"
          disabled={busy || !draft.description.trim()}
        >
          Save panel {panel.index}
        </button>
        <button type="button" onClick={onCancel}>
          Cancel
        </button>
      </div>
    </form>
  );
}
function LetteredView({
  record,
  busy,
  onMove,
}: {
  record: LetteredPage;
  busy: boolean;
  onMove: (panel: number, line: number, pos: [number, number] | null) => void;
}) {
  const frame = useRef<HTMLDivElement>(null);
  const [drag, setDrag] = useState<{
    key: string;
    x0: number;
    y0: number;
    dx: number;
    dy: number;
  }>();
  const place = (
    b: LetteredPage["bubbles"][number],
    dx: number,
    dy: number,
  ) => {
    const p = record.panels[b.panel - 1];
    const clamp = (v: number) =>
      Math.round(Math.min(1, Math.max(0, v)) * 1000) / 1000;
    onMove(b.panel, b.line, [
      clamp((b.x + dx + b.w / 2 - p.x) / p.w),
      clamp((b.y + dy + b.h / 2 - p.y) / p.h),
    ]);
  };
  const nudges: Record<string, [number, number]> = {
    ArrowLeft: [-0.02, 0],
    ArrowRight: [0.02, 0],
    ArrowUp: [0, -0.02],
    ArrowDown: [0, 0.02],
  };
  return (
    <div className="lettered">
      {record.stale && (
        <p className="notice">
          The storyboard or renders changed since this page was lettered.
          Re-letter it to update.
        </p>
      )}
      {record.warnings.map((w) => (
        <p className="muted" key={w}>
          {w}
        </p>
      ))}
      <p className="muted">
        Drag a balloon (or focus it and use the arrow keys) to move it;
        double-click to place it automatically again.
      </p>
      <div className="lettered-frame" ref={frame}>
        <img
          src={record.url}
          alt={`Lettered page ${record.page}`}
          draggable={false}
        />
        {record.bubbles.map((b) => {
          const key = `${b.panel}:${b.line}`;
          const offset = drag?.key === key ? drag : undefined;
          return (
            <button
              key={key}
              type="button"
              className="bubble-handle"
              disabled={busy}
              aria-label={`Move panel ${b.panel} ${b.type} ${b.line + 1}`}
              style={{
                left: `${(b.x + (offset?.dx ?? 0)) * 100}%`,
                top: `${(b.y + (offset?.dy ?? 0)) * 100}%`,
                width: `${b.w * 100}%`,
                height: `${b.h * 100}%`,
              }}
              onPointerDown={(e) => {
                e.currentTarget.setPointerCapture(e.pointerId);
                setDrag({ key, x0: e.clientX, y0: e.clientY, dx: 0, dy: 0 });
              }}
              onPointerMove={(e) => {
                if (drag?.key !== key || !frame.current) return;
                const r = frame.current.getBoundingClientRect();
                setDrag({
                  ...drag,
                  dx: (e.clientX - drag.x0) / r.width,
                  dy: (e.clientY - drag.y0) / r.height,
                });
              }}
              onPointerUp={() => {
                if (
                  drag?.key === key &&
                  Math.abs(drag.dx) + Math.abs(drag.dy) > 0.004
                )
                  place(b, drag.dx, drag.dy);
                setDrag(undefined);
              }}
              onDoubleClick={() => onMove(b.panel, b.line, null)}
              onKeyDown={(e) => {
                if (!nudges[e.key]) return;
                e.preventDefault();
                place(b, ...nudges[e.key]);
              }}
            />
          );
        })}
      </div>
      <a className="button" download href={record.url}>
        Download lettered page
      </a>
    </div>
  );
}
function PageCard({
  page,
  format,
  unit,
  engine,
  castNames,
  jobs,
  lettered,
  busy,
  editing,
  render,
  edit,
  letter,
  moveBubble,
  workflowUrl,
}: {
  page: MangaPage;
  format: "natural" | "tags";
  unit: "page" | "panel";
  engine: ComfySettings["engine"];
  castNames: string[];
  jobs: RenderJob[];
  lettered?: LetteredPage;
  busy: boolean;
  editing: boolean;
  render: (page: number, panel?: number) => void;
  edit: Edit;
  letter: (page: number) => void;
  moveBubble: BubbleMove;
  workflowUrl: (page: number, panel?: number) => string;
}) {
  const copy = useCopy();
  const attached = page.references.filter((r) => r.has_reference);
  return (
    <article className="manga-page" aria-label={`Page ${page.number}`}>
      <div
        className="panel-diagram"
        role="img"
        aria-label={`Layout of page ${page.number}`}
      >
        {page.layout.boxes.map((b) => (
          <span
            key={b.panel}
            style={{
              left: `${b.x * 100}%`,
              top: `${b.y * 100}%`,
              width: `${b.w * 100}%`,
              height: `${b.h * 100}%`,
            }}
          >
            {b.panel}
          </span>
        ))}
      </div>
      <div className="manga-page-body">
        <div className="section-heading">
          <h3>Page {page.number}</h3>
          <span>
            Scene {page.scene + 1} · {page.panels.length} panels
          </span>
        </div>
        {!!page.references.length && (
          <div className="actions">
            {page.references.map((r) => (
              <span className="tag" key={r.name}>
                {r.has_reference ? `Image ${r.image}: ${r.name}` : r.name}
              </span>
            ))}
          </div>
        )}
        {format === "natural" && unit === "page" ? (
          <>
            {!!attached.length && (
              <p className="muted">
                Attach {attached.map((r) => r.name).join(", ")} reference images
                in this order.
              </p>
            )}
            <pre className="prompt">{page.natural}</pre>
            <button onClick={() => copy(page.natural)}>Copy page prompt</button>
          </>
        ) : (
          <>
            {format === "tags" && unit === "page" && (
              <p className="muted">
                SD renders panels separately: generate each panel below, then
                place them with the layout in the downloaded bundle.
              </p>
            )}
            {page.panels.map((panel) => {
              const text =
                format === "natural"
                  ? panel.natural
                  : `${panel.tags.positive}\nNegative prompt: ${panel.tags.negative}`;
              return (
                <div className="manga-panel" key={panel.index}>
                  <h4>
                    Panel {panel.index}{" "}
                    <span className="muted">
                      · {panel.size} · {label(panel.shot)} ·{" "}
                      {label(panel.angle)}
                    </span>
                  </h4>
                  <pre className="prompt">{text}</pre>
                  {format === "tags" && !!panel.tags.references.length && (
                    <small>
                      Identity reference (IP-Adapter / PuLID):{" "}
                      {panel.tags.references.map((r) => r.name).join(", ")}
                    </small>
                  )}
                  <div className="actions">
                    <button onClick={() => copy(text)}>
                      Copy panel {panel.index}
                    </button>
                  </div>
                </div>
              );
            })}
          </>
        )}
        {page.page_turn_hook && (
          <p className="muted">Page turn: {page.page_turn_hook}</p>
        )}
        <details>
          <summary>Edit panels</summary>
          <p className="muted">
            Edits keep the rest of the storyboard. Reroll picks a new seed for
            one panel; render it again afterwards.
          </p>
          {page.panels.map((panel) => (
            <PanelRow
              key={JSON.stringify([panel.index, editable(panel), panel.seed])}
              panel={panel}
              page={page.number}
              count={page.panels.length}
              castNames={castNames}
              busy={editing}
              edit={edit}
            />
          ))}
        </details>
        <div className="comfy-render">
          <h4>
            ComfyUI · {engine === "qwen" ? "Qwen Image 2.1" : "NoobAI-XL"}
          </h4>
          <div className="actions">
            <button disabled={busy} onClick={() => render(page.number)}>
              Render page {page.number} in ComfyUI
            </button>
            <a className="button" download href={workflowUrl(page.number)}>
              Page workflow
            </a>
          </div>
          <RenderResult
            job={jobs.find((j) => !j.panel)}
            label={`Page ${page.number}`}
          />
          <details>
            <summary>Render single panels</summary>
            {page.panels.map((panel) => (
              <div className="manga-panel" key={panel.index}>
                <div className="actions">
                  <button
                    disabled={busy}
                    onClick={() => render(page.number, panel.index)}
                  >
                    Render panel {panel.index}
                  </button>
                  <a
                    className="button"
                    download
                    href={workflowUrl(page.number, panel.index)}
                  >
                    Panel {panel.index} workflow
                  </a>
                </div>
                <RenderResult
                  job={jobs.find((j) => j.panel === panel.index)}
                  label={`Panel ${panel.index}`}
                />
              </div>
            ))}
          </details>
          <div className="actions">
            <button disabled={editing} onClick={() => letter(page.number)}>
              {lettered ? "Re-letter" : "Letter"} page {page.number}
            </button>
          </div>
          <p className="muted">
            Lettering assembles the page from the newest panel or page renders
            and draws the balloons, captions and SFX.
          </p>
          {lettered && (
            <LetteredView
              record={lettered}
              busy={editing}
              onMove={(panel, line, pos) =>
                moveBubble(page.number, panel, line, pos)
              }
            />
          )}
        </div>
        {page.lettering && (
          <details>
            <summary>Lettering script</summary>
            <pre className="prompt">{page.lettering}</pre>
            <button onClick={() => copy(page.lettering, "Lettering")}>
              Copy lettering
            </button>
          </details>
        )}
      </div>
    </article>
  );
}
function Cast({
  project,
  cast,
  loras,
  reload,
}: {
  project: string;
  cast: CastEntry[];
  loras: string[];
  reload: () => void;
}) {
  const [name, setName] = useState(""),
    [mode, setMode] = useState("auto");
  const action = useAction();
  return (
    <>
      <section className="panel">
        <p className="muted">
          Upload one clear reference image per character. Face, hair colour,
          eyes, skin, build and distinctive features are taken from it; the
          storyboard chooses clothing and poses for each scene. Review the
          extracted details below. The Qwen Image 2.1 render engine uses the
          reference image directly; for NoobAI-XL renders, pick each
          character&apos;s LoRA (trained for NoobAI or Illustrious).
        </p>
        <div className="toolbar manga-toolbar">
          <Field label="Vision backend for analysis">
            <select value={mode} onChange={(e) => setMode(e.target.value)}>
              {["auto", "local", "cloud"].map((m) => (
                <option key={m}>{m}</option>
              ))}
            </select>
          </Field>
          <form
            className="actions"
            onSubmit={(e) => {
              e.preventDefault();
              action.run(async () => {
                await send(
                  projectUrl(
                    project,
                    `/manga/cast/${encodeURIComponent(name.trim())}`,
                  ),
                  {},
                  "PUT",
                );
                setName("");
                reload();
              });
            }}
          >
            <Field label="Add a character">
              <input value={name} onChange={(e) => setName(e.target.value)} />
            </Field>
            <button disabled={!name.trim() || action.busy}>Add</button>
          </form>
        </div>
        <ErrorNotice error={action.error} />
      </section>
      {!cast.length && (
        <Empty title="No characters yet.">
          <p>Add characters to the story or to this cast sheet.</p>
        </Empty>
      )}
      <div className="cast-grid">
        {cast.map((entry) => (
          <CastCard
            key={`${entry.name}:${entry.reference}:${entry.analyzed_with}`}
            project={project}
            entry={entry}
            mode={mode}
            loras={loras}
            reload={reload}
          />
        ))}
      </div>
    </>
  );
}
function CastCard({
  project,
  entry,
  mode,
  loras,
  reload,
}: {
  project: string;
  entry: CastEntry;
  mode: string;
  loras: string[];
  reload: () => void;
}) {
  const url = projectUrl(
    project,
    `/manga/cast/${encodeURIComponent(entry.name)}`,
  );
  const [identity, setIdentity] = useState(entry.identity),
    [tags, setTags] = useState(entry.identity_tags.join(", ")),
    [notes, setNotes] = useState(entry.notes),
    [lora, setLora] = useState(entry.lora),
    [version, setVersion] = useState(0);
  const action = useAction(),
    ui = useUi();
  return (
    <article className="panel cast-card" aria-label={`Cast: ${entry.name}`}>
      <div className="section-heading">
        <h2>{entry.name}</h2>
        {entry.analyzed_with && (
          <span>Analyzed with {entry.analyzed_with}</span>
        )}
      </div>
      {entry.reference ? (
        <img
          className="cast-ref"
          src={`${url}/reference?v=${encodeURIComponent(entry.reference)}-${version}`}
          alt={`${entry.name} reference`}
        />
      ) : (
        <p className="muted">No reference image.</p>
      )}
      <Field label={entry.reference ? "Replace image" : "Reference image"}>
        <input
          type="file"
          accept="image/png,image/jpeg,image/webp"
          disabled={action.busy}
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (!file) return;
            action.run(async () => {
              const form = new FormData();
              form.append("image", file);
              form.append("mode", mode);
              const result = await api<{ warning: string }>(
                `${url}/reference`,
                { method: "POST", body: form },
              );
              ui.notify(result.warning || "Reference analyzed.");
              setVersion((v) => v + 1);
              reload();
            });
          }}
        />
      </Field>
      {action.busy && <Loading />}
      <div className="two-col">
        {identityFields.map((key) => (
          <Field key={key} label={label(key)}>
            <input
              value={identity[key] || ""}
              onChange={(e) =>
                setIdentity({ ...identity, [key]: e.target.value })
              }
            />
          </Field>
        ))}
      </div>
      <Field label="Identity tags (SD), separated by commas">
        <input value={tags} onChange={(e) => setTags(e.target.value)} />
      </Field>
      <Field label="Identity notes">
        <textarea value={notes} onChange={(e) => setNotes(e.target.value)} />
      </Field>
      <div className="three-col">
        <Choice
          name="ComfyUI LoRA"
          value={lora.name}
          options={loras}
          none="No LoRA"
          onChange={(name) => setLora({ ...lora, name })}
        />
        <Field label="LoRA strength">
          <input
            type="number"
            min={0}
            max={2}
            step={0.05}
            value={lora.strength}
            onChange={(e) =>
              setLora({ ...lora, strength: Number(e.target.value) })
            }
          />
        </Field>
        <Field label="LoRA trigger word">
          <input
            value={lora.trigger}
            onChange={(e) => setLora({ ...lora, trigger: e.target.value })}
          />
        </Field>
      </div>
      <ErrorNotice error={action.error} />
      <div className="actions">
        <button
          className="primary"
          disabled={action.busy}
          onClick={() =>
            action.run(async () => {
              await send(
                url,
                { identity, identity_tags: splitList(tags), notes, lora },
                "PUT",
              );
              ui.notify(`${entry.name} saved.`);
              reload();
            })
          }
        >
          Save {entry.name}
        </button>
        <button
          className="danger"
          disabled={action.busy}
          onClick={() =>
            action.run(async () => {
              if (
                await ui.confirm(
                  `Clear ${entry.name}'s reference image and identity details?`,
                )
              ) {
                await send(url, undefined, "DELETE");
                reload();
              }
            })
          }
        >
          Clear entry
        </button>
      </div>
    </article>
  );
}
function StyleForm({
  project,
  style,
  comfy,
  reload,
}: {
  project: string;
  style: MangaStyle;
  comfy?: ComfyStatus;
  reload: () => void;
}) {
  const [draft, setDraft] = useState(style);
  const action = useAction(),
    ui = useUi();
  const set = (patch: Partial<MangaStyle>) => setDraft({ ...draft, ...patch });
  const setComfy = (patch: Partial<ComfySettings>) =>
    setDraft({ ...draft, comfy: { ...draft.comfy, ...patch } });
  const number = (key: keyof ComfySettings, name: string, step = 1) => (
    <Field label={name}>
      <input
        type="number"
        step={step}
        value={draft.comfy[key]}
        onChange={(e) => setComfy({ [key]: Number(e.target.value) })}
      />
    </Field>
  );
  return (
    <section className="panel narrow">
      <p className="muted">
        Style changes apply to prompts instantly; no new storyboard is needed.
      </p>
      <div className="two-col">
        <Field label="Colour">
          <select
            value={draft.color}
            onChange={(e) =>
              set({ color: e.target.value as MangaStyle["color"] })
            }
          >
            <option value="bw">Black & white, screentone</option>
            <option value="color">Full colour</option>
          </select>
        </Field>
        <Field label="Reading direction">
          <select
            value={draft.reading}
            onChange={(e) =>
              set({ reading: e.target.value as MangaStyle["reading"] })
            }
          >
            <option value="rtl">Right to left (manga)</option>
            <option value="ltr">Left to right</option>
          </select>
        </Field>
        <Field label="Page aspect ratio">
          <input
            value={draft.aspect}
            onChange={(e) => set({ aspect: e.target.value })}
          />
        </Field>
        <Field label="Target panels per page">
          <input
            type="number"
            min={1}
            max={8}
            value={draft.panels_per_page}
            onChange={(e) => set({ panels_per_page: Number(e.target.value) })}
          />
        </Field>
      </div>
      <Field label="Art style (natural-language prompts)">
        <textarea
          value={draft.art_style}
          onChange={(e) => set({ art_style: e.target.value })}
        />
      </Field>
      <Field label="Style tags (SD prompts)">
        <input
          value={draft.style_tags}
          onChange={(e) => set({ style_tags: e.target.value })}
        />
      </Field>
      <Field label="Negative prompt (SD prompts)">
        <textarea
          value={draft.negative}
          onChange={(e) => set({ negative: e.target.value })}
        />
      </Field>
      <h2>Lettering</h2>
      <div className="two-col">
        <Field label="Lettering font file (.ttf/.otf, blank for default)">
          <input
            value={draft.letter_font}
            onChange={(e) => set({ letter_font: e.target.value })}
          />
        </Field>
        <Field label="Lettering size">
          <input
            type="number"
            min={0.5}
            max={2}
            step={0.05}
            value={draft.letter_size}
            onChange={(e) => set({ letter_size: Number(e.target.value) })}
          />
        </Field>
      </div>
      <h2>ComfyUI</h2>
      <p className="muted">
        {comfy?.reachable
          ? `Connected to ${comfy.url}.`
          : `ComfyUI is not reachable${comfy?.url ? ` at ${comfy.url}` : ""}; lists below show saved values only. Change the address in Settings (COMFYUI_URL).`}{" "}
        Speech bubbles are left out of renders; letter pages afterwards.
      </p>
      <Field label="Render engine">
        <select
          value={draft.comfy.engine}
          onChange={(e) =>
            setComfy({ engine: e.target.value as ComfySettings["engine"] })
          }
        >
          <option value="noobai">NoobAI-XL (identity from cast LoRAs)</option>
          <option value="qwen">
            Qwen Image 2.1 (identity from reference images)
          </option>
        </select>
      </Field>
      {draft.comfy.engine === "qwen" ? (
        <>
          <p className="muted">
            Each panel sends its characters&apos; reference images to Qwen Image
            2.1 as &lt;image1&gt;, &lt;image2&gt;… and they are uploaded to
            ComfyUI automatically. .gguf models need the ComfyUI-GGUF nodes.
            Keep CFG at 1 for the official setup.
          </p>
          <div className="two-col">
            <Choice
              name="Qwen diffusion model"
              value={draft.comfy.qwen_unet}
              options={comfy?.unets || []}
              onChange={(qwen_unet) => setComfy({ qwen_unet })}
            />
            <Choice
              name="Qwen text encoder"
              value={draft.comfy.qwen_clip}
              options={comfy?.clips || []}
              onChange={(qwen_clip) => setComfy({ qwen_clip })}
            />
            <Choice
              name="Qwen VAE"
              value={draft.comfy.qwen_vae}
              options={comfy?.vaes || []}
              onChange={(qwen_vae) => setComfy({ qwen_vae })}
            />
            <Choice
              name="Qwen sampler"
              value={draft.comfy.qwen_sampler}
              options={comfy?.samplers || []}
              onChange={(qwen_sampler) => setComfy({ qwen_sampler })}
            />
            <Choice
              name="Qwen scheduler"
              value={draft.comfy.qwen_scheduler}
              options={comfy?.schedulers || []}
              onChange={(qwen_scheduler) => setComfy({ qwen_scheduler })}
            />
            {number("qwen_steps", "Qwen steps")}
            {number("qwen_cfg", "Qwen CFG", 0.1)}
            {number("qwen_resolution", "Reference resolution (px)", 32)}
          </div>
        </>
      ) : (
        <>
          <p className="muted">
            NoobAI quality tags and its recommended negative prompt are added
            automatically.
          </p>
          <div className="two-col">
            <Choice
              name="Checkpoint"
              value={draft.comfy.checkpoint}
              options={comfy?.checkpoints || []}
              onChange={(checkpoint) => setComfy({ checkpoint })}
            />
            <Choice
              name="Sampler"
              value={draft.comfy.sampler}
              options={comfy?.samplers || []}
              onChange={(sampler) => setComfy({ sampler })}
            />
            <Choice
              name="Scheduler"
              value={draft.comfy.scheduler}
              options={comfy?.schedulers || []}
              onChange={(scheduler) => setComfy({ scheduler })}
            />
            {number("steps", "Steps")}
            {number("cfg", "CFG", 0.1)}
          </div>
        </>
      )}
      <div className="two-col">
        {number("seed_offset", "Seed offset")}
        {number("page_width", "Page width (px)")}
        {number("page_height", "Page height (px)")}
        {number("border", "Panel border (px)")}
        {number("gutter", "Gutter (px)")}
      </div>
      <ErrorNotice error={action.error} />
      <div className="actions">
        <button
          className="primary"
          disabled={action.busy}
          onClick={() =>
            action.run(async () => {
              const result = await send<{ style: MangaStyle }>(
                projectUrl(project, "/manga/style"),
                draft,
                "PUT",
              );
              setDraft(result.style);
              ui.notify("Manga style saved.");
              reload();
            })
          }
        >
          Save style
        </button>
      </div>
    </section>
  );
}
