import { useEffect, useState } from "react";
import { api, projectUrl, send } from "../api";
import { useAction, useResource } from "../hooks";
import { Empty, ErrorNotice, Loading, PageTitle } from "../components/ui";
import type {
  Catalog,
  LocalMangaPage,
  LocalMangaScript,
  LocalMangaSettings,
  LocalMangaState,
} from "../types";
import { LocalMangaEditor } from "./LocalMangaEditor";
import "./LocalManga.css";

const defaults: LocalMangaSettings = {
  groq_model: "",
  visual_style: "realistic",
  start_chapter: 1,
  end_chapter: 1,
  steps: 20,
  width: 1024,
  height: 1536,
};
const labels = {
  idle: "Ready to begin",
  running: "Making local manga",
  stopping: "Finishing current step",
  stopped: "Paused",
  ready: "Local pages ready",
  failed: "Needs attention",
};
const pageLabels: Record<string, string> = {
  queued: "Waiting to render",
  pending: "Waiting to render",
  planning: "Planning page",
  rendering: "Rendering locally",
  lettering: "Adding lettering",
  ready: "Page saved",
  failed: "Needs another attempt",
  stale: "Needs updating",
};
const pageSize = 12;

function PageCard({
  item,
  width,
  height,
  busy,
  canRender,
  onEdit,
  onRemake,
}: {
  item: LocalMangaPage;
  width: number;
  height: number;
  busy: boolean;
  canRender: boolean;
  onEdit: () => void;
  onRemake: (scope: "page" | "scene") => void;
}) {
  const [version, setVersion] = useState("");
  const display = item.display_number ?? item.number;
  const versions = item.versions || [];
  const previous = versions.filter(
    (entry) => !entry.current && entry.image_url,
  );
  const chosen = versions.find((entry) => String(entry.id) === version);
  const image = chosen?.image_url || item.image_url;
  const archived = Boolean(item.superseded || item.archived);
  return (
    <article
      className="local-manga-page"
      aria-label={`Local manga page ${display}`}
    >
      <div className="section-heading">
        <h3>Page {display}</h3>
        <span className="tag">
          {archived
            ? "Archived layout"
            : item.dirty
              ? "Needs new image"
              : pageLabels[item.status] || item.status.replaceAll("_", " ")}
        </span>
      </div>
      <div
        className="local-manga-page-frame"
        style={{ aspectRatio: `${width}/${height}` }}
      >
        {image ? (
          <a href={image} target="_blank" rel="noreferrer">
            <img
              src={image}
              alt={`Local manga page ${display}`}
              loading="lazy"
            />
          </a>
        ) : (
          <div className="local-manga-page-waiting">
            <span aria-hidden="true">{display}</span>
            <p>
              {item.status === "failed"
                ? "Continue or remake this image to retry."
                : "The local image will appear here."}
            </p>
          </div>
        )}
      </div>
      <p className="muted local-manga-page-caption">
        Chapter {item.chapter} · Scene {item.scene} · {item.panel_count} panel
        {item.panel_count === 1 ? "" : "s"}
      </p>
      {item.dirty && image && (
        <p className="notice">
          Storyboard changes are saved. This preview is the previous image.
        </p>
      )}
      {archived && (
        <p className="muted">An earlier page layout, kept for reference.</p>
      )}
      <ErrorNotice error={item.error} />
      {previous.length > 0 && (
        <label className="local-manga-version">
          Image version
          <select
            aria-label={`Image version for page ${display}`}
            value={version}
            onChange={(event) => setVersion(event.target.value)}
          >
            <option value="">Current image</option>
            {previous.map((entry) => (
              <option key={entry.id} value={entry.id}>
                Version {entry.id} · storyboard {entry.revision}
              </option>
            ))}
          </select>
        </label>
      )}
      {version && (
        <p className="muted">
          Viewing saved art. Editing and remaking use the current storyboard.
        </p>
      )}
      <div className="actions local-manga-page-actions">
        {image && (
          <a
            className="button"
            href={image}
            download={`local_page_${String(display).padStart(4, "0")}${version ? `_v${version}` : ""}.png`}
          >
            Download page
          </a>
        )}
        <button disabled={busy || archived || !item.script} onClick={onEdit}>
          Edit storyboard
        </button>
        <button
          disabled={!canRender || busy || archived || !item.script}
          onClick={() => onRemake("page")}
          title="Render a new image from the current storyboard with Qwen; keep the previous image"
        >
          Remake image
        </button>
        <button
          disabled={!canRender || busy || archived || !item.script}
          onClick={() => onRemake("scene")}
          title="Plan the source scene again with Groq and render its new pages locally; keep previous images"
        >
          Remake scene
        </button>
      </div>
      {item.prompt && (
        <details className="local-manga-storyboard">
          <summary>View saved storyboard</summary>
          <pre className="prompt">{item.prompt}</pre>
        </details>
      )}
    </article>
  );
}

function chapterLabel(chapter: { number: number; title: string }) {
  const title = chapter.title.replace(/^#+\s*/, "");
  return /^Chapter\s+\d+\b/i.test(title)
    ? title
    : title
      ? `Chapter ${chapter.number} — ${title}`
      : `Chapter ${chapter.number}`;
}

export function LocalManga({
  project,
  active,
  catalog,
}: {
  project: string;
  active: boolean;
  catalog?: Catalog;
}) {
  const base = projectUrl(project, "/local-manga");
  const resource = useResource<LocalMangaState>(base);
  const action = useAction();
  const [draft, setDraft] = useState(defaults);
  const [chapter, setChapter] = useState(0);
  const [galleryPage, setGalleryPage] = useState(1);
  const [showArchived, setShowArchived] = useState(false);
  const [editing, setEditing] = useState<number>();
  const data = resource.data;
  const chapters = data?.chapters || [];
  const pages = data?.pages || [];
  const live = data?.status === "running" || data?.status === "stopping";
  const initialLoading = resource.loading && !data;
  const busy = live || action.busy || initialLoading;
  const comfyReady = Boolean(data?.comfy?.reachable && data.comfy.models_ready);
  const canRender =
    comfyReady || Boolean(!data?.comfy?.reachable && data?.comfy?.can_start);
  const rendererStarting = live && data?.phase === "starting";
  const validRange =
    chapters.some((item) => item.number === draft.start_chapter) &&
    chapters.some((item) => item.number === draft.end_chapter) &&
    draft.start_chapter <= draft.end_chapter;
  const validRender =
    Number.isInteger(draft.steps) &&
    draft.steps >= 1 &&
    draft.steps <= 100 &&
    Number.isInteger(draft.width) &&
    draft.width >= 512 &&
    draft.width <= 2048 &&
    draft.width % 64 === 0 &&
    Number.isInteger(draft.height) &&
    draft.height >= 512 &&
    draft.height <= 3072 &&
    draft.height % 64 === 0;
  const canStart =
    !busy &&
    canRender &&
    validRange &&
    validRender &&
    Boolean(draft.groq_model);
  const canContinue =
    data?.can_continue ??
    (data?.status === "stopped" || data?.status === "failed");
  const selected = chapters.filter(
    (item) =>
      item.number >= draft.start_chapter && item.number <= draft.end_chapter,
  );
  const models = catalog?.groq_models || [];
  const archivedPages = data?.archived_pages || [];
  const filtered = [...pages, ...(showArchived ? archivedPages : [])]
    .filter(
      (page) =>
        (showArchived || !page.superseded) &&
        (!chapter || page.chapter === chapter),
    )
    .sort(
      (a, b) =>
        a.chapter - b.chapter ||
        a.scene - b.scene ||
        Number(Boolean(a.superseded || a.archived)) -
          Number(Boolean(b.superseded || b.archived)) ||
        (a.scene_page_index ?? a.display_number ?? a.number) -
          (b.scene_page_index ?? b.display_number ?? b.number),
    );
  const lastGalleryPage = Math.max(1, Math.ceil(filtered.length / pageSize));
  const currentGalleryPage = Math.min(galleryPage, lastGalleryPage);
  const offset = (currentGalleryPage - 1) * pageSize;
  const visible = filtered.slice(offset, offset + pageSize);

  useEffect(() => {
    if (active) resource.reload();
  }, [active, resource.reload]);
  useEffect(() => {
    if (!data?.settings) return;
    const settings: LocalMangaSettings = {
      groq_model: data.settings.groq_model || "",
      visual_style: data.settings.visual_style || "realistic",
      start_chapter: data.settings.start_chapter,
      end_chapter: data.settings.end_chapter,
      steps: data.settings.steps,
      width: data.settings.width,
      height: data.settings.height,
    };
    if (data.chapters?.length) {
      if (!data.chapters.some((item) => item.number === settings.start_chapter))
        settings.start_chapter = data.chapters[0].number;
      if (
        !data.chapters.some((item) => item.number === settings.end_chapter) ||
        settings.end_chapter < settings.start_chapter
      )
        settings.end_chapter = settings.start_chapter;
    }
    setDraft(settings);
  }, [
    data?.settings?.groq_model,
    data?.settings?.visual_style,
    data?.settings?.start_chapter,
    data?.settings?.end_chapter,
    data?.settings?.steps,
    data?.settings?.width,
    data?.settings?.height,
  ]);
  useEffect(() => {
    if (active && live && !resource.loading) {
      const timer = setTimeout(resource.reload, 2000);
      return () => clearTimeout(timer);
    }
  }, [active, live, resource.loading, resource.reload]);

  const run = (name: "start" | "pause" | "continue") =>
    action.run(async () => {
      resource.setData(
        await send<LocalMangaState>(base, {
          action: name,
          ...(name === "start" ? { settings: draft } : {}),
        }),
      );
    });
  const remake = (item: LocalMangaPage, scope: "page" | "scene") =>
    action.run(async () => {
      resource.setData(
        await send<LocalMangaState>(base, {
          action: "remake",
          scope,
          settings: { visual_style: draft.visual_style || "realistic" },
          ...(scope === "page"
            ? { page: item.number }
            : { chapter: item.chapter, scene: item.scene }),
        }),
      );
    });
  const save = async (revision: number, script: LocalMangaScript) => {
    const saved = await send<LocalMangaState>(
      `${base}/pages/${editing}`,
      { revision, script },
      "PATCH",
    );
    resource.setData(saved);
    setEditing(undefined);
  };
  const reloadPage = async () => {
    const latest = await api<LocalMangaState>(base);
    resource.setData(latest);
    const item = latest.pages.find((page) => page.number === editing);
    if (!item)
      throw new Error(
        "This page is no longer available. Close the editor and refresh the gallery.",
      );
    return item;
  };
  const editingPage = pages.find((page) => page.number === editing);
  const cursorPage = pages.find((page) => page.number === data?.cursor?.page);
  const cursorPageNumber = cursorPage?.display_number ?? data?.cursor?.page;

  return (
    <>
      <PageTitle title="Local manga" eyebrow="Groq storyboards, local images" />
      <p className="local-manga-intro">
        Build manga pages from your saved story chapters. Groq plans
        non-explicit storyboards, then Qwen Image 2.1 renders the panels on this
        machine using character references. Storyboards and finished pages are
        saved separately from Page prompts.
      </p>
      <p className="local-manga-pacing">
        Panel counts and page layouts are planned from each scene’s pacing. A
        brief moment can use one panel; a longer scene gets the panels it needs.
      </p>

      <div className="local-manga-workbench">
        <section className="panel" aria-label="Local manga generation">
          <div className="section-heading">
            <h2>Choose what to make</h2>
            <span className="tag">{labels[data?.status || "idle"]}</span>
          </div>
          <div className="toolbar local-manga-options">
            <label>
              Groq model
              <select
                aria-label="Local manga Groq model"
                value={draft.groq_model}
                disabled={busy}
                onChange={(event) =>
                  setDraft({ ...draft, groq_model: event.target.value })
                }
              >
                {!draft.groq_model && (
                  <option value="">Project Groq model</option>
                )}
                {draft.groq_model &&
                  !models.some((model) => model.id === draft.groq_model) && (
                    <option value={draft.groq_model}>{draft.groq_model}</option>
                  )}
                {models.map((model) => (
                  <option key={model.id} value={model.id}>
                    {model.name || model.id}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Art style
              <select
                aria-label="Local manga art style"
                value={draft.visual_style || "realistic"}
                disabled={busy}
                onChange={(event) =>
                  setDraft({
                    ...draft,
                    visual_style: event.target.value as "realistic" | "cartoon",
                  })
                }
              >
                <option value="realistic">Realistic</option>
                <option value="cartoon">Cartoon</option>
              </select>
            </label>
            <label>
              First chapter
              <select
                aria-label="Local manga first chapter"
                value={draft.start_chapter}
                disabled={busy || !chapters.length}
                onChange={(event) => {
                  const start = Number(event.target.value);
                  setDraft({
                    ...draft,
                    start_chapter: start,
                    end_chapter: Math.max(start, draft.end_chapter),
                  });
                }}
              >
                {chapters.map((item) => (
                  <option key={item.number} value={item.number}>
                    {chapterLabel(item)}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Last chapter
              <select
                aria-label="Local manga last chapter"
                value={draft.end_chapter}
                disabled={busy || !chapters.length}
                onChange={(event) =>
                  setDraft({
                    ...draft,
                    end_chapter: Number(event.target.value),
                  })
                }
              >
                {chapters
                  .filter((item) => item.number >= draft.start_chapter)
                  .map((item) => (
                    <option key={item.number} value={item.number}>
                      {chapterLabel(item)}
                    </option>
                  ))}
              </select>
            </label>
          </div>
          <details className="local-manga-render-options">
            <summary>Render settings</summary>
            <div className="toolbar local-manga-options">
              <label>
                Sampling steps
                <input
                  aria-label="Local manga sampling steps"
                  type="number"
                  min="1"
                  max="100"
                  value={draft.steps}
                  disabled={busy}
                  onChange={(event) =>
                    setDraft({ ...draft, steps: Number(event.target.value) })
                  }
                />
              </label>
              <label>
                Page width (px)
                <input
                  aria-label="Local manga page width"
                  type="number"
                  min="512"
                  max="2048"
                  step="64"
                  value={draft.width}
                  disabled={busy}
                  onChange={(event) =>
                    setDraft({ ...draft, width: Number(event.target.value) })
                  }
                />
              </label>
              <label>
                Page height (px)
                <input
                  aria-label="Local manga page height"
                  type="number"
                  min="512"
                  max="3072"
                  step="64"
                  value={draft.height}
                  disabled={busy}
                  onChange={(event) =>
                    setDraft({ ...draft, height: Number(event.target.value) })
                  }
                />
              </label>
            </div>
            {!validRender && (
              <p className="notice">
                Use 1–100 sampling steps, a width of 512–2048 px and a height of
                512–3072 px. Image dimensions must be multiples of 64.
              </p>
            )}
          </details>
          <p className="muted">
            {selected.length
              ? `${selected.length} chapter${selected.length === 1 ? "" : "s"} selected · ${selected.reduce((total, item) => total + item.scenes_total, 0)} source scenes`
              : "Save a story chapter before starting local manga."}
          </p>
          <div className="actions">
            {live ? (
              <button
                disabled={action.busy || data?.status === "stopping"}
                onClick={() => run("pause")}
              >
                {data?.status === "stopping"
                  ? "Pausing after current page…"
                  : "Pause after current page"}
              </button>
            ) : (
              <>
                {canContinue && (
                  <button
                    className="primary"
                    disabled={busy || !canRender}
                    onClick={() => run("continue")}
                  >
                    Continue from saved progress
                  </button>
                )}
                <button
                  className={canContinue ? "" : "primary"}
                  disabled={!canStart}
                  onClick={() => run("start")}
                >
                  Generate selected chapters
                </button>
              </>
            )}
            <button disabled={resource.loading} onClick={resource.reload}>
              Refresh local status
            </button>
          </div>
          {canContinue && !live && (
            <p className="muted">
              Continue uses the saved run’s chapter range and settings,
              including its{" "}
              {data?.settings.visual_style === "cartoon"
                ? "Cartoon"
                : "Realistic"}{" "}
              art style. Generate and Remake use the style selected above.
            </p>
          )}
          {data?.cursor?.chapter && (
            <p className="local-manga-cursor">
              Saved position: chapter {data.cursor.chapter}
              {data.cursor.scene ? `, scene ${data.cursor.scene}` : ""}
              {cursorPageNumber ? `, page ${cursorPageNumber}` : ""}.
            </p>
          )}
          <p role="status">
            {data?.message ||
              "Start with one chapter. Pause keeps finished pages and the saved scene plan so you can continue later."}
          </p>
          {live && data?.phase === "planning" && (
            <p className="muted">
              A pause requested during planning saves the scene plan before its
              first image is rendered.
            </p>
          )}
          {Boolean(data?.scenes_total) && (
            <p className="muted">
              {data?.scenes_done || 0} of {data?.scenes_total} scenes completed
              · {data?.pages_done || 0} page images saved
            </p>
          )}
          <ErrorNotice
            error={resource.error || action.error || data?.error}
            retry={resource.reload}
          />
        </section>

        <aside
          className="panel local-manga-service"
          aria-label="Local renderer"
        >
          <h2>Qwen Image 2.1</h2>
          <p className="local-manga-service-state">
            <span
              className={`status-dot ${comfyReady ? "" : "local-manga-offline"}`}
              aria-hidden="true"
            />
            {rendererStarting
              ? "Starting local renderer…"
              : !data
                ? resource.error
                  ? "Local status unavailable"
                  : "Checking local renderer"
                : comfyReady
                  ? "Local renderer ready"
                  : data?.comfy?.reachable
                    ? "Required models are missing"
                    : "ComfyUI is offline"}
          </p>
          <p>
            Images are rendered locally. A panel can take a few minutes;
            completed pages remain available while the next one is made.
          </p>
          {data && !comfyReady && (
            <p className="notice">
              {data?.comfy?.reachable
                ? "Install the missing Qwen models, then refresh local status."
                : data.comfy?.can_start
                  ? "ComfyUI starts automatically when you generate, continue, or remake an image."
                  : "Start the local ComfyUI service, then refresh local status."}
            </p>
          )}
          {data?.comfy?.url && <code>{data.comfy.url}</code>}
          {Boolean(data?.comfy?.missing?.length) && (
            <ul className="local-manga-missing-models">
              {data?.comfy.missing.map((model) => (
                <li key={model}>{model}</li>
              ))}
            </ul>
          )}
          <ErrorNotice
            error={rendererStarting || canRender ? "" : data?.comfy?.error}
          />
          <ol className="local-manga-workflow">
            <li>Groq storyboards the selected chapters.</li>
            <li>Qwen renders panels with their character references.</li>
            <li>Panels and lettering become saved manga pages.</li>
          </ol>
        </aside>
      </div>

      {initialLoading && <Loading />}
      {pages.length || archivedPages.length ? (
        <section className="local-manga-gallery" aria-label="Local manga pages">
          <div className="section-heading">
            <h2>Local pages</h2>
            <label>
              Show chapter
              <select
                aria-label="Local manga gallery chapter"
                value={chapter}
                onChange={(event) => {
                  setChapter(Number(event.target.value));
                  setGalleryPage(1);
                }}
              >
                <option value={0}>All chapters</option>
                {chapters.map((item) => (
                  <option key={item.number} value={item.number}>
                    {chapterLabel(item)}
                  </option>
                ))}
              </select>
            </label>
          </div>
          {archivedPages.length > 0 && (
            <label className="local-manga-archive-toggle">
              <input
                type="checkbox"
                checked={showArchived}
                onChange={(event) => {
                  setShowArchived(event.target.checked);
                  setGalleryPage(1);
                }}
              />
              Show archived pages ({archivedPages.length})
            </label>
          )}
          {visible.length ? (
            <>
              <p className="muted">
                Showing {offset + 1}–
                {Math.min(offset + pageSize, filtered.length)} of{" "}
                {filtered.length} pages
              </p>
              <div className="local-manga-page-grid">
                {visible.map((item) => (
                  <PageCard
                    key={item.number}
                    item={item}
                    width={data?.settings.width || defaults.width}
                    height={data?.settings.height || defaults.height}
                    busy={busy}
                    canRender={canRender}
                    onEdit={() => setEditing(item.number)}
                    onRemake={(scope) => remake(item, scope)}
                  />
                ))}
              </div>
              {lastGalleryPage > 1 && (
                <nav
                  className="local-manga-pagination"
                  aria-label="Local page gallery pagination"
                >
                  <button
                    disabled={currentGalleryPage === 1}
                    onClick={() => setGalleryPage(currentGalleryPage - 1)}
                  >
                    Previous pages
                  </button>
                  <span>
                    {currentGalleryPage} of {lastGalleryPage}
                  </span>
                  <button
                    disabled={currentGalleryPage === lastGalleryPage}
                    onClick={() => setGalleryPage(currentGalleryPage + 1)}
                  >
                    Next pages
                  </button>
                </nav>
              )}
            </>
          ) : (
            <Empty
              title={
                chapter
                  ? `No local pages for chapter ${chapter} yet.`
                  : "No current local pages yet."
              }
            >
              <p>
                {archivedPages.length && !showArchived
                  ? "Turn on Show archived pages to view earlier layouts."
                  : "Choose a chapter in the generation range to make it."}
              </p>
            </Empty>
          )}
        </section>
      ) : !initialLoading ? (
        <Empty
          title={
            live
              ? "Your first local page is being made."
              : "Your local pages start here."
          }
        >
          <p>
            {live
              ? "The current step is shown above. Saved pages will appear as they finish."
              : "Choose a saved chapter to generate local manga."}
          </p>
        </Empty>
      ) : null}
      {editingPage?.script && (
        <LocalMangaEditor
          page={editingPage}
          onClose={() => setEditing(undefined)}
          onSave={save}
          onReload={reloadPage}
        />
      )}
    </>
  );
}
