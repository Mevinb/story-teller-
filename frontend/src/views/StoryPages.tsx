import { useEffect, useState } from "react";
import { projectUrl, send } from "../api";
import { useAction, useResource } from "../hooks";
import {
  PageImage,
  PageImageSettings,
  usePageImages,
} from "../components/PageImages";
import {
  Empty,
  ErrorNotice,
  Loading,
  PageTitle,
  useUi,
} from "../components/ui";
import type {
  StoryChapterCoverage,
  StoryPagePrompts,
  StoryPageSettings,
} from "../types";

const defaults: StoryPageSettings = {
  color: "color",
  reading: "rtl",
  aspect: "2:3",
  panels_per_page: 4,
};
const labels = {
  idle: "Ready to begin",
  running: "Adapting story",
  stopping: "Saving current scene",
  stopped: "Paused",
  failed: "Needs attention",
  ready: "Prompts ready",
};
const recoveryLabels: Record<string, string> = {
  repairing_scene: "Repairing scene",
  simplifying_scene: "Simplifying scene",
  retrying_scene: "Retrying scene",
  waiting_for_provider: "Waiting for provider",
};
const coverageLabels = {
  complete: "Complete",
  in_progress: "In progress",
  pending: "Pending",
  empty: "No story text",
  stale: "Needs updating",
};

function chapterLabel(chapter: StoryChapterCoverage) {
  const number = `Chapter ${chapter.number}`;
  if (
    new RegExp(`^Chapter\\s+0*${chapter.number}\\b`, "i").test(chapter.title)
  ) {
    return chapter.title;
  }
  return chapter.title && chapter.title !== number
    ? `${number} — ${chapter.title}`
    : number;
}

export function StoryPages({
  project,
  active,
}: {
  project: string;
  active: boolean;
}) {
  const base = projectUrl(project, "/page-prompts");
  const resource = useResource<StoryPagePrompts>(base);
  const action = useAction();
  const images = usePageImages(project, active);
  const ui = useUi();
  const data = resource.data;
  const [draft, setDraft] = useState(defaults);
  const [chapter, setChapter] = useState(0);
  const live = data?.status === "running" || data?.status === "stopping";
  const imagesBusy = images.live || images.action.busy;
  const statusLabel =
    data?.status === "running" && data.phase
      ? recoveryLabels[data.phase] || labels.running
      : labels[data?.status || "idle"];
  const retryAt =
    data?.status === "running" && data.retry_at
      ? new Date(data.retry_at * 1000)
      : null;
  const initialLoading = resource.loading && !data;
  useEffect(() => {
    if (active) resource.reload();
  }, [active, resource.reload]);
  useEffect(() => {
    if (data?.settings) setDraft(data.settings);
  }, [
    data?.settings.color,
    data?.settings.reading,
    data?.settings.aspect,
    data?.settings.panels_per_page,
    data?.settings.model_backend,
    data?.settings.groq_model,
  ]);
  useEffect(() => {
    if (active && live && !resource.loading) {
      const timer = setTimeout(resource.reload, 2000);
      return () => clearTimeout(timer);
    }
  }, [active, live, resource.loading, resource.reload]);
  const run = (name: "start" | "stop") =>
    action.run(async () => {
      resource.setData(
        await send<StoryPagePrompts>(base, {
          action: name,
          ...(name === "start" ? { settings: draft } : {}),
        }),
      );
    });
  const pages = data?.pages || [];
  const hasSavedData =
    data?.has_saved_data ?? (pages.length > 0 || (data?.scenes_done || 0) > 0);
  const clearSaved = () =>
    action.run(async () => {
      const confirmed = await ui.confirm(
        "Clear all saved page prompts and cached scenes for this project? This removes saved text, JSON and individual page files. Your story chapters, character references and prompt settings will be kept. Saved page images will also be kept.",
      );
      if (!confirmed) return;
      resource.setData(await send<StoryPagePrompts>(base, undefined, "DELETE"));
      setChapter(0);
      ui.notify("Saved page prompts and cached scenes cleared.");
    });
  const coverage = data?.chapter_coverage;
  const chapters = coverage?.map((item) => item.number) || [
    ...new Set(pages.map((page) => page.chapter)),
  ];
  const selectedCoverage = coverage?.find((item) => item.number === chapter);
  const visible = chapter
    ? pages.filter((page) => page.chapter === chapter)
    : pages;
  const canExport = pages.length > 0 && !data?.stale;
  return (
    <>
      <PageTitle
        eyebrow="Photographic graphic novel"
        title="Your story, frame by frame."
      />
      <section className="panel" aria-label="Whole story page prompts">
        <div className="section-heading">
          <h2>Page prompts</h2>
          <span className="tag">{statusLabel}</span>
        </div>
        <p className="story-pages-intro">
          Turn every saved chapter into sequential pages with realistic people
          and cinematic photography. Each scene gets its own sequence of visible
          moments, expressions, details and transitions. Intimate events remain
          implied, with framing chosen for the story. Generate each page image
          here, or copy its prompt into your image generator with its
          references.
        </p>
        <div className="toolbar story-pages-options">
          <label>
            Prompt model
            <select
              aria-label="Prompt model"
              disabled={live || imagesBusy}
              value={draft.model_backend || "selected"}
              onChange={(e) =>
                setDraft({
                  ...draft,
                  model_backend: e.target.value as "selected" | "groq",
                })
              }
            >
              <option value="selected">Selected story model</option>
              <option value="groq">Groq</option>
            </select>
          </label>
          <label>
            Photography
            <select
              aria-label="Photography"
              disabled={live || imagesBusy}
              value={draft.color}
              onChange={(e) =>
                setDraft({
                  ...draft,
                  color: e.target.value as StoryPageSettings["color"],
                })
              }
            >
              <option value="color">Full color</option>
              <option value="bw">Black and white</option>
            </select>
          </label>
          <label>
            Reading order
            <select
              aria-label="Reading order"
              disabled={live || imagesBusy}
              value={draft.reading}
              onChange={(e) =>
                setDraft({
                  ...draft,
                  reading: e.target.value as StoryPageSettings["reading"],
                })
              }
            >
              <option value="rtl">Right to left</option>
              <option value="ltr">Left to right</option>
            </select>
          </label>
          <label>
            Page shape
            <select
              aria-label="Page shape"
              disabled={live || imagesBusy}
              value={draft.aspect}
              onChange={(e) => setDraft({ ...draft, aspect: e.target.value })}
            >
              <option value="2:3">Portrait 2:3</option>
              <option value="3:4">Portrait 3:4</option>
              <option value="1:1">Square 1:1</option>
            </select>
          </label>
          <label>
            Panels per page
            <select
              aria-label="Panels per page"
              disabled={live || imagesBusy}
              value={draft.panels_per_page}
              onChange={(e) =>
                setDraft({ ...draft, panels_per_page: Number(e.target.value) })
              }
            >
              {[1, 2, 3, 4, 5, 6, 7, 8].map((n) => (
                <option key={n} value={n}>
                  {n}
                </option>
              ))}
            </select>
          </label>
        </div>
        <div className="actions">
          {live ? (
            <button
              disabled={action.busy || data?.status === "stopping"}
              onClick={() => run("stop")}
            >
              Stop after current scene
            </button>
          ) : (
            <button
              className="primary"
              disabled={action.busy || initialLoading || imagesBusy}
              onClick={() => run("start")}
            >
              {data?.status === "ready"
                ? "Update whole story prompts"
                : data?.status && data.status !== "idle"
                  ? "Resume page prompts"
                  : "Generate whole story prompts"}
            </button>
          )}
          <a
            className="button"
            href={`#${new URLSearchParams({ view: "manga", project })}`}
          >
            Character references
          </a>
          <button
            className="danger"
            disabled={
              action.busy ||
              initialLoading ||
              live ||
              imagesBusy ||
              !hasSavedData
            }
            onClick={clearSaved}
            title={
              live || imagesBusy
                ? "Stop generation before clearing saved prompts."
                : "Remove this project's saved page prompts and scene cache."
            }
          >
            Clear all saved prompts
          </button>
        </div>
        <p role="status">
          {data?.message ||
            (draft.model_backend === "groq"
              ? `Uses Groq${draft.groq_model ? ` (${draft.groq_model})` : ""} to create prompts for every saved chapter.`
              : "Uses the selected story model. Saves prompts for all chapters in this project.")}
        </p>
        {retryAt && (
          <p className="muted">
            Automatic retry{data?.retry_count ? ` ${data.retry_count}` : ""}{" "}
            scheduled for{" "}
            <time dateTime={retryAt.toISOString()}>
              {retryAt.toLocaleTimeString([], {
                hour: "2-digit",
                minute: "2-digit",
                second: "2-digit",
              })}
            </time>
            . Generation will continue automatically.
          </p>
        )}
        {Boolean(data?.scenes_total) && (
          <p className="muted">
            {data?.scenes_done || 0} of {data?.scenes_total} scenes saved ·{" "}
            {pages.length} page prompts
            {data?.chapters ? ` · ${data.chapters} chapters` : ""}
            {data?.recovered_scenes
              ? ` · ${data.recovered_scenes} scene${data.recovered_scenes === 1 ? "" : "s"} recovered automatically`
              : ""}
          </p>
        )}
        {coverage && coverage.length > 0 && (
          <ChapterCoverage
            coverage={coverage}
            completed={data?.chapters_done}
          />
        )}
        {data?.stale && (
          <p className="notice">
            The story, cast, or prompt-planning rules have changed. Update whole
            story prompts to include the latest version.
          </p>
        )}
        {data?.saved_files && pages.length > 0 && (
          <p className="saved-prompt-location muted">
            Automatically saved in{" "}
            <code>
              projects/{project}/{data.saved_files.text}
            </code>{" "}
            with JSON and individual page files in the same folder.
          </p>
        )}
        <ErrorNotice
          error={resource.error || action.error || data?.error}
          retry={resource.reload}
        />
      </section>
      <PageImageSettings
        images={images}
        hasPages={pages.length > 0}
        stale={Boolean(data?.stale)}
        promptsLive={live || action.busy}
      />
      {initialLoading && <Loading />}
      {pages.length > 0 || Boolean(coverage?.length) ? (
        <section aria-label="Generated page prompts">
          <div className="toolbar">
            <label className="story-page-chapter-filter">
              Show chapters
              <select
                aria-label="Show chapters"
                value={chapter}
                onChange={(e) => setChapter(Number(e.target.value))}
              >
                <option value={0}>All chapters</option>
                {chapters.map((n) => {
                  const item = coverage?.find((entry) => entry.number === n);
                  return (
                    <option key={n} value={n}>
                      {item
                        ? `${chapterLabel(item)} · ${coverageLabels[item.status]}`
                        : `Chapter ${n}`}
                    </option>
                  );
                })}
              </select>
            </label>
            {canExport && (
              <>
                <a
                  className="button"
                  download
                  href={`${base}/export?format=text`}
                >
                  Download prompts
                </a>
                <a
                  className="button"
                  download
                  href={`${base}/export?format=zip`}
                >
                  Prompts + references
                </a>
                <a
                  className="button"
                  download
                  href={`${base}/export?format=json`}
                >
                  Download JSON
                </a>
              </>
            )}
          </div>
          {data?.warnings?.map((warning) => (
            <p className="notice" key={warning}>
              {warning}
            </p>
          ))}
          {selectedCoverage && visible.length === 0 && (
            <PendingChapter
              chapter={selectedCoverage}
              live={data?.status === "running"}
              stopping={data?.status === "stopping"}
              idle={data?.status === "idle"}
            />
          )}
          {pages.length === 0 && !selectedCoverage && !initialLoading && (
            <PagePromptPlaceholder live={live} status={data?.status} />
          )}
          {visible.map((page) => (
            <article
              className="manga-page"
              key={page.number}
              aria-label={`Page prompt ${page.number}`}
            >
              <div>
                <div
                  className="panel-diagram"
                  aria-label={`Page ${page.number} panel layout`}
                  style={{
                    aspectRatio: (
                      data?.settings.aspect || defaults.aspect
                    ).replace(":", "/"),
                  }}
                >
                  {page.layout.boxes.map((box) => (
                    <span
                      key={box.panel}
                      style={{
                        left: `${box.x * 100}%`,
                        top: `${box.y * 100}%`,
                        width: `${box.w * 100}%`,
                        height: `${box.h * 100}%`,
                      }}
                    >
                      {box.panel}
                    </span>
                  ))}
                </div>
                <p className="muted">
                  {page.adaptation.approach.replaceAll("_", " ")}
                </p>
              </div>
              <div className="manga-page-body">
                <div className="section-heading">
                  <h3>Page {page.number}</h3>
                  <button
                    disabled={action.busy || data?.stale}
                    onClick={() =>
                      action.run(async () => {
                        await navigator.clipboard.writeText(page.prompt);
                        ui.notify(`Page ${page.number} prompt copied.`);
                      })
                    }
                  >
                    Copy page prompt
                  </button>
                </div>
                <p className="muted">
                  Chapter {page.chapter} · Scene {page.scene}
                </p>
                {page.context && (
                  <p className="muted">
                    {page.context.continuity_label} · {page.context.location}
                  </p>
                )}
                {page.adaptation.note && <p>{page.adaptation.note}</p>}
                {(page.recovery?.method === "minimal_storyboard" ||
                  page.recovery?.method === "validated_partial") && (
                  <p className="muted">Simplified adaptation</p>
                )}
                {page.references.some((ref) => ref.available) && (
                  <p>
                    Attach:{" "}
                    {page.references
                      .filter((ref) => ref.available)
                      .map((ref) => (
                        <a
                          key={ref.name}
                          href={projectUrl(
                            project,
                            `/manga/cast/${encodeURIComponent(ref.name)}/reference`,
                          )}
                          target="_blank"
                          rel="noreferrer"
                        >
                          {" "}
                          Image {ref.image}: {ref.name}{" "}
                        </a>
                      ))}
                  </p>
                )}
                <pre className="prompt">{page.prompt}</pre>
                <PageImage
                  number={page.number}
                  images={images}
                  disabled={Boolean(data?.stale) || live || action.busy}
                />
              </div>
            </article>
          ))}
        </section>
      ) : (
        !initialLoading && (
          <PagePromptPlaceholder live={live} status={data?.status} />
        )
      )}
    </>
  );
}

function ChapterCoverage({
  coverage,
  completed,
}: {
  coverage: StoryChapterCoverage[];
  completed?: number;
}) {
  const count = (status: StoryChapterCoverage["status"]) =>
    coverage.filter((chapter) => chapter.status === status).length;
  const pending = count("pending"),
    inProgress = count("in_progress"),
    empty = count("empty"),
    stale = count("stale");
  return (
    <>
      <p className="muted" aria-label="Chapter adaptation progress">
        {completed ?? count("complete")} of {coverage.length}{" "}
        {coverage.length === 1 ? "chapter" : "chapters"} complete
        {inProgress ? ` · ${inProgress} in progress` : ""}
        {pending ? ` · ${pending} pending` : ""}
        {empty ? ` · ${empty} without story text` : ""}
        {stale ? ` · ${stale} need updating` : ""}
      </p>
      <details className="story-page-coverage">
        <summary>Chapter coverage</summary>
        <ul
          className="story-page-coverage-list"
          aria-label="Chapter coverage list"
          tabIndex={0}
        >
          {coverage.map((chapter) => (
            <li key={chapter.number}>
              <strong>{chapterLabel(chapter)}</strong>
              <span className="tag">{coverageLabels[chapter.status]}</span>
              <p className="muted">
                {chapter.scenes_done} of {chapter.scenes_total} scenes saved ·{" "}
                {chapter.pages}{" "}
                {chapter.pages === 1 ? "page prompt" : "page prompts"}
              </p>
            </li>
          ))}
        </ul>
      </details>
    </>
  );
}

function PendingChapter({
  chapter,
  live,
  stopping,
  idle,
}: {
  chapter: StoryChapterCoverage;
  live: boolean;
  stopping: boolean;
  idle: boolean;
}) {
  const empty = chapter.status === "empty";
  return (
    <Empty
      title={
        empty
          ? `Chapter ${chapter.number} has no story text`
          : chapter.status === "stale"
            ? `Chapter ${chapter.number} needs updating`
            : `Chapter ${chapter.number} is waiting for adaptation`
      }
    >
      <p>
        {chapterLabel(chapter)} · {chapter.scenes_done} of{" "}
        {chapter.scenes_total} scenes saved.
      </p>
      <p>
        {empty
          ? "Save this chapter's story text, then generate page prompts."
          : idle
            ? "Generate whole story prompts to adapt every chapter in order."
            : stopping
              ? "Generation is stopping. Resume page prompts after it pauses to reach this chapter. Completed scenes are kept."
              : live
                ? "Generation will reach this chapter in story order. Its saved pages will appear here automatically."
                : "Resume page prompts to continue through the remaining chapters. Your completed scenes are kept."}
      </p>
    </Empty>
  );
}

function PagePromptPlaceholder({
  live,
  status,
}: {
  live: boolean;
  status?: StoryPagePrompts["status"];
}) {
  return live ? (
    <section
      className="panel story-pages-progress"
      aria-label="Page prompt progress"
      aria-busy="true"
    >
      <h2>
        {status === "stopping"
          ? "Stopping page prompts"
          : "Preparing your first page prompts"}
      </h2>
      <p>
        {status === "stopping"
          ? "Waiting for the current step to stop. Completed scenes will be saved."
          : "Pages will appear here as each scene finishes. The current model or scene step is shown above."}
      </p>
    </section>
  ) : (
    <Empty
      title={
        status === "failed"
          ? "No page prompts were saved"
          : status === "stopped"
            ? "No completed page prompts yet"
            : "The whole story starts here."
      }
    >
      <p>
        {status === "failed"
          ? "Check the generation error above, then resume page prompts."
          : status === "stopped"
            ? "Resume page prompts to continue from your saved scene progress."
            : "Save your chapters, add character references in Manga, then generate a page-by-page adaptation."}
      </p>
    </Empty>
  );
}
