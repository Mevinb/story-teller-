import { useEffect, useState } from "react";
import { projectUrl, send } from "../api";
import { useAction, useResource } from "../hooks";
import {
  Empty,
  ErrorNotice,
  Loading,
  PageTitle,
  useUi,
} from "../components/ui";
import type { StoryPagePrompts, StoryPageSettings } from "../types";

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
  const ui = useUi();
  const data = resource.data;
  const [draft, setDraft] = useState(defaults);
  const [chapter, setChapter] = useState(0);
  const live = data?.status === "running" || data?.status === "stopping";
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
  ]);
  useEffect(() => {
    if (active && live) {
      const timer = setTimeout(resource.reload, 2000);
      return () => clearTimeout(timer);
    }
  }, [active, live, resource.data, resource.reload]);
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
  const chapters = [...new Set(pages.map((page) => page.chapter))];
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
          <span className="tag">{labels[data?.status || "idle"]}</span>
        </div>
        <p className="story-pages-intro">
          Turn every saved chapter into sequential pages with realistic people
          and cinematic photography. Intimate moments stay in their setting
          through gestures, expressions and close framing, with clothing or
          opaque blankets providing coverage. Copy each page into your image
          generator with its character references.
        </p>
        <div className="toolbar story-pages-options">
          <label>
            Photography
            <select
              aria-label="Photography"
              disabled={live}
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
              disabled={live}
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
              disabled={live}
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
              disabled={live}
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
              disabled={action.busy || resource.loading}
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
        </div>
        <p role="status">
          {data?.message ||
            "Uses the selected story model. Saves prompts for all chapters in this project."}
        </p>
        {Boolean(data?.scenes_total) && (
          <p className="muted">
            {data?.scenes_done || 0} of {data?.scenes_total} scenes saved ·{" "}
            {pages.length} page prompts
            {data?.chapters ? ` · ${data.chapters} chapters` : ""}
          </p>
        )}
        {data?.stale && (
          <p className="notice">
            The story or cast has changed. Update whole story prompts to include
            the latest version.
          </p>
        )}
        <ErrorNotice
          error={resource.error || action.error || data?.error}
          retry={resource.reload}
        />
      </section>
      {resource.loading && !data && <Loading />}
      {pages.length > 0 ? (
        <section aria-label="Generated page prompts">
          <div className="toolbar">
            <label>
              Show chapters
              <select
                aria-label="Show chapters"
                value={chapter}
                onChange={(e) => setChapter(Number(e.target.value))}
              >
                <option value={0}>All chapters</option>
                {chapters.map((n) => (
                  <option key={n} value={n}>
                    Chapter {n}
                  </option>
                ))}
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
                {page.adaptation.note && <p>{page.adaptation.note}</p>}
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
              </div>
            </article>
          ))}
        </section>
      ) : (
        !resource.loading && (
          <Empty title="The whole story starts here.">
            <p>
              Save your chapters, add character references in Manga, then
              generate a page-by-page adaptation.
            </p>
          </Empty>
        )
      )}
    </>
  );
}
