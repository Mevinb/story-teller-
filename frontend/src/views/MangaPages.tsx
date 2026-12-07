import { useEffect, useRef, useState, type FormEvent } from "react";
import { api, projectUrl, send } from "../api";
import { useAction, useResource } from "../hooks";
import {
  Empty,
  ErrorNotice,
  Field,
  Loading,
  PageTitle,
  useUi,
} from "../components/ui";
import "./MangaPages.css";

export interface MangaLibraryPage {
  label: string;
  filename: string;
  url: string;
  width: number;
  height: number;
  source?: string;
  chapter?: number;
  scene?: number;
}

export interface MangaLibrary {
  folder: string;
  count: number;
  pages: MangaLibraryPage[];
  warnings?: string[];
}

interface MangaPageGeneration {
  id?: string;
  status: "idle" | "running" | "ready" | "failed" | "stopped";
  label?: string;
  after?: string;
  message?: string;
  error?: string;
  connection: { configured: boolean; label: string; message: string };
  options: { model: string; quality: "low" | "medium" | "high" };
}

const imageDefaults: MangaPageGeneration["options"] = {
  model: "gpt-image-2.6-flare",
  quality: "high",
};
const imageModels = [
  "gpt-image-2.6-flare",
  "gpt-image-2.6-sunburst",
  "gpt-image-2",
];

const labelPattern = "[1-9][0-9]{0,8}(_[a-zA-Z]{1,8})?";

function suffixNumber(suffix: string) {
  return [...suffix].reduce(
    (value, char) => value * 26 + char.charCodeAt(0) - 96,
    0,
  );
}

function suffixLabel(value: number) {
  let label = "";
  while (value > 0) {
    value -= 1;
    label = String.fromCharCode(97 + (value % 26)) + label;
    value = Math.floor(value / 26);
  }
  return label;
}

function insertedLabel(current: string, pages: MangaLibraryPage[]) {
  const [number, suffix = ""] = current.split("_");
  const taken = new Set(pages.map((page) => page.label));
  let index = suffixNumber(suffix) + 1;
  while (taken.has(`${number}_${suffixLabel(index)}`)) index += 1;
  return `${number}_${suffixLabel(index)}`;
}

function nextLabel(pages: MangaLibraryPage[]) {
  const highest = pages.reduce(
    (value, page) => Math.max(value, Number(page.label.split("_")[0])),
    0,
  );
  return String(highest + 1);
}

function labelAfter(after: string, pages: MangaLibraryPage[]) {
  return pages.at(-1)?.label === after
    ? nextLabel(pages)
    : insertedLabel(after, pages);
}

function PageImage({
  page,
  thumbnail = false,
}: {
  page: MangaLibraryPage;
  thumbnail?: boolean;
}) {
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    setFailed(false);
    setAttempt(0);
  }, [page.url]);
  if (failed)
    return (
      <div className="manga-library-image-error">
        <p>Page {page.label} could not be displayed.</p>
        {!thumbnail && (
          <button
            onClick={() => {
              setAttempt((value) => value + 1);
              setFailed(false);
            }}
          >
            Retry image
          </button>
        )}
      </div>
    );
  const separator = page.url.includes("?") ? "&" : "?";
  return (
    <img
      src={attempt ? `${page.url}${separator}retry=${attempt}` : page.url}
      alt={`Manga page ${page.label}`}
      width={page.width}
      height={page.height}
      loading={thumbnail ? "lazy" : "eager"}
      onError={() => setFailed(true)}
    />
  );
}

export function MangaPages({
  project,
  active,
}: {
  project: string;
  active: boolean;
}) {
  const base = projectUrl(project, "/manga-pages");
  const resource = useResource<MangaLibrary>(base);
  const generation = useResource<MangaPageGeneration>(`${base}/generation`);
  const action = useAction();
  const ui = useUi();
  const [selected, setSelected] = useState("");
  const [reading, setReading] = useState(false);
  const [zoom, setZoom] = useState("fit");
  const [adding, setAdding] = useState(false);
  const [label, setLabel] = useState("1");
  const [file, setFile] = useState<File>();
  const [addMode, setAddMode] = useState<"upload" | "generate">("upload");
  const [after, setAfter] = useState<string>();
  const [before, setBefore] = useState<string | null>(null);
  const [prompt, setPrompt] = useState("");
  const [imageOptions, setImageOptions] = useState(imageDefaults);
  const pendingGeneration = useRef("");
  const generationLive = generation.data?.status === "running";
  const busy = action.busy || generationLive;
  const [rename, setRename] = useState("");
  const fileInput = useRef<HTMLInputElement>(null);
  const labelInput = useRef<HTMLInputElement>(null);
  const pages = resource.data?.pages || [];
  const index = Math.max(
    0,
    pages.findIndex((page) => page.label === selected),
  );
  const current = pages[index];
  const downloadUrl = current
    ? `${current.url}${current.url.includes("?") ? "&" : "?"}download=1`
    : "";

  useEffect(() => {
    if (active) {
      resource.reload();
      generation.reload();
    }
  }, [active, resource.reload, generation.reload]);
  useEffect(() => {
    if (!active || !generationLive || generation.loading) return;
    const timer = window.setTimeout(generation.reload, 2000);
    return () => window.clearTimeout(timer);
  }, [active, generationLive, generation.loading, generation.reload]);
  useEffect(() => {
    if (generation.data?.options) setImageOptions(generation.data.options);
  }, [generation.data?.options?.model, generation.data?.options?.quality]);
  useEffect(() => {
    const result = generation.data;
    if (!result?.label) return;
    const identifier = result.id || result.label;
    if (result.status === "running") {
      pendingGeneration.current = identifier;
      return;
    }
    if (
      !active ||
      result.status !== "ready" ||
      pendingGeneration.current !== identifier
    )
      return;
    pendingGeneration.current = "";
    resource.reload();
    setSelected(result.label);
    setReading(true);
    setAdding(false);
    ui.notify(`Page ${result.label} generated and saved.`);
  }, [active, generation.data, resource.reload, ui]);
  useEffect(() => {
    if (!active || action.busy) return;
    const timer = window.setInterval(resource.reload, 10000);
    return () => window.clearInterval(timer);
  }, [active, action.busy, resource.reload]);
  useEffect(() => {
    setRename(current?.label || "");
  }, [current?.label]);
  useEffect(() => {
    if (!adding || !active) return;
    labelInput.current?.focus();
  }, [adding, active]);
  useEffect(() => {
    if (!active || !reading || adding) return;
    const handleKey = (event: KeyboardEvent) => {
      const target = event.target;
      if (
        event.defaultPrevented ||
        event.altKey ||
        event.ctrlKey ||
        event.metaKey ||
        event.shiftKey ||
        (target instanceof HTMLElement &&
          (target.isContentEditable ||
            Boolean(target.closest("input, textarea, select, dialog"))))
      )
        return;
      if (event.key === "ArrowLeft" && index > 0) {
        event.preventDefault();
        setSelected(pages[index - 1].label);
      }
      if (event.key === "ArrowRight" && index < pages.length - 1) {
        event.preventDefault();
        setSelected(pages[index + 1].label);
      }
      if (event.key === "Escape") setReading(false);
    };
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, [active, reading, adding, index, pages]);

  const openAdd = (newLabel: string, previous?: string) => {
    if (busy) return;
    setLabel(newLabel);
    setAfter(previous);
    const previousIndex = pages.findIndex((page) => page.label === previous);
    setBefore(
      previousIndex >= 0 ? pages[previousIndex + 1]?.label || null : null,
    );
    setPrompt("");
    setFile(undefined);
    if (fileInput.current) fileInput.current.value = "";
    setAdding(true);
    action.setError("");
    if (adding) labelInput.current?.focus();
  };
  const upload = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!file || busy) return;
    action.run(async () => {
      const normalized = label.toLowerCase();
      const body = new FormData();
      body.append("label", normalized);
      body.append("image", file);
      if (after) {
        body.append("after", after);
        body.append("before", before || "");
      }
      resource.setData(await api<MangaLibrary>(base, { method: "POST", body }));
      setSelected(normalized);
      setReading(true);
      setAdding(false);
      setFile(undefined);
      if (fileInput.current) fileInput.current.value = "";
      ui.notify(`Page ${normalized} saved.`);
    });
  };
  const generate = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (busy || !generation.data?.connection.configured) return;
    action.run(async () => {
      const result = await send<MangaPageGeneration>(`${base}/generate`, {
        label: label.toLowerCase(),
        ...(after ? { after } : {}),
        before,
        prompt: prompt.trim(),
        options: imageOptions,
      });
      pendingGeneration.current = result.id || result.label || "";
      generation.setData(result);
    });
  };
  const renamePage = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!current || busy) return;
    const previous = current.label;
    action.run(async () => {
      const normalized = rename.toLowerCase();
      resource.setData(
        await send<MangaLibrary>(
          `${base}/${encodeURIComponent(previous)}`,
          { label: normalized },
          "PATCH",
        ),
      );
      setSelected(normalized);
      ui.notify(`Page ${previous} renamed to ${normalized}.`);
    });
  };

  return (
    <div className="manga-library">
      <PageTitle eyebrow="The finished edition" title="Manga pages">
        <div className="manga-library-header-actions">
          <button
            disabled={resource.loading}
            onClick={() => {
              resource.reload();
              generation.reload();
            }}
          >
            Refresh pages
          </button>
          <button
            className="primary"
            disabled={busy || resource.loading}
            onClick={() => {
              const anchor = reading && current ? current : pages.at(-1);
              openAdd(
                anchor ? labelAfter(anchor.label, pages) : "1",
                anchor?.label,
              );
            }}
          >
            Add page
          </button>
        </div>
      </PageTitle>

      <div className="manga-library-intro">
        <p>
          Read your finished pages in order. Choose where a new scene belongs;
          labels like <strong>123_a</strong> and <strong>123_b</strong> identify
          each page.
        </p>
        <p className="manga-library-folder">
          Saved in{" "}
          <code>
            {resource.data?.folder || `projects/${project}/manga_pages`}
          </code>
        </p>
      </div>
      <ErrorNotice error={resource.error} retry={resource.reload} />
      {(!reading || adding) && <ErrorNotice error={action.error} />}
      {(generationLive ||
        generation.data?.status === "failed" ||
        generation.data?.status === "stopped") && (
        <section
          className="notice manga-library-generation-status"
          aria-label="Manga page generation"
        >
          <p role="status">
            {generation.data?.message ||
              (generationLive
                ? "Generating your new page…"
                : "Page generation paused.")}
          </p>
          <ErrorNotice error={generation.data?.error || generation.error} />
          <button disabled={generation.loading} onClick={generation.reload}>
            Refresh generation
          </button>
        </section>
      )}
      {resource.data?.warnings?.map((warning) => (
        <p className="notice" key={warning}>
          {warning}
        </p>
      ))}

      {adding && (
        <section
          className="panel manga-library-add"
          aria-label="Add manga page"
        >
          <div className="section-heading">
            <h2>{after ? `Insert after page ${after}` : "Add a page"}</h2>
            <button
              aria-label="Close add page"
              disabled={action.busy}
              onClick={() => setAdding(false)}
            >
              Close
            </button>
          </div>
          <p className="muted">
            The insertion position controls reading order. Each page keeps its
            own label, including when you add a scene between existing pages.
          </p>
          <div className="manga-library-insertion-position">
            <Field label="Insert after page">
              <select
                aria-label="Insert after page"
                value={after || ""}
                disabled={busy || !pages.length}
                onChange={(event) => {
                  const anchor = event.target.value;
                  const anchorIndex = pages.findIndex(
                    (page) => page.label === anchor,
                  );
                  setAfter(anchor || undefined);
                  setBefore(pages[anchorIndex + 1]?.label || null);
                  setLabel(anchor ? labelAfter(anchor, pages) : "1");
                  action.setError("");
                }}
              >
                {!pages.length && <option value="">First page</option>}
                {after && !pages.some((page) => page.label === after) && (
                  <option value={after}>Page {after} (unavailable)</option>
                )}
                {pages.map((page) => (
                  <option key={page.label} value={page.label}>
                    Page {page.label}
                  </option>
                ))}
              </select>
            </Field>
            <p className="muted" aria-live="polite">
              {after
                ? before
                  ? `Between pages ${after} and ${before}`
                  : `After final page ${after}`
                : "First page of the story"}
            </p>
          </div>
          <div
            className="segmented manga-library-add-mode"
            aria-label="New page method"
          >
            <button
              aria-pressed={addMode === "upload"}
              disabled={busy}
              onClick={() => {
                setAddMode("upload");
                setFile(undefined);
              }}
            >
              Upload image
            </button>
            <button
              aria-pressed={addMode === "generate"}
              disabled={busy}
              onClick={() => {
                setAddMode("generate");
                setFile(undefined);
              }}
            >
              Generate with Image Harness
            </button>
          </div>
          {addMode === "generate" && (
            <div className="manga-library-generation-context">
              <p>
                {after
                  ? `Continue from page ${after}. `
                  : "Create a new page. "}
                Artwork around this position, saved page prompts and character
                references are included automatically to keep the story and
                appearance consistent.
                {before &&
                  ` Page ${before} is included as the following boundary.`}
              </p>
              <p className="muted">
                {generation.data?.connection.label || "Image Harness MCP"} ·{" "}
                {generation.data?.connection.configured
                  ? "Configured"
                  : generation.loading
                    ? "Checking connection…"
                    : "Not configured"}
                {generation.data?.connection.message
                  ? ` · ${generation.data.connection.message}`
                  : ""}
              </p>
              <ErrorNotice error={generation.error} retry={generation.reload} />
            </div>
          )}
          <form
            onSubmit={addMode === "upload" ? upload : generate}
            aria-label={
              addMode === "upload" ? "Add manga page" : "Generate manga page"
            }
            className={
              addMode === "upload"
                ? "manga-library-upload-form"
                : "manga-library-generation-form"
            }
          >
            <Field label="Page label">
              <input
                ref={labelInput}
                value={label}
                onChange={(event) => setLabel(event.target.value)}
                pattern={labelPattern}
                maxLength={18}
                title="Use a page number of up to 9 digits, optionally followed by an underscore and up to 8 letters, such as 123_a."
                required
                disabled={busy}
                autoComplete="off"
                placeholder="123_a"
              />
            </Field>
            {addMode === "upload" ? (
              <>
                <Field label="Page image">
                  <input
                    ref={fileInput}
                    type="file"
                    accept="image/png,image/jpeg,image/webp,.png,.jpg,.jpeg,.webp"
                    onChange={(event) => setFile(event.target.files?.[0])}
                    required
                    disabled={busy}
                  />
                </Field>
                <button className="primary" disabled={busy || !file}>
                  {action.busy ? "Saving page…" : "Save page"}
                </button>
              </>
            ) : (
              <>
                <Field label="What happens on this page">
                  <textarea
                    aria-label="What happens on this page"
                    value={prompt}
                    onChange={(event) => setPrompt(event.target.value)}
                    disabled={busy}
                    maxLength={8000}
                    rows={4}
                    placeholder="Optional: describe the new scene, dialogue or action. Leave blank to continue naturally from the preceding page."
                  />
                </Field>
                <div className="manga-library-generation-options">
                  <Field label="Image model">
                    <select
                      aria-label="Image model"
                      value={imageOptions.model}
                      disabled={busy}
                      onChange={(event) =>
                        setImageOptions({
                          ...imageOptions,
                          model: event.target.value,
                        })
                      }
                    >
                      {!imageModels.includes(imageOptions.model) && (
                        <option value={imageOptions.model}>
                          {imageOptions.model}
                        </option>
                      )}
                      {imageModels.map((model) => (
                        <option key={model} value={model}>
                          {model}
                        </option>
                      ))}
                    </select>
                  </Field>
                  <Field label="Image quality">
                    <select
                      aria-label="Image quality"
                      value={imageOptions.quality}
                      disabled={busy}
                      onChange={(event) =>
                        setImageOptions({
                          ...imageOptions,
                          quality: event.target
                            .value as MangaPageGeneration["options"]["quality"],
                        })
                      }
                    >
                      <option value="low">Low</option>
                      <option value="medium">Medium</option>
                      <option value="high">High</option>
                    </select>
                  </Field>
                </div>
                <button
                  className="primary"
                  disabled={busy || !generation.data?.connection.configured}
                >
                  {generationLive
                    ? "Generating page…"
                    : action.busy
                      ? "Starting image…"
                      : "Generate and insert page"}
                </button>
              </>
            )}
          </form>
          <small>
            {addMode === "upload"
              ? "PNG, JPEG or WebP. Generated pages appear here automatically."
              : "The finished image is saved at this label and opens here automatically. You can leave this view while generation continues."}
          </small>
        </section>
      )}

      {resource.loading && !resource.data && <Loading />}
      {resource.data && !pages.length && (
        <Empty title="Your finished pages belong here.">
          <p>
            Complete a page in the manga tools or add an image you made
            elsewhere. You can also place numbered image files directly in the
            folder above.
          </p>
          <button className="primary" onClick={() => openAdd("1")}>
            Add your first page
          </button>
        </Empty>
      )}

      {pages.length > 0 && (
        <>
          <div className="manga-library-viewbar">
            <div className="segmented" aria-label="Manga page view">
              <button aria-pressed={!reading} onClick={() => setReading(false)}>
                Page library
              </button>
              <button aria-pressed={reading} onClick={() => setReading(true)}>
                Read pages
              </button>
            </div>
            <span className="muted" aria-live="polite">
              {pages.length} saved page{pages.length === 1 ? "" : "s"}
            </span>
          </div>

          {!reading ? (
            <section
              className="manga-library-grid"
              aria-label="Finished manga pages"
            >
              {pages.map((page) => (
                <button
                  key={page.label}
                  className="manga-library-thumbnail"
                  aria-label={`Read page ${page.label}`}
                  onClick={() => {
                    setSelected(page.label);
                    setReading(true);
                  }}
                >
                  <span className="manga-library-thumbnail-art">
                    <PageImage page={page} thumbnail />
                  </span>
                  <span className="manga-library-thumbnail-caption">
                    <strong>Page {page.label}</strong>
                    <small>
                      {page.chapter
                        ? `Chapter ${page.chapter}`
                        : `${page.width} × ${page.height}`}
                      {page.scene ? ` · Scene ${page.scene}` : ""}
                    </small>
                  </span>
                </button>
              ))}
            </section>
          ) : current ? (
            <section className="manga-library-reader" aria-label="Manga reader">
              <div className="manga-library-reader-toolbar">
                <div className="manga-library-navigation">
                  <button
                    aria-label="Previous page"
                    disabled={index === 0}
                    onClick={() => setSelected(pages[index - 1].label)}
                  >
                    ← <span>Previous</span>
                  </button>
                  <label>
                    <span className="manga-library-sr-only">
                      Go to manga page
                    </span>
                    <select
                      aria-label="Go to manga page"
                      value={current.label}
                      onChange={(event) => setSelected(event.target.value)}
                    >
                      {pages.map((page) => (
                        <option key={page.label} value={page.label}>
                          Page {page.label}
                        </option>
                      ))}
                    </select>
                  </label>
                  <button
                    aria-label="Next page"
                    disabled={index === pages.length - 1}
                    onClick={() => setSelected(pages[index + 1].label)}
                  >
                    <span>Next</span> →
                  </button>
                </div>
                <label className="manga-library-size">
                  <span className="manga-library-sr-only">Page size</span>
                  <select
                    aria-label="Page size"
                    value={zoom}
                    onChange={(event) => setZoom(event.target.value)}
                  >
                    <option value="fit">Fit page</option>
                    <option value="width">Fit width</option>
                    <option value="actual">Actual size</option>
                  </select>
                </label>
                <a
                  className="button"
                  href={downloadUrl}
                  download={current.filename}
                >
                  Download page
                </a>
              </div>
              <div className={`manga-library-stage manga-library-zoom-${zoom}`}>
                <PageImage key={current.label} page={current} />
              </div>
              {!adding && <ErrorNotice error={action.error} />}
              <div className="manga-library-page-details">
                <div>
                  <h2>Page {current.label}</h2>
                  <p className="muted">
                    {index + 1} of {pages.length}
                    {current.chapter ? ` · Chapter ${current.chapter}` : ""}
                    {current.scene ? ` · Scene ${current.scene}` : ""}
                    {` · ${current.width} × ${current.height}`}
                  </p>
                  <button
                    disabled={busy}
                    onClick={() =>
                      openAdd(
                        insertedLabel(current.label, pages),
                        current.label,
                      )
                    }
                  >
                    Insert after this page
                  </button>
                </div>
                <form
                  onSubmit={renamePage}
                  aria-label="Rename manga page"
                  className="manga-library-rename"
                >
                  <Field label="New page label">
                    <input
                      value={rename}
                      onChange={(event) => setRename(event.target.value)}
                      pattern={labelPattern}
                      maxLength={18}
                      title="Use a page number of up to 9 digits, optionally followed by an underscore and up to 8 letters, such as 123_a."
                      autoComplete="off"
                      required
                      disabled={busy}
                    />
                  </Field>
                  <button
                    disabled={busy || rename.toLowerCase() === current.label}
                  >
                    Rename page
                  </button>
                </form>
              </div>
              <p className="manga-library-keyboard muted">
                Use ← and → to turn pages. Escape returns to the library.
              </p>
            </section>
          ) : null}
        </>
      )}
    </div>
  );
}
