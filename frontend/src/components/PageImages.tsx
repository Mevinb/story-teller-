import { useEffect, useState } from "react";
import { projectUrl, send } from "../api";
import { useAction, useResource } from "../hooks";
import type {
  StoryPageCharacterReference,
  StoryPageImageRender,
  StoryPageImageSettings,
  StoryPageImages,
} from "../types";
import { ErrorNotice } from "./ui";

const defaults: StoryPageImageSettings = {
  model: "gpt-image-2.6-flare",
  quality: "high",
};
const models = ["gpt-image-2.6-flare", "gpt-image-2.6-sunburst", "gpt-image-2"];
const labels = {
  idle: "Ready to generate",
  running: "Generating images",
  stopping: "Finishing current image",
  stopped: "Paused",
  ready: "Images saved",
  failed: "Needs attention",
};
const renderLabels = {
  queued: "Queued",
  rendering: "Generating image",
  ready: "Image saved",
  failed: "Image failed",
  stale: "Image needs updating",
};
const referenceLabels = {
  ready: "Reference saved",
  missing: "Needs generation",
  generating: "Creating reference",
  failed: "Generation failed",
};

export function usePageImages(project: string, active: boolean) {
  const base = projectUrl(project, "/page-prompts/images");
  const resource = useResource<StoryPageImages>(base);
  const action = useAction();
  const [settings, setSettings] = useState(defaults);
  const data = resource.data;
  const live = data?.status === "running" || data?.status === "stopping";
  useEffect(() => {
    if (active) resource.reload();
  }, [active, resource.reload]);
  useEffect(() => {
    if (data?.settings) setSettings(data.settings);
  }, [data?.settings?.model, data?.settings?.quality]);
  useEffect(() => {
    if (active && live && !resource.loading) {
      const timer = setTimeout(resource.reload, 2000);
      return () => clearTimeout(timer);
    }
  }, [active, live, resource.loading, resource.reload]);
  const generate = (number?: number, force = false) =>
    action.run(async () => {
      resource.setData(
        await send<StoryPageImages>(base, {
          action: "start",
          settings,
          ...(number === undefined ? {} : { pages: [number] }),
          ...(force ? { force: true } : {}),
        }),
      );
    });
  const stop = () =>
    action.run(async () => {
      resource.setData(await send<StoryPageImages>(base, { action: "stop" }));
    });
  return {
    resource,
    action,
    settings,
    setSettings,
    live,
    generate,
    stop,
    renders: new Map(
      (data?.renders || []).map((render) => [render.number, render]),
    ),
  };
}

type ImageState = ReturnType<typeof usePageImages>;

export function PageImageSettings({
  images,
  hasPages,
  stale,
  promptsLive,
}: {
  images: ImageState;
  hasPages: boolean;
  stale: boolean;
  promptsLive: boolean;
}) {
  const { resource, action, settings, setSettings, live } = images;
  const data = resource.data;
  const busy = live || action.busy || promptsLive;
  const currentCharacter =
    data?.characters?.find(
      (character) => character.id === data.current_character,
    )?.label || data?.current_character;
  const canGenerate =
    hasPages && !stale && !busy && Boolean(data?.connection?.configured);
  const unavailable = promptsLive
    ? "Finish or pause prompt generation before making page images."
    : stale
      ? "Update the saved prompts before making images."
      : !hasPages
        ? "Generate page prompts first, then make their images here."
        : "";
  return (
    <section className="panel page-images-settings" aria-label="Page images">
      <div className="section-heading">
        <h2>Page images</h2>
        <span className="tag">
          {live && currentCharacter
            ? data.status === "stopping"
              ? "Finishing character reference"
              : "Creating character reference"
            : labels[data?.status || "idle"]}
        </span>
      </div>
      <p>
        Create page images directly from your saved prompts and character
        references. Each finished image is saved in this project. Missing
        character references are created before the page and reused for future
        pages.
      </p>
      <p className="muted">
        {data?.connection?.label || "Image Harness MCP"} ·{" "}
        {data?.connection?.configured ? "Configured" : "Not configured"}
        {data?.connection?.message ? ` · ${data.connection.message}` : ""}
      </p>
      <div className="toolbar story-pages-options">
        <label>
          Image model
          <select
            aria-label="Image model"
            disabled={busy}
            value={settings.model}
            onChange={(e) =>
              setSettings({ ...settings, model: e.target.value })
            }
          >
            {!models.includes(settings.model) && (
              <option value={settings.model}>{settings.model}</option>
            )}
            {models.map((model) => (
              <option key={model} value={model}>
                {model}
              </option>
            ))}
          </select>
        </label>
        <label>
          Image quality
          <select
            aria-label="Image quality"
            disabled={busy}
            value={settings.quality}
            onChange={(e) =>
              setSettings({
                ...settings,
                quality: e.target.value as StoryPageImageSettings["quality"],
              })
            }
          >
            <option value="low">Low</option>
            <option value="medium">Medium</option>
            <option value="high">High</option>
          </select>
        </label>
      </div>
      <div className="actions">
        {live ? (
          <button
            disabled={action.busy || data?.status === "stopping"}
            onClick={images.stop}
          >
            Stop after current image
          </button>
        ) : (
          <button
            className="primary"
            disabled={!canGenerate}
            onClick={() => images.generate()}
          >
            Generate missing page images
          </button>
        )}
        <button disabled={resource.loading} onClick={resource.reload}>
          Refresh images
        </button>
      </div>
      <p role="status">
        {unavailable ||
          data?.message ||
          "Ready images are kept. This generates missing or failed images for the available pages."}
      </p>
      {live && currentCharacter && (
        <p className="muted">Current character: {currentCharacter}</p>
      )}
      {Boolean(data?.pages_total) && (
        <p className="muted">
          {data?.pages_done || 0} of {data?.pages_total} images saved
          {data?.pages_failed ? ` · ${data.pages_failed} failed` : ""}
          {live && data?.current_page
            ? ` · Current page ${data.current_page}`
            : ""}
        </p>
      )}
      {data?.warnings?.map((warning) => (
        <p className="notice" key={warning}>
          {warning}
        </p>
      ))}
      <ErrorNotice
        error={resource.error || action.error || data?.error}
        retry={resource.reload}
      />
      {data?.characters && data.characters.length > 0 && (
        <CharacterReferences characters={data.characters} />
      )}
    </section>
  );
}

function CharacterReferences({
  characters,
}: {
  characters: StoryPageCharacterReference[];
}) {
  const saved = characters.filter(
    (character) => character.status === "ready",
  ).length;
  const provided = characters.filter(
    (character) => character.origin === "provided",
  ).length;
  const generated = characters.filter(
    (character) =>
      character.origin === "generated" && character.status === "ready",
  ).length;
  return (
    <details className="page-character-references">
      <summary>
        Character references · {saved} saved
        {characters.length > saved
          ? ` · ${characters.length - saved} pending`
          : ""}
      </summary>
      <p className="muted">
        {provided} provided · {generated} auto-generated. Saved images and
        descriptions are reused whenever these characters appear.
      </p>
      <div className="page-character-grid">
        {characters.map((character) => (
          <article
            key={character.id}
            className="page-character-reference"
            aria-label={`${character.label || character.name} character reference`}
          >
            <h3>{character.label || character.name}</h3>
            <p className="page-character-labels">
              <span className="tag">
                {character.origin === "provided"
                  ? "Provided reference"
                  : character.url
                    ? "Auto-generated"
                    : "Automatic reference"}
              </span>
              <span className="muted">{referenceLabels[character.status]}</span>
            </p>
            {character.url && (
              <a href={character.url} target="_blank" rel="noreferrer">
                <img
                  className="page-character-preview"
                  src={`${character.url}${character.url.includes("?") ? "&" : "?"}v=${character.generated_at || 0}`}
                  alt={`${character.label || character.name} reference`}
                  loading="lazy"
                />
              </a>
            )}
            <h4>Saved description</h4>
            <p>{character.description || "No saved description yet."}</p>
            {character.status === "missing" && (
              <p className="muted">
                Created automatically before a page needs this character.
              </p>
            )}
            <ErrorNotice error={character.error} />
            {character.url && (
              <a
                className="button"
                href={character.url}
                download={`${character.id}.png`}
              >
                Download reference
              </a>
            )}
          </article>
        ))}
      </div>
    </details>
  );
}

export function PageImage({
  number,
  images,
  disabled,
}: {
  number: number;
  images: ImageState;
  disabled: boolean;
}) {
  const render: StoryPageImageRender | undefined = images.renders.get(number);
  const hasImage = Boolean(render?.url);
  const source = render?.url
    ? `${render.url}${render.url.includes("?") ? "&" : "?"}v=${render.updated_at || 0}`
    : "";
  return (
    <section className="page-image" aria-label={`Page ${number} image`}>
      <div className="section-heading">
        <h4>Page image</h4>
        {render && (
          <span className="tag">
            {render.status === "queued" && !images.live
              ? "Not generated"
              : renderLabels[render.status]}
          </span>
        )}
      </div>
      <div className="actions">
        <button
          disabled={
            disabled ||
            images.live ||
            images.action.busy ||
            !images.resource.data?.connection?.configured
          }
          onClick={() => images.generate(number, hasImage)}
        >
          {hasImage ? "Regenerate image" : "Generate image"}
        </button>
        {render?.url && (
          <a
            className="button"
            href={render.url}
            download={`page_${String(number).padStart(4, "0")}.png`}
          >
            Download image
          </a>
        )}
      </div>
      {render?.missing_references?.length ? (
        <p className="notice">
          Missing character references: {render.missing_references.join(", ")}.{" "}
          They will be created before this page is generated.
        </p>
      ) : null}
      {render?.generated_references?.length ? (
        <p className="muted">
          Auto-generated references: {render.generated_references.join(", ")}.
        </p>
      ) : null}
      <ErrorNotice error={render?.error} />
      {source && (
        <a href={render?.url} target="_blank" rel="noreferrer">
          <img
            className="page-image-preview"
            src={source}
            alt={`Generated page ${number}`}
            loading="lazy"
          />
        </a>
      )}
    </section>
  );
}
