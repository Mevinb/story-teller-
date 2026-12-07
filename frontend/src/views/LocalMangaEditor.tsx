import { useId, useRef, useState, type FormEvent } from "react";
import { useAction } from "../hooks";
import { Dialog, ErrorNotice } from "../components/ui";
import {
  lineTypes,
  panelAngles,
  panelShots,
  panelSizes,
  type LocalMangaCharacter,
  type LocalMangaPage,
  type LocalMangaPanel,
  type LocalMangaScript,
  type MangaLine,
} from "../types";

const focuses = [
  "interaction",
  "faces",
  "hands",
  "detail",
  "environment",
] as const;
const regions = ["full", "upper_body", "face", "hands"] as const;
const clone = <T,>(value: T): T => structuredClone(value);
type PanelDraft = LocalMangaPanel & { key: string };

function Choice({
  label,
  value,
  options,
  change,
}: {
  label: string;
  value: string;
  options: readonly string[];
  change: (value: string) => void;
}) {
  return (
    <label>
      {label}
      <select value={value} onChange={(event) => change(event.target.value)}>
        {!options.includes(value) && <option value={value}>{value}</option>}
        {options.map((option) => (
          <option key={option} value={option}>
            {option.replaceAll("_", " ")}
          </option>
        ))}
      </select>
    </label>
  );
}

export function LocalMangaEditor({
  page,
  onClose,
  onSave,
  onReload,
}: {
  page: LocalMangaPage;
  onClose: () => void;
  onSave: (revision: number, script: LocalMangaScript) => Promise<void>;
  onReload: () => Promise<LocalMangaPage>;
}) {
  const nextKey = useRef(0);
  const labelId = useId();
  const drafts = (script: LocalMangaScript): PanelDraft[] =>
    script.panels.map((panel) => ({
      ...clone(panel),
      key: `panel-${nextKey.current++}`,
    }));
  const [panels, setPanels] = useState<PanelDraft[]>(() =>
    drafts(page.script!),
  );
  const [hook, setHook] = useState(page.script?.page_turn_hook || "");
  const [revision, setRevision] = useState(page.revision || 1);
  const [panelIndex, setPanelIndex] = useState(0);
  const action = useAction();
  const current = panels[panelIndex];
  const names = page.allowed_names || [];
  const update = (changes: Partial<LocalMangaPanel>) =>
    setPanels((previous) =>
      previous.map((panel, index) =>
        index === panelIndex ? { ...panel, ...changes } : panel,
      ),
    );
  const updateActor = (index: number, changes: Partial<LocalMangaCharacter>) =>
    update({
      characters: current.characters.map((actor, actorIndex) =>
        actorIndex === index ? { ...actor, ...changes } : actor,
      ),
    });
  const updateLine = (index: number, changes: Partial<MangaLine>) =>
    update({
      dialogue: current.dialogue.map((line, lineIndex) =>
        lineIndex === index ? { ...line, ...changes } : line,
      ),
    });
  const addPanel = () => {
    const added: PanelDraft = {
      key: `panel-${nextKey.current++}`,
      size: "medium",
      shot: "medium",
      angle: "eye_level",
      setting: current.setting,
      lighting: current.lighting,
      description: "",
      focus: "environment",
      wardrobe_stage: current.wardrobe_stage,
      characters: [],
      extras: "",
      dialogue: [],
    };
    setPanels((previous) => [
      ...previous.slice(0, panelIndex + 1),
      added,
      ...previous.slice(panelIndex + 1),
    ]);
    setPanelIndex(panelIndex + 1);
  };
  const removePanel = () => {
    setPanels((previous) =>
      previous.filter((_, index) => index !== panelIndex),
    );
    setPanelIndex(Math.max(0, panelIndex - 1));
  };
  const movePanel = (direction: -1 | 1) => {
    const target = panelIndex + direction;
    setPanels((previous) => {
      const next = [...previous];
      [next[panelIndex], next[target]] = [next[target], next[panelIndex]];
      return next;
    });
    setPanelIndex(target);
  };
  const save = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    action.run(() =>
      onSave(revision, {
        page_turn_hook: hook,
        panels: panels.map(({ key: _key, ...panel }) => panel),
      }),
    );
  };
  const reload = () =>
    action.run(async () => {
      const latest = await onReload();
      if (!latest.script)
        throw new Error("This page no longer has an editable storyboard.");
      setPanels(drafts(latest.script));
      setHook(latest.script.page_turn_hook || "");
      setRevision(latest.revision || 1);
      setPanelIndex(0);
    });
  const missingDescriptions = panels.some((panel) => !panel.description.trim());
  const availableNames = names.filter(
    (name) => !current.characters.some((actor) => actor.name === name),
  );

  return (
    <Dialog
      title={`Edit page ${page.display_number ?? page.number} storyboard`}
      onClose={() => !action.busy && onClose()}
    >
      <form onSubmit={save} className="local-manga-editor">
        <p className="muted">
          Chapter {page.chapter} · Scene {page.scene} · Revision {revision}.
          Saving uses no Groq or Qwen request. Lettering changes reuse the saved
          art; visual changes need a new image when you are ready.
        </p>
        <p className="local-manga-editor-guidance">
          Choose the panels this scene needs. Character names come from the
          source scene; story identities and wardrobe continuity are retained.
        </p>
        <fieldset disabled={action.busy}>
          <label>
            Page-turn hook
            <input
              value={hook}
              maxLength={300}
              onChange={(event) => setHook(event.target.value)}
            />
          </label>
          <div className="local-manga-editor-layout">
            <nav
              className="local-manga-panel-list"
              aria-label="Storyboard panels"
            >
              {panels.map((panel, index) => (
                <button
                  type="button"
                  key={panel.key}
                  aria-pressed={panelIndex === index}
                  onClick={() => setPanelIndex(index)}
                >
                  <strong>Panel {index + 1}</strong>
                  <span>{panel.description || "Describe this panel"}</span>
                </button>
              ))}
              <button
                type="button"
                onClick={addPanel}
                disabled={panels.length >= 8}
              >
                Add panel
              </button>
              <p className="muted">
                {panels.length} of 8 possible panels on this page.
              </p>
            </nav>
            <section
              className="local-manga-panel-editor"
              aria-label={`Editing panel ${panelIndex + 1}`}
            >
              <div className="section-heading">
                <h3>Panel {panelIndex + 1}</h3>
                <div className="actions">
                  <button
                    type="button"
                    onClick={() => movePanel(-1)}
                    disabled={panelIndex === 0}
                  >
                    Move earlier
                  </button>
                  <button
                    type="button"
                    onClick={() => movePanel(1)}
                    disabled={panelIndex === panels.length - 1}
                  >
                    Move later
                  </button>
                  <button
                    type="button"
                    onClick={removePanel}
                    disabled={panels.length === 1}
                  >
                    Remove panel
                  </button>
                </div>
              </div>
              <label>
                <span id={`${labelId}-description`}>Description</span>
                <textarea
                  aria-labelledby={`${labelId}-description`}
                  value={current.description}
                  rows={4}
                  required
                  maxLength={1400}
                  onChange={(event) =>
                    update({ description: event.target.value })
                  }
                />
              </label>
              <div className="local-manga-editor-fields">
                <label>
                  Location
                  <input
                    value={current.setting}
                    maxLength={160}
                    onChange={(event) =>
                      update({ setting: event.target.value })
                    }
                  />
                </label>
                <label>
                  Lighting
                  <input
                    value={current.lighting}
                    maxLength={160}
                    onChange={(event) =>
                      update({ lighting: event.target.value })
                    }
                  />
                </label>
                <Choice
                  label="Panel size"
                  value={current.size}
                  options={panelSizes}
                  change={(size) => update({ size })}
                />
                <Choice
                  label="Camera shot"
                  value={current.shot}
                  options={panelShots}
                  change={(shot) => update({ shot })}
                />
                <Choice
                  label="Camera angle"
                  value={current.angle}
                  options={panelAngles}
                  change={(angle) => update({ angle })}
                />
                <Choice
                  label="Focus"
                  value={current.focus}
                  options={focuses}
                  change={(focus) =>
                    update({ focus: focus as LocalMangaPanel["focus"] })
                  }
                />
              </div>
              <label>
                <span id={`${labelId}-background`}>Background details</span>
                <textarea
                  aria-labelledby={`${labelId}-background`}
                  value={current.extras}
                  rows={2}
                  maxLength={700}
                  onChange={(event) => update({ extras: event.target.value })}
                />
              </label>
              <div className="section-heading local-manga-editor-heading">
                <h4>Characters in this panel</h4>
                <button
                  type="button"
                  disabled={
                    !availableNames.length || current.characters.length >= 10
                  }
                  onClick={() =>
                    update({
                      characters: [
                        ...current.characters,
                        {
                          name: availableNames[0],
                          visible_region: "full",
                          outfit: "",
                          coverage: "",
                          expression: "",
                          pose: "",
                          action: "",
                        },
                      ],
                    })
                  }
                >
                  Add character
                </button>
              </div>
              {!current.characters.length && (
                <p className="muted">
                  No named characters are visible in this panel.
                </p>
              )}
              {current.characters.map((actor, index) => (
                <fieldset
                  key={`${current.key}-${index}`}
                  className="local-manga-actor"
                  aria-label={`Character ${index + 1}`}
                >
                  <legend>{actor.name}</legend>
                  <div className="local-manga-editor-fields">
                    <Choice
                      label="Character name"
                      value={actor.name}
                      options={names.filter(
                        (name) =>
                          name === actor.name ||
                          !current.characters.some(
                            (other) => other.name === name,
                          ),
                      )}
                      change={(name) => updateActor(index, { name })}
                    />
                    <Choice
                      label="Visible region"
                      value={actor.visible_region || "full"}
                      options={regions}
                      change={(value) => {
                        const visible_region = value as NonNullable<
                          LocalMangaCharacter["visible_region"]
                        >;
                        updateActor(index, {
                          visible_region,
                          ...(value === "face"
                            ? { outfit: "", coverage: "", pose: "", action: "" }
                            : value === "hands"
                              ? { outfit: "", coverage: "", expression: "" }
                              : {}),
                        });
                      }}
                    />
                    {actor.visible_region !== "face" &&
                      actor.visible_region !== "hands" && (
                        <>
                          <label>
                            Visible outfit
                            <input
                              value={actor.outfit}
                              maxLength={300}
                              onChange={(event) =>
                                updateActor(index, {
                                  outfit: event.target.value,
                                })
                              }
                            />
                          </label>
                          <label>
                            Visible covering
                            <input
                              value={actor.coverage || ""}
                              maxLength={200}
                              onChange={(event) =>
                                updateActor(index, {
                                  coverage: event.target.value,
                                })
                              }
                            />
                          </label>
                        </>
                      )}
                    {actor.visible_region !== "hands" && (
                      <label>
                        Expression
                        <input
                          value={actor.expression}
                          maxLength={200}
                          onChange={(event) =>
                            updateActor(index, {
                              expression: event.target.value,
                            })
                          }
                        />
                      </label>
                    )}
                    {actor.visible_region !== "face" && (
                      <>
                        <label>
                          Pose
                          <input
                            value={actor.pose}
                            maxLength={200}
                            onChange={(event) =>
                              updateActor(index, { pose: event.target.value })
                            }
                          />
                        </label>
                        <label>
                          Action
                          <input
                            value={actor.action}
                            maxLength={240}
                            onChange={(event) =>
                              updateActor(index, { action: event.target.value })
                            }
                          />
                        </label>
                      </>
                    )}
                  </div>
                  <button
                    type="button"
                    onClick={() =>
                      update({
                        characters: current.characters.filter(
                          (_, actorIndex) => actorIndex !== index,
                        ),
                      })
                    }
                  >
                    Remove character
                  </button>
                </fieldset>
              ))}
              <div className="section-heading local-manga-editor-heading">
                <h4>Dialogue and lettering</h4>
                <button
                  type="button"
                  disabled={current.dialogue.length >= 6}
                  onClick={() =>
                    update({
                      dialogue: [
                        ...current.dialogue,
                        {
                          speaker: current.characters[0]?.name || "",
                          type: "speech",
                          text: "",
                        },
                      ],
                    })
                  }
                >
                  Add dialogue
                </button>
              </div>
              {current.dialogue.map((line, index) => (
                <fieldset
                  className="local-manga-line"
                  key={`${current.key}-line-${index}`}
                  aria-label={`Dialogue ${index + 1}`}
                >
                  <legend>Line {index + 1}</legend>
                  <div className="local-manga-editor-fields">
                    <label>
                      Speaker
                      <select
                        value={line.speaker}
                        onChange={(event) =>
                          updateLine(index, { speaker: event.target.value })
                        }
                      >
                        <option value="">Unattributed / narration</option>
                        {[
                          ...new Set([...names, line.speaker].filter(Boolean)),
                        ].map((name) => (
                          <option key={name} value={name}>
                            {name}
                          </option>
                        ))}
                      </select>
                    </label>
                    <Choice
                      label="Lettering type"
                      value={line.type}
                      options={lineTypes}
                      change={(value) =>
                        updateLine(index, {
                          type: value as MangaLine["type"],
                          ...(value === "narration" ? { speaker: "" } : {}),
                        })
                      }
                    />
                  </div>
                  <label>
                    <span id={`${labelId}-line-${index}-text`}>Text</span>
                    <textarea
                      aria-labelledby={`${labelId}-line-${index}-text`}
                      value={line.text}
                      rows={2}
                      required
                      maxLength={400}
                      onChange={(event) =>
                        updateLine(index, { text: event.target.value })
                      }
                    />
                  </label>
                  <button
                    type="button"
                    onClick={() =>
                      update({
                        dialogue: current.dialogue.filter(
                          (_, lineIndex) => lineIndex !== index,
                        ),
                      })
                    }
                  >
                    Remove dialogue
                  </button>
                </fieldset>
              ))}
            </section>
          </div>
        </fieldset>
        {missingDescriptions && (
          <p className="notice">Describe every panel before saving.</p>
        )}
        {page.revision !== undefined && page.revision !== revision && (
          <p className="notice">
            This page has a newer saved revision. Your draft is still here;
            reload the saved page before replacing it.
          </p>
        )}
        <ErrorNotice error={action.error} />
        <div className="actions local-manga-editor-footer">
          <button type="button" disabled={action.busy} onClick={onClose}>
            Cancel edits
          </button>
          {(action.error ||
            (page.revision !== undefined && page.revision !== revision)) && (
            <button
              type="button"
              disabled={action.busy}
              onClick={reload}
              title="Replaces this unsaved draft with the latest saved storyboard"
            >
              Reload saved page
            </button>
          )}
          <button
            className="primary"
            type="submit"
            disabled={action.busy || missingDescriptions}
          >
            {action.busy ? "Saving…" : "Save storyboard"}
          </button>
        </div>
      </form>
    </Dialog>
  );
}
