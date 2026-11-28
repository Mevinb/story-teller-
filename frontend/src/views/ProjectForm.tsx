import { useEffect, useState } from "react";
import { projectUrl, send, splitList } from "../api";
import type { Catalog, Character, StoryState } from "../types";
import { useAction, useResource } from "../hooks";
import {
  ErrorNotice,
  Field,
  Loading,
  PageTitle,
  useUi,
} from "../components/ui";
interface Form {
  title: string;
  genre: string;
  premise: string;
  setting: string;
  themes: string;
}
const blank: Form = {
  title: "",
  genre: "Fantasy",
  premise: "",
  setting: "",
  themes: "",
};

function getMasterPrompt(chapters: number): string {
  const ch = Math.max(3, chapters || 8);
  const beats = ch * 3;
  const act1 = Math.max(1, Math.round(beats * 0.25));
  const act2a = Math.max(act1 + 1, Math.round(beats * 0.5));
  const act2b = Math.max(act2a + 1, Math.round(beats * 0.75));
  const act3Start = act2b + 1;

  return `You are a master story architect and developmental editor. I have a story idea/premise that I want to format specifically for my story generation engine (Story Teller).

Please take the story idea we have been discussing and structure it into a complete, narrative blueprint following these exact specifications:

1. PACING & CHAPTER-BEAT ARCHITECTURE:
- Target Story Length: ${ch} Chapters.
- CRITICAL PACING RULE: The story generation engine requires exactly 3 sequential scene beats per chapter.
  Therefore, you MUST provide exactly ${beats} numbered sequential story beats (3 beats × ${ch} chapters).
- Narrative Arc Distribution:
  * Beats 1 to ${act1} (Act 1 / Setup): Hook, establish the world/atmosphere, introduce main characters, and launch the inciting incident.
  * Beats ${act1 + 1} to ${act2a} (Act 2A / Rising Action): Escalating obstacles, discoveries, alliances/conflicts leading directly to a game-changing Midpoint shift (Beat ${act2a}).
  * Beats ${act2a + 1} to ${act2b} (Act 2B / Escalation & Crisis): High-stakes complications, dark night of the soul, enemies closing in, ticking clock.
  * Beats ${act3Start} to ${beats} (Act 3 / Climax & Resolution): Final showdown/confrontation, core thematic resolution, and emotional aftermath.
- Granularity Rule: Do NOT write vague summaries (e.g., "They travel and talk about their past"). Each beat MUST describe a concrete, observable scene: [Character + Immediate Goal + Obstacle/Twist + Observable Consequence].

2. REQUIRED OUTPUT STRUCTURE:
Provide the output formatted as clean JSON (or clear markdown with these exact keys):
{
  "title": "Evocative, compelling story title",
  "genre": "Story genre (e.g., Dark Fantasy, Sci-Fi, Psychological Thriller, Horror, Mystery, Romance)",
  "setting": "World setting, time period, location, and atmosphere",
  "themes": ["theme 1", "theme 2", "theme 3"],
  "characters": {
    "Character Name": {
      "role": "Protagonist / Antagonist / Mentor / Ally",
      "description": "Background, core motivation, and internal conflict",
      "traits": ["trait 1", "trait 2", "trait 3"]
    }
  },
  "steps": [
    "Beat 1: Clear, concrete scene description (who does what, where, and consequence)...",
    "Beat 2: ...",
    "... exactly ${beats} numbered sequential beats ..."
  ]
}`;
}

function parseExternalAiOutput(rawText: string) {
  if (!rawText || !rawText.trim()) return null;
  let text = rawText.trim();

  // Strip <think> reasoning tags if any
  text = text
    .replace(
      /<(?:think|thought|reasoning|analysis)>[\s\S]*?<\/(?:think|thought|reasoning|analysis)>/gi,
      "",
    )
    .trim();

  // 1. Try parsing JSON block or raw JSON
  const jsonMatch = text.match(/```(?:json)?\s*([\s\S]*?)```/i);
  const jsonCandidate = jsonMatch
    ? jsonMatch[1].trim()
    : text.startsWith("{")
      ? text
      : null;

  if (jsonCandidate) {
    try {
      const data = JSON.parse(jsonCandidate);
      if (
        data &&
        (data.title || data.steps || data.characters || data.setting)
      ) {
        return {
          title: typeof data.title === "string" ? data.title : "",
          genre: typeof data.genre === "string" ? data.genre : "",
          setting: typeof data.setting === "string" ? data.setting : "",
          themes: Array.isArray(data.themes)
            ? data.themes.map(String)
            : data.themes
              ? [String(data.themes)]
              : [],
          characters:
            typeof data.characters === "object" && data.characters
              ? (data.characters as Record<string, Character>)
              : {},
          steps: Array.isArray(data.steps) ? data.steps.map(String) : [],
          summary: typeof data.summary === "string" ? data.summary : "",
        };
      }
    } catch {
      // Continue to regex parsing
    }
  }

  // 2. Regex parsing for markdown / labeled text
  const titleMatch = text.match(
    /(?:^|\n)\s*(?:#+\s*)?(?:title|story title)\s*[:=]\s*([^\n\r]+)/i,
  );
  const genreMatch = text.match(
    /(?:^|\n)\s*(?:#+\s*)?(?:genre)\s*[:=]\s*([^\n\r]+)/i,
  );
  const settingMatch = text.match(
    /(?:^|\n)\s*(?:#+\s*)?(?:setting|world|world setting)\s*[:=]\s*([^\n\r]+)/i,
  );
  const themesMatch = text.match(
    /(?:^|\n)\s*(?:#+\s*)?(?:themes?)\s*[:=]\s*([^\n\r]+)/i,
  );

  const steps: string[] = [];
  const stepLines = text.match(
    /^\s*(?:\d+[\.\)]|Beat\s*\d+[:\.]?)\s*([^\n\r]+)/gim,
  );
  if (stepLines) {
    for (const line of stepLines) {
      const cleaned = line
        .replace(/^\s*(?:\d+[\.\)]|Beat\s*\d+[:\.]?)\s*/i, "")
        .trim();
      if (cleaned.length > 10) {
        steps.push(cleaned);
      }
    }
  }

  const characters: Record<string, Character> = {};
  const charSectionMatch = text.match(
    /(?:characters?|cast)\s*[:\n]([\s\S]*?)(?:(?:\n\s*#+\s*|\n\s*steps|\n\s*beats|\n\s*setting|\n\s*themes)|$)/i,
  );
  if (charSectionMatch) {
    const charLines = charSectionMatch[1].split("\n");
    for (const cl of charLines) {
      const cm = cl.match(
        /^[\*\-\•]?\s*[\*\_]*([A-Z][A-Za-z0-9\s\'-]{1,30})[\*\_]*\s*(?:\(([^)]+)\))?\s*[:\-]\s*(.+)/,
      );
      if (cm) {
        const cname = cm[1].trim();
        const role = cm[2] ? cm[2].trim() : "Character";
        const desc = cm[3] ? cm[3].trim() : "";
        characters[cname] = { role, description: desc, traits: [] };
      }
    }
  }

  if (
    titleMatch ||
    steps.length > 0 ||
    Object.keys(characters).length > 0 ||
    settingMatch
  ) {
    return {
      title: titleMatch ? titleMatch[1].trim().replace(/^["']|["']$/g, "") : "",
      genre: genreMatch ? genreMatch[1].trim().replace(/^["']|["']$/g, "") : "",
      setting: settingMatch
        ? settingMatch[1].trim().replace(/^["']|["']$/g, "")
        : "",
      themes: themesMatch
        ? themesMatch[1]
            .split(",")
            .map((t) => t.trim().replace(/^["']|["']$/g, ""))
            .filter(Boolean)
        : [],
      characters,
      steps,
      summary: "",
    };
  }

  return null;
}

export function ProjectForm({
  project,
  active = true,
  onSaved,
  onDeleted,
}: {
  project?: string;
  active?: boolean;
  onSaved: (name: string) => void;
  onDeleted: () => void;
}) {
  const catalog = useResource<Catalog>("/api/models");
  const resource = useResource<{ state: StoryState }>(
    project ? projectUrl(project) : null,
  );
  const [form, setForm] = useState<Form>(blank);
  const [characters, setCharacters] = useState<Record<string, Character>>({});
  const [character, setCharacter] = useState({
    name: "",
    description: "",
    traits: "",
  });
  const [editingName, setEditingName] = useState<string>();
  const [dirty, setDirty] = useState(false);
  const [draftText, setDraftText] = useState("");
  const [archMode, setArchMode] = useState<"continue" | "rearchitect" | "auto">(
    "continue",
  );
  const [targetScope, setTargetScope] = useState<string>("auto");
  const [customBeats, setCustomBeats] = useState<number>(48);
  const [archBusy, setArchBusy] = useState(false);
  const [promptChapters, setPromptChapters] = useState<number>(8);
  const [copied, setCopied] = useState<boolean>(false);
  const [storyGrasp, setStoryGrasp] = useState<{
    mode_applied?: string;
    cutoff_point?: string;
    central_conflict?: string;
  } | null>(null);

  const action = useAction(),
    ui = useUi();

  const handleCopyPrompt = () => {
    const text = getMasterPrompt(promptChapters);
    navigator.clipboard
      .writeText(text)
      .then(() => {
        setCopied(true);
        setTimeout(() => setCopied(false), 2500);
        ui.notify("Prompt copied to clipboard! Paste into your AI chat.");
      })
      .catch(() => {
        ui.notify(
          "Could not auto-copy. Please select and copy the prompt text manually.",
        );
      });
  };

  const handleAutoArchitect = () => {
    if (!draftText.trim()) return;

    // Check if user pasted structured output from external AI
    const parsed = parseExternalAiOutput(draftText);
    if (
      parsed &&
      (parsed.steps.length > 0 ||
        Object.keys(parsed.characters).length > 0 ||
        parsed.title)
    ) {
      const formattedPremise = (parsed.steps || [])
        .map((s: string, i: number) => `${i + 1}. ${s}`)
        .join("\n\n");

      setForm((prev) => ({
        ...prev,
        title: parsed.title || prev.title,
        genre: parsed.genre || prev.genre,
        premise: formattedPremise || prev.premise,
        setting: parsed.setting || prev.setting,
        themes:
          parsed.themes.length > 0 ? parsed.themes.join(", ") : prev.themes,
      }));

      if (parsed.characters && Object.keys(parsed.characters).length > 0) {
        setCharacters((prev) => ({
          ...prev,
          ...parsed.characters,
        }));
      }

      setDirty(true);
      ui.notify(
        "Story details and beats successfully imported from AI response!",
      );
      return;
    }

    setArchBusy(true);
    action.run(async () => {
      try {
        const payload: Record<string, any> = {
          idea_text: draftText,
          mode: archMode,
          model: catalog.data?.active,
          setting: form.setting,
          themes: splitList(form.themes),
        };
        if (targetScope === "custom") {
          payload.target_beats = customBeats;
        } else if (targetScope !== "auto") {
          payload.target_chapters = Number(targetScope);
        }

        const result = await send<{
          status: string;
          title?: string;
          genre?: string;
          summary?: string;
          setting?: string;
          themes?: string[];
          characters?: Record<string, Character>;
          steps?: string[];
          story_analysis?: {
            mode_applied?: string;
            cutoff_point?: string;
            central_conflict?: string;
          };
        }>("/api/premise/generate", payload);

        const formattedPremise = (result.steps || [])
          .map((s, i) => `${i + 1}. ${s}`)
          .join("\n\n");

        if (!result.steps || result.steps.length === 0) {
          ui.notify(
            "Generation failed to produce narrative beats. Please try again.",
          );
          return;
        }

        setForm((prev) => ({
          ...prev,
          title:
            result.title &&
            (!prev.title ||
              prev.title === "USER:" ||
              prev.title.startsWith("Untitled"))
              ? result.title
              : prev.title.trim()
                ? prev.title
                : result.title || "",
          genre: result.genre ? result.genre : prev.genre,
          premise: formattedPremise || result.summary || prev.premise,
          setting: result.setting ? result.setting : prev.setting,
          themes:
            result.themes && result.themes.length > 0
              ? result.themes.join(", ")
              : prev.themes,
        }));

        if (result.characters && Object.keys(result.characters).length > 0) {
          setCharacters((prev) => ({
            ...prev,
            ...result.characters,
          }));
        }

        if (result.story_analysis) {
          setStoryGrasp(result.story_analysis);
        }

        setDirty(true);
        ui.notify("Story details and characters auto-populated!");
      } finally {
        setArchBusy(false);
      }
    });
  };

  useEffect(() => {
    if (!resource.data) return;
    const m = resource.data.state.metadata;
    setForm({
      title: m.title || "",
      genre: m.genre || "",
      premise: m.premise || "",
      setting: m.setting || "",
      themes: (m.themes || []).join(", "),
    });
    setCharacters(resource.data.state.characters || {});
    setDirty(false);
  }, [resource.data]);
  useEffect(() => {
    if (!dirty) return;
    const warn = (e: BeforeUnloadEvent) => {
      e.preventDefault();
      e.returnValue = "";
    };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty]);
  useEffect(() => {
    if (active && project && !dirty) resource.reload();
  }, [active, project, resource.reload]);
  const field = (key: keyof Form, label: string, multiline = false) => (
    <Field label={label}>
      {multiline ? (
        <textarea
          rows={key === "premise" ? 7 : 3}
          value={form[key]}
          onChange={(e) => {
            setForm({ ...form, [key]: e.target.value });
            setDirty(true);
          }}
        />
      ) : (
        <input
          required={key === "title"}
          maxLength={key === "title" ? 120 : undefined}
          value={form[key]}
          onChange={(e) => {
            setForm({ ...form, [key]: e.target.value });
            setDirty(true);
          }}
        />
      )}
    </Field>
  );
  return (
    <>
      <PageTitle
        title={project ? "Story details" : "Begin a new story"}
        eyebrow={project ? "Your foundation" : "A blank page, a possibility"}
      />
      <ErrorNotice error={resource.error} retry={resource.reload} />
      {resource.loading && <Loading />}
      <form
        className="panel"
        onSubmit={(e) => {
          e.preventDefault();
          action.run(async () => {
            if (character.name.trim())
              throw new Error(
                "Add the character below before saving the story.",
              );
            const metadata = {
              ...form,
              title: form.title.trim(),
              themes: splitList(form.themes),
            };
            if (!metadata.title) throw new Error("Enter a story title.");
            const result = await send<{ project: string }>(
              project ? projectUrl(project, "/state") : "/api/project/create",
              project ? { metadata, characters } : { ...metadata, characters },
              project ? "PUT" : "POST",
            );
            setDirty(false);
            if (project) resource.reload();
            ui.notify(project ? "Story details saved." : "Story created.");
            onSaved(project || result.project);
          });
        }}
      >
        <fieldset disabled={action.busy || (!!project && !resource.data)}>
          {/* Premise & Story Architect Assistant for New Stories */}
          {!project && (
            <>
              {/* Master Prompt for External AI (ChatGPT / Claude / Gemini) */}
              <div
                style={{
                  background: "rgba(99, 102, 241, 0.08)",
                  border: "1px solid rgba(99, 102, 241, 0.35)",
                  borderRadius: "var(--radius-md, 8px)",
                  padding: "16px",
                  marginBottom: "16px",
                }}
              >
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "flex-start",
                    marginBottom: "8px",
                    flexWrap: "wrap",
                    gap: "8px",
                  }}
                >
                  <div>
                    <h2
                      style={{
                        fontSize: "1.05rem",
                        color: "#a5b4fc",
                        margin: 0,
                      }}
                    >
                      📋 Prompt for External AI (ChatGPT / Claude / Gemini)
                    </h2>
                    <span className="muted" style={{ fontSize: "0.8rem" }}>
                      Copy this instruction prompt into another AI to format
                      your story idea with Story Teller's exact pacing and
                      structure.
                    </span>
                  </div>
                  <span
                    style={{
                      background: "rgba(99, 102, 241, 0.2)",
                      color: "#c7d2fe",
                      padding: "4px 10px",
                      borderRadius: "6px",
                      fontSize: "0.78rem",
                      fontWeight: 600,
                    }}
                  >
                    ⚡ Engine Pacing: 3 Beats/Chapter ({promptChapters * 3}{" "}
                    Beats Total)
                  </span>
                </div>

                <div
                  style={{
                    display: "flex",
                    gap: "10px",
                    alignItems: "center",
                    marginBottom: "10px",
                    flexWrap: "wrap",
                  }}
                >
                  <label
                    style={{
                      fontSize: "0.82rem",
                      color: "var(--text-dim, #a2a2c0)",
                      minWidth: "120px",
                    }}
                  >
                    Target Story Length:
                  </label>
                  <select
                    style={{
                      padding: "6px 12px",
                      fontSize: "0.85rem",
                      background: "rgba(10, 10, 24, 0.8)",
                      borderRadius: "6px",
                      border: "1px solid rgba(255, 255, 255, 0.15)",
                    }}
                    value={promptChapters}
                    onChange={(e) => setPromptChapters(Number(e.target.value))}
                  >
                    <option value={5}>
                      5 Chapters (~15 Beats / Short Story)
                    </option>
                    <option value={8}>
                      8 Chapters (~24 Beats / Standard Story)
                    </option>
                    <option value={12}>
                      12 Chapters (~36 Beats / Novella)
                    </option>
                    <option value={16}>
                      16 Chapters (~48 Beats / Full Novel)
                    </option>
                    <option value={20}>
                      20 Chapters (~60 Beats / Extended Novel)
                    </option>
                    <option value={25}>
                      25 Chapters (~75 Beats / Epic Saga)
                    </option>
                    <option value={30}>
                      30 Chapters (~90 Beats / Dense Manuscript)
                    </option>
                  </select>
                  <button
                    type="button"
                    className="primary"
                    style={{
                      marginLeft: "auto",
                      padding: "6px 14px",
                      fontSize: "0.85rem",
                      cursor: "pointer",
                      display: "flex",
                      alignItems: "center",
                      gap: "6px",
                    }}
                    onClick={handleCopyPrompt}
                  >
                    {copied ? "✅ Copied to Clipboard!" : "📋 Copy Prompt"}
                  </button>
                </div>

                <textarea
                  readOnly
                  rows={6}
                  value={getMasterPrompt(promptChapters)}
                  style={{
                    width: "100%",
                    fontFamily: "var(--font-mono, monospace)",
                    fontSize: "0.8rem",
                    lineHeight: "1.45",
                    background: "rgba(7, 7, 18, 0.85)",
                    color: "#e0e7ff",
                    border: "1px solid rgba(255, 255, 255, 0.1)",
                    borderRadius: "6px",
                    padding: "10px",
                    resize: "vertical",
                  }}
                />
              </div>

              {/* Story Architect Assistant for New Stories */}
              <div
                style={{
                  background: "rgba(139, 92, 246, 0.08)",
                  border: "1px solid rgba(139, 92, 246, 0.35)",
                  borderRadius: "var(--radius-md, 8px)",
                  padding: "16px",
                  marginBottom: "20px",
                }}
              >
                <div
                  className="section-heading"
                  style={{ marginBottom: "8px" }}
                >
                  <h2 style={{ fontSize: "1.05rem", color: "#c4b5fd" }}>
                    ✨ Story Architect — Generate from Draft or Notes
                  </h2>
                  <span className="muted" style={{ fontSize: "0.8rem" }}>
                    Auto-fills title, genre, premise beats, setting & cast
                  </span>
                </div>

                <div
                  style={{
                    display: "grid",
                    gridTemplateColumns: "1.2fr 0.8fr",
                    gap: "12px",
                    marginBottom: "12px",
                  }}
                >
                  <div>
                    <label
                      className="field-label"
                      style={{
                        fontSize: "0.8rem",
                        color: "var(--text-dim, #888)",
                        display: "block",
                        marginBottom: "4px",
                      }}
                    >
                      Generation Strategy
                    </label>
                    <div
                      style={{
                        display: "grid",
                        gridTemplateColumns: "1fr 1fr 1fr",
                        gap: "6px",
                      }}
                    >
                      <button
                        type="button"
                        className={archMode === "continue" ? "primary" : ""}
                        style={{ fontSize: "0.76rem", padding: "6px 4px" }}
                        onClick={() => setArchMode("continue")}
                        title="Grasp written scenes from half-made story and finish the rest of the story"
                      >
                        ⏩ Continue Draft
                      </button>
                      <button
                        type="button"
                        className={archMode === "rearchitect" ? "primary" : ""}
                        style={{ fontSize: "0.76rem", padding: "6px 4px" }}
                        onClick={() => setArchMode("rearchitect")}
                        title="Extract premise & characters, rebuild full story from Chapter 1 to finale"
                      >
                        🔄 From Start
                      </button>
                      <button
                        type="button"
                        className={archMode === "auto" ? "primary" : ""}
                        style={{ fontSize: "0.76rem", padding: "6px 4px" }}
                        onClick={() => setArchMode("auto")}
                        title="Auto-detect draft vs idea"
                      >
                        ⚡ Auto
                      </button>
                    </div>
                  </div>

                  <div>
                    <label
                      className="field-label"
                      style={{
                        fontSize: "0.8rem",
                        color: "var(--text-dim, #888)",
                        display: "block",
                        marginBottom: "4px",
                      }}
                    >
                      Story Scope
                    </label>
                    <select
                      style={{
                        width: "100%",
                        padding: "7px 10px",
                        fontSize: "0.85rem",
                      }}
                      value={targetScope}
                      onChange={(e) => setTargetScope(e.target.value)}
                    >
                      <option value="auto">
                        ⚡ Auto (Match Draft Density & Length)
                      </option>
                      <option value="5">Short Story (5 Ch / ~15 Beats)</option>
                      <option value="8">
                        Standard Story (8 Ch / ~24 Beats)
                      </option>
                      <option value="12">Novella (12 Ch / ~36 Beats)</option>
                      <option value="16">Full Novel (16 Ch / ~48 Beats)</option>
                      <option value="20">
                        Extended Novel (20 Ch / ~60 Beats)
                      </option>
                      <option value="25">Epic Saga (25 Ch / ~75 Beats)</option>
                      <option value="30">
                        Dense Chronicle (30 Ch / ~90 Beats)
                      </option>
                      <option value="40">
                        Massive Manuscript (40 Ch / ~120 Beats)
                      </option>
                      <option value="50">
                        Mega Narrative (50 Ch / ~150 Beats)
                      </option>
                      <option value="custom">Custom Beat Count...</option>
                    </select>
                    {targetScope === "custom" && (
                      <div style={{ marginTop: "6px" }}>
                        <input
                          type="number"
                          min={6}
                          max={150}
                          value={customBeats}
                          onChange={(e) =>
                            setCustomBeats(
                              Math.max(
                                6,
                                Math.min(150, Number(e.target.value) || 6),
                              ),
                            )
                          }
                          placeholder="Beat count (6-150)"
                          style={{
                            width: "100%",
                            padding: "6px 10px",
                            fontSize: "0.85rem",
                          }}
                        />
                      </div>
                    )}
                  </div>
                </div>

                <Field label="Paste external AI response, story draft, or raw outline">
                  <textarea
                    rows={6}
                    value={draftText}
                    onChange={(e) => setDraftText(e.target.value)}
                    placeholder="Paste your external AI response (JSON or Markdown), unfinished story draft, or plot dump here. Auto-Fill will parse characters, world setting, and premise beats into the blueprint below..."
                  />
                </Field>

                <button
                  type="button"
                  className="primary"
                  disabled={archBusy || !draftText.trim()}
                  onClick={handleAutoArchitect}
                  style={{ marginTop: "10px" }}
                >
                  {archBusy
                    ? "✨ Analyzing & Architecting Story..."
                    : "⚡ Auto-Fill Story Details"}
                </button>

                {storyGrasp && (
                  <div
                    style={{
                      background: "rgba(139,92,246,0.15)",
                      border: "1px solid rgba(139,92,246,0.35)",
                      borderRadius: "6px",
                      padding: "10px 12px",
                      marginTop: "12px",
                      fontSize: "0.82rem",
                    }}
                  >
                    <strong>
                      {storyGrasp.mode_applied === "continue"
                        ? "⏩ Story Draft Grasped & Completed"
                        : "🔄 Full Story Re-architected from Beginning"}
                    </strong>
                    {storyGrasp.cutoff_point && (
                      <p
                        style={{ margin: "4px 0 0", color: "var(--text-dim)" }}
                      >
                        <em>Bridge:</em> {storyGrasp.cutoff_point}
                      </p>
                    )}
                    {storyGrasp.central_conflict && (
                      <p style={{ margin: "4px 0 0" }}>
                        <strong>Conflict:</strong> {storyGrasp.central_conflict}
                      </p>
                    )}
                  </div>
                )}
              </div>
            </>
          )}

          <div className="two-col">
            {field("title", "Story title")}
            {field("genre", "Genre")}
          </div>
          {field("premise", "Premise", true)}
          <div className="two-col">
            {field("setting", "Setting", true)}
            {field("themes", "Themes, separated by commas")}
          </div>
          <div className="section-heading">
            <h2>Characters</h2>
            <span>{Object.keys(characters).length} in your cast</span>
          </div>
          <div className="character-list">
            {Object.entries(characters).map(([name, c]) => (
              <article key={name}>
                <div>
                  <strong>{name}</strong>
                  <p>{c.description}</p>
                  <small>{c.traits?.join(" · ")}</small>
                </div>
                <div className="actions">
                  <button
                    type="button"
                    onClick={() => {
                      setEditingName(name);
                      setCharacter({
                        name,
                        description: c.description || "",
                        traits: (c.traits || []).join(", "),
                      });
                    }}
                  >
                    Edit
                  </button>
                  <button
                    type="button"
                    aria-label={`Remove ${name}`}
                    onClick={() => {
                      setCharacters(
                        Object.fromEntries(
                          Object.entries(characters).filter(
                            ([n]) => n !== name,
                          ),
                        ),
                      );
                      setDirty(true);
                    }}
                  >
                    Remove
                  </button>
                </div>
              </article>
            ))}
          </div>
          <div className="inset">
            <div className="three-col">
              {(["name", "description", "traits"] as const).map((key) => (
                <Field
                  key={key}
                  label={
                    key === "traits"
                      ? "Traits, separated by commas"
                      : `Character ${key}`
                  }
                >
                  <input
                    value={character[key]}
                    onChange={(e) =>
                      setCharacter({ ...character, [key]: e.target.value })
                    }
                  />
                </Field>
              ))}
            </div>
            <button
              type="button"
              onClick={() => {
                const name = character.name.trim();
                if (!name) {
                  action.setError("Enter a character name.");
                  return;
                }
                if (characters[name] && editingName !== name) {
                  action.setError("A character with that name already exists.");
                  return;
                }
                const next = { ...characters };
                const previous = editingName ? next[editingName] : {};
                if (editingName) delete next[editingName];
                next[name] = {
                  ...previous,
                  description: character.description,
                  traits: splitList(character.traits),
                };
                setCharacters(next);
                setCharacter({ name: "", description: "", traits: "" });
                setEditingName(undefined);
                setDirty(true);
                action.setError("");
              }}
            >
              {editingName ? "Update character" : "Add character"}
            </button>
            {editingName && (
              <button
                type="button"
                onClick={() => {
                  setCharacter({ name: "", description: "", traits: "" });
                  setEditingName(undefined);
                }}
              >
                Cancel character edit
              </button>
            )}
          </div>
        </fieldset>
        <ErrorNotice error={action.error} />
        <div className="actions">
          <button
            className="primary"
            disabled={action.busy || (!!project && !resource.data)}
          >
            {action.busy
              ? "Saving…"
              : project
                ? "Save details"
                : "Create story"}
          </button>
          {dirty && <small>Unsaved changes</small>}
          {project && (
            <button
              type="button"
              className="danger push-right"
              disabled={action.busy}
              onClick={() =>
                action.run(async () => {
                  if (
                    await ui.confirm(
                      `Reset “${form.title}” to a blank first chapter? Every chapter and all generated story data will be erased — the premise, characters and story details stay.`,
                    )
                  ) {
                    await send(projectUrl(project, "/reset"));
                    resource.reload();
                    ui.notify("Story reset — ready for a fresh chapter one.");
                  }
                })
              }
            >
              Reset story
            </button>
          )}
          {project && (
            <button
              type="button"
              className="danger"
              disabled={action.busy}
              onClick={() =>
                action.run(async () => {
                  if (
                    await ui.confirm(
                      `Delete “${form.title}” and all its chapters permanently?`,
                    )
                  ) {
                    await send(projectUrl(project, "/delete"));
                    onDeleted();
                  }
                })
              }
            >
              Delete story
            </button>
          )}
        </div>
      </form>
    </>
  );
}
