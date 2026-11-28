import { test, expect, type Page } from "@playwright/test";
import { streamReducer, initialStream } from "../src/stream";

const state = {
  metadata: {
    title: "The Quiet Atlas",
    genre: "Mystery",
    premise: "1. Find the map.\n\n2. Follow the coast.",
    setting: "An island archive",
    themes: ["memory"],
  },
  characters: {
    Mira: {
      description: "A mapmaker",
      traits: ["patient"],
      status: "active",
      knowledge: ["The map is incomplete"],
    },
  },
};
const project = {
  name: "atlas",
  title: "The Quiet Atlas",
  genre: "Mystery",
  premise: "A cartographer discovers a coastline that moves.",
  total_chapters: 2,
  word_count: 8400,
  characters: ["Mira"],
};
const catalog = {
  active: "groq:qwen/test",
  backend_mode: "groq",
  groq_models: [{ id: "qwen/test", name: "Qwen writer" }],
  gemini_models: [{ id: "gemini-test", name: "Gemini editor" }],
  openrouter_models: [],
  local_models: [],
  gemini_model: "gemini-test",
};
async function fixtures(page: Page, overrides: Record<string, unknown> = {}) {
  await page.route("**/api/**", async (route) => {
    const url = new URL(route.request().url());
    const data: Record<string, unknown> = {
      "/api/models": catalog,
      "/api/projects": { projects: [project] },
      "/api/project/atlas": { state },
      "/api/project/atlas/state": { state },
      "/api/project/atlas/activity": {
        generation: false,
        combine: false,
        manual: false,
      },
      "/api/project/atlas/chapters": {
        chapters: [
          { number: 1, title: "Chapter 1", words: 4200, status: "completed" },
          { number: 2, title: "Chapter 2", words: 4200, status: "completed" },
        ],
      },
      "/api/project/atlas/chapter/1": {
        chapter: 1,
        title: "Chapter 1",
        content: "The first map lay open.",
      },
      "/api/project/atlas/chapter/2": {
        chapter: 2,
        title: "Chapter 2",
        content: "The coastline shifted in the dark.",
      },
      "/api/project/atlas/image-prompts": {
        status: "ready",
        highlights: [
          {
            title: "The archive",
            context: "Mira finds the map.",
            references: ["Reference 1: Mira"],
            prompt: "Mira examines a map under warm lamplight.",
          },
        ],
      },
      "/api/project/atlas/generate/manual/status": { active: false },
      "/api/project/atlas/combine/versions": {
        versions: [
          { suffix: "latest", label: "Latest (Active)", timestamp: 1 },
        ],
      },
      "/api/project/atlas/combine/version/latest": {
        revised: "A polished story.",
        analysis: "The threads now connect.",
      },
      "/api/project/atlas/continuity": {
        threads: ["Find the original map"],
        seeds: [],
      },
      "/api/jobs": { jobs: [] },
      "/api/vision/status": {
        success: true,
        data: { local: false, cloud: true },
      },
      "/api/settings": {
        settings: {
          BACKEND_MODE: "groq",
          GROQ_API_KEY: "********",
          GROQ_MODEL: "qwen/test",
          WORDS_PER_SCENE_MIN: 500,
        },
      },
      "/api/keys/status": {},
      ...overrides,
    };
    await route.fulfill({
      status: 200,
      json: data[url.pathname] || { status: "ok" },
    });
  });
}
async function fakeStreams(page: Page) {
  await page.addInitScript(() => {
    class FakeSource {
      static CONNECTING = 0;
      static OPEN = 1;
      static CLOSED = 2;
      readyState = 1;
      onmessage: ((e: MessageEvent) => void) | null = null;
      onerror: (() => void) | null = null;
      onopen: (() => void) | null = null;
      url: string;
      constructor(url: string) {
        this.url = url;
        sources.push(this);
        setTimeout(() => this.onopen?.(), 0);
      }
      close() {
        this.readyState = 2;
      }
    }
    const sources: FakeSource[] = [];
    Object.assign(window, {
      EventSource: FakeSource,
      emitStoryEvent: (type: string, payload: unknown, id: string) =>
        sources
          .filter((s) => s.readyState !== 2)
          .forEach((s) =>
            s.onmessage?.({
              data: JSON.stringify({ type, payload }),
              lastEventId: id,
            } as MessageEvent),
          ),
      disconnectStory: () =>
        sources.forEach((s) => {
          s.readyState = 0;
          s.onerror?.();
        }),
      storySources: () => sources.length,
    });
  });
}
async function emit(page: Page, type: string, payload: unknown, id: string) {
  await page.evaluate(
    ({ type, payload, id }) =>
      (
        window as unknown as {
          emitStoryEvent: (type: string, payload: unknown, id: string) => void;
        }
      ).emitStoryEvent(type, payload, id),
    { type, payload, id },
  );
}

test("real Flask: create story, preserve character metadata, and retain stories after reload", async ({
  page,
}) => {
  await page.goto("/");
  await expect(
    page.getByRole("heading", { name: "The Lantern Archive" }),
  ).toBeVisible();
  await page
    .getByRole("button", { name: "+ New story", exact: true })
    .first()
    .click();
  await page
    .getByRole("textbox", { name: "Story title", exact: true })
    .fill("Browser journey");
  await page
    .getByLabel("Premise", { exact: true })
    .fill("A courier brings a letter to an empty city.");
  await page.getByLabel("Character name").fill("Iona");
  await page.getByLabel("Character description").fill("A courier");
  await page
    .getByLabel("Traits, separated by commas", { exact: true })
    .fill("persistent, curious");
  await page
    .getByRole("button", { name: "Add character", exact: true })
    .click();
  await page.getByRole("button", { name: "Create story", exact: true }).click();
  await expect(
    page.getByRole("heading", { name: "Shape the story" }),
  ).toBeVisible();
  await page
    .getByRole("button", { name: "Story details", exact: true })
    .click();
  await expect(
    page.getByRole("textbox", { name: "Story title", exact: true }),
  ).toHaveValue("Browser journey");
  await page
    .getByRole("textbox", { name: "Setting", exact: true })
    .fill("An abandoned coastal city");
  await page.getByRole("button", { name: "Save details", exact: true }).click();
  await expect(
    page.getByRole("status").filter({ hasText: "Story details saved." }),
  ).toBeVisible();
  await page.reload();
  await expect(
    page.getByRole("textbox", { name: "Setting", exact: true }),
  ).toHaveValue("An abandoned coastal city");
});

test("real Flask serves compiled assets and chapters on the same origin", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("/#view=reader&project=browser_fixture");
  await expect(
    page.getByRole("heading", { name: "Read with fresh eyes." }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Chapter 2", exact: false }).click();
  await expect(page.locator(".reader-page")).toContainText("Chapter 2");
  await expect(page.locator('script[type="module"]')).toHaveAttribute(
    "src",
    /\/static\/app\/assets\//,
  );
  expect(errors).toEqual([]);
});

test("library filters and mobile layout have no horizontal overflow", async ({
  page,
}) => {
  await fixtures(page);
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/");
  await page.getByLabel("Search stories").fill("missing");
  await expect(
    page.getByRole("heading", { name: "No matching stories" }),
  ).toBeVisible();
  await page.getByLabel("Search stories").fill("atlas");
  await expect(
    page.getByRole("heading", { name: "The Quiet Atlas" }),
  ).toBeVisible();
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
  await page.screenshot({
    path: "test-results/studio-mobile.png",
    fullPage: true,
  });
});

test("library reset asks for confirmation before clearing the story", async ({
  page,
}) => {
  await fixtures(page);
  let resets = 0;
  await page.route("**/api/project/atlas/reset", async (route) => {
    resets++;
    await route.fulfill({ json: { status: "ok" } });
  });
  await page.goto("/");
  await page.getByRole("button", { name: "Reset", exact: true }).click();
  await expect(page.getByRole("dialog")).toBeVisible();
  await page.getByRole("button", { name: "Keep working" }).click();
  expect(resets).toBe(0);
  await page.getByRole("button", { name: "Reset", exact: true }).click();
  await page.getByRole("button", { name: "Confirm" }).click();
  await expect(
    page.getByRole("status").filter({ hasText: "fresh start" }),
  ).toBeVisible();
  expect(resets).toBe(1);
});

test("reader saves selected chapter and renders prompts as text", async ({
  page,
}) => {
  await fixtures(page);
  let saved: unknown;
  await page.route("**/api/project/atlas/chapter/2", async (route) => {
    if (route.request().method() === "PUT") {
      saved = route.request().postDataJSON();
      await route.fulfill({ json: { status: "ok" } });
    } else
      await route.fulfill({
        json: {
          chapter: 2,
          title: "Chapter 2",
          content: "The coastline shifted in the dark.",
        },
      });
  });
  await page.goto("/#view=reader&project=atlas");
  await page.getByRole("button", { name: "Chapter 2", exact: false }).click();
  await expect(page.locator(".reader-page")).toContainText(
    "The coastline shifted",
  );
  await page.getByRole("button", { name: "Edit chapter", exact: true }).click();
  await page.getByLabel("Chapter prose").fill("A revised coastline.");
  await page.getByRole("button", { name: "Save chapter", exact: true }).click();
  await expect(
    page.getByRole("button", { name: "Chapter 2", exact: false }),
  ).toHaveAttribute("aria-current", "page");
  expect(saved).toEqual({ content: "A revised coastline." });
  await page.getByText("Scene image prompts", { exact: false }).click();
  await expect(
    page.getByText("Mira examines a map under warm lamplight."),
  ).toBeVisible();
});

test("stream reconnect preserves cancellation, deduplicates tokens, and survives tab changes", async ({
  page,
}) => {
  await fixtures(page);
  await fakeStreams(page);
  await page.goto("/#view=generate&project=atlas");
  await page.getByRole("button", { name: "Write chapters" }).click();
  await expect(
    page.getByRole("button", { name: "Stop generation" }),
  ).toBeVisible();
  await emit(page, "chapter_start", { chapter: 3 }, "run:1");
  await emit(page, "scene_start", { scene: 1 }, "run:2");
  await emit(page, "token", "A new shore.", "run:3");
  await emit(page, "token", "A new shore.", "run:3");
  await expect(page.locator(".scene .prose")).toHaveText("A new shore.");
  await page.evaluate(() =>
    (window as unknown as { disconnectStory: () => void }).disconnectStory(),
  );
  await expect(
    page.getByRole("button", { name: "Stop generation" }),
  ).toBeEnabled();
  await page.getByRole("button", { name: "Story bible", exact: true }).click();
  await emit(page, "done", { status: "ok" }, "run:4");
  await page.getByRole("button", { name: "Auto studio", exact: true }).click();
  await expect(
    page.getByRole("button", { name: "Write chapters" }),
  ).toBeVisible();
  await expect(page.locator(".scene .prose")).toHaveText("A new shore.");
});

test("active work reconnects after a page load without starting a generation", async ({
  page,
}) => {
  await fixtures(page, {
    "/api/project/atlas/activity": {
      generation: true,
      combine: false,
      manual: false,
    },
  });
  await fakeStreams(page);
  let starts = 0;
  await page.route("**/api/project/atlas/generate", async (route) => {
    starts++;
    await route.fulfill({ json: { status: "ok" } });
  });
  await page.goto("/#view=generate&project=atlas");
  await expect(
    page.getByRole("button", { name: "Stop generation" }),
  ).toBeVisible();
  expect(starts).toBe(0);
});

test("manual typed scenes and edits use their exact API payloads", async ({
  page,
}) => {
  await fixtures(page, {
    "/api/project/atlas/generate/manual/status": {
      active: true,
      chapter_num: 3,
      chapter_title: "A new shore",
      scenes_completed: 1,
      completed_scenes: [{ text: "The boat arrived." }],
      is_generating: false,
    },
  });
  let typed: unknown, edited: unknown;
  await page.route(
    "**/api/project/atlas/generate/manual/scene/typed",
    async (route) => {
      typed = route.request().postDataJSON();
      await route.fulfill({ json: { status: "ok" } });
    },
  );
  await page.route(
    "**/api/project/atlas/generate/manual/scene/0",
    async (route) => {
      edited = route.request().postDataJSON();
      await route.fulfill({ json: { status: "ok" } });
    },
  );
  await page.goto("/#view=manual&project=atlas");
  await page.getByLabel("Or write your own scene").fill("Mira stepped ashore.");
  await page.getByRole("button", { name: "Add written scene" }).click();
  await expect(page.getByLabel("Or write your own scene")).toHaveValue("");
  expect(typed).toEqual({ text: "Mira stepped ashore." });
  await page.getByRole("button", { name: "Edit scene 1" }).click();
  await page.getByLabel("Scene prose").fill("The boat arrived at dawn.");
  await page.getByRole("button", { name: "Save scene", exact: true }).click();
  await expect(page.getByRole("dialog")).toHaveCount(0);
  expect(edited).toEqual({ text: "The boat arrived at dawn." });
});

test("settings submit only edited fields and keep masked keys out of updates", async ({
  page,
}) => {
  await fixtures(page);
  let submitted: unknown;
  await page.route("**/api/settings", async (route) => {
    if (route.request().method() === "PUT") {
      submitted = route.request().postDataJSON();
      await route.fulfill({ json: { status: "ok" } });
    } else
      await route.fulfill({
        json: {
          settings: {
            BACKEND_MODE: "groq",
            GROQ_API_KEY: "********",
            GROQ_MODEL: "qwen/test",
            WORDS_PER_SCENE_MIN: 500,
          },
        },
      });
  });
  await page.goto("/#view=settings");
  await page.getByLabel("Target scene words · minimum").fill("650");
  await page.getByRole("button", { name: "Save settings" }).click();
  await expect(
    page.getByRole("button", { name: "Save settings" }),
  ).toBeDisabled();
  expect(submitted).toEqual({ settings: { WORDS_PER_SCENE_MIN: 650 } });
});

test("model switch errors stay visible in an accessible dialog", async ({
  page,
}) => {
  await fixtures(page);
  await page.route("**/api/models/switch", (route) =>
    route.fulfill({
      status: 503,
      json: { error: "Provider is temporarily unavailable." },
    }),
  );
  await page.goto("/");
  await page.locator(".model-trigger").click();
  await page.getByRole("button", { name: /Qwen writer/ }).click();
  await expect(page.getByRole("dialog")).toBeVisible();
  await expect(page.getByRole("alert")).toHaveText(
    "Provider is temporarily unavailable.",
  );
  await page.keyboard.press("Escape");
  await expect(page.getByRole("dialog")).toHaveCount(0);
});

test("project edit retains extended character memory", async ({ page }) => {
  await fixtures(page);
  let saved: { characters?: typeof state.characters } = {};
  await page.route("**/api/project/atlas/state", async (route) => {
    saved = route.request().postDataJSON();
    await route.fulfill({ json: { status: "ok" } });
  });
  await page.goto("/#view=edit&project=atlas");
  await page
    .getByRole("textbox", { name: "Story title", exact: true })
    .fill("The Quiet Atlas revised");
  await page.getByRole("button", { name: "Save details" }).click();
  await expect(
    page.getByRole("status").filter({ hasText: "Story details saved." }),
  ).toBeVisible();
  expect(saved.characters?.Mira.knowledge).toEqual(["The map is incomplete"]);
});

test("all workspaces render and desktop screenshot is available", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await fixtures(page);
  await page.goto("/#view=generate&project=atlas");
  for (const name of [
    "Premise",
    "Manual studio",
    "Reader",
    "Polish",
    "Story bible",
    "Activity",
    "Story details",
    "Visual references",
    "Settings",
    "Story library",
  ]) {
    await page.getByRole("button", { name, exact: true }).click();
    await expect(page.locator("main h1:visible")).toHaveCount(1);
  }
  await page.screenshot({
    path: "test-results/studio-desktop.png",
    fullPage: true,
  });
  expect(errors).toEqual([]);
});

test("stream reducer retains zero scores and separates chapter scenes", () => {
  let state = streamReducer(initialStream, { type: "start" });
  const events = [
    { type: "chapter_start", payload: { chapter: 1 } },
    { type: "scene_start", payload: { scene: 1 } },
    { type: "token", payload: "First" },
    {
      type: "scene_complete",
      payload: { scene: 1, text: "Edited first", score: 0 },
    },
    { type: "chapter_start", payload: { chapter: 2 } },
    { type: "scene_start", payload: { scene: 1 } },
    { type: "token", payload: "Second" },
    { type: "done", payload: { status: "ok" } },
  ];
  for (const event of events)
    state = streamReducer(state, { type: "event", event });
  expect(state.scenes.map((s) => s.text)).toEqual(["Edited first", "Second"]);
  expect(state.scenes[0].score).toBe(0);
  expect(state.active).toBe(false);
});

test("skip link focuses the workspace without changing the active story", async ({
  page,
}) => {
  await fixtures(page);
  await page.goto("/#view=reader&project=atlas");
  const link = page.getByRole("link", { name: "Skip to workspace" });
  await link.focus();
  await page.keyboard.press("Enter");
  await expect(page).toHaveURL(/view=reader&project=atlas/);
  await expect(page.locator("#workspace")).toBeFocused();
});

test("failed prompt regeneration still displays previously saved prompts", async ({
  page,
}) => {
  await fixtures(page, {
    "/api/project/atlas/image-prompts": {
      status: "failed",
      error: "Provider unavailable. Saved prompts retained.",
      highlights: [
        {
          title: "Saved highlight",
          context: "The earlier version.",
          references: [],
          prompt: "The saved prompt is still here.",
        },
      ],
    },
  });
  await page.goto("/#view=reader&project=atlas");
  await page.getByText("Scene image prompts", { exact: false }).click();
  await expect(
    page.getByText("Provider unavailable. Saved prompts retained."),
  ).toBeVisible();
  await expect(page.getByText("The saved prompt is still here.")).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Regenerate prompts" }),
  ).toBeEnabled();
});

test("reader refreshes its chapters when returning from another workspace", async ({
  page,
}) => {
  await fixtures(page);
  let expanded = false;
  await page.route("**/api/project/atlas/chapters", (route) =>
    route.fulfill({
      json: {
        chapters: [
          { number: 1, title: "Chapter 1", words: 100, status: "completed" },
          ...(expanded
            ? [
                {
                  number: 2,
                  title: "Chapter 2",
                  words: 200,
                  status: "completed",
                },
              ]
            : []),
        ],
      },
    }),
  );
  await page.goto("/#view=reader&project=atlas");
  await expect(page.getByRole("button", { name: /Chapter 1/ })).toBeVisible();
  await page.getByRole("button", { name: "Auto studio", exact: true }).click();
  expanded = true;
  await page.getByRole("button", { name: "Reader", exact: true }).click();
  await expect(page.getByRole("button", { name: /Chapter 2/ })).toBeVisible();
});

test("whole story page prompts support generation, pause, chapter filtering and exports", async ({
  page,
}) => {
  await fakeStreams(page);
  const options = {
    color: "color",
    reading: "rtl",
    aspect: "2:3",
    panels_per_page: 4,
  };
  const idle = {
    status: "idle",
    settings: options,
    stale: false,
    pages: [],
    warnings: [],
  };
  await fixtures(page, { "/api/project/atlas/page-prompts": idle });
  const pagePrompt = (number: number, chapter: number) => ({
    number,
    chapter,
    scene: 1,
    adaptation: {
      approach: chapter === 1 ? "exterior" : "conversation",
      note: "A quiet view carries the story forward.",
    },
    prompt: `Create a photographic graphic novel page ${number}. Realistic people in the archive.`,
    layout: { tiers: 1, boxes: [{ panel: 1, x: 0, y: 0, w: 1, h: 1 }] },
    references: [
      {
        name: "Mira",
        image: 1,
        file: "refs/mira.png",
        available: true,
        has_reference: true,
      },
    ],
  });
  let result: Record<string, unknown> = idle;
  const posts: unknown[] = [];
  await page.route("**/api/project/atlas/page-prompts", async (route) => {
    if (route.request().method() === "POST") {
      const body = route.request().postDataJSON();
      posts.push(body);
      result = {
        ...idle,
        status: body.action === "stop" ? "stopped" : "running",
        settings: body.settings || options,
        scenes_total: 2,
        scenes_done: 1,
        chapters: 2,
        pages: [pagePrompt(1, 1)],
        message: "One scene saved.",
      };
    }
    await route.fulfill({ json: result });
  });
  await page.goto("/#view=page-prompts&project=atlas");
  await expect(
    page.getByRole("heading", { name: "Your story, frame by frame." }),
  ).toBeVisible();
  await page.getByLabel("Reading order", { exact: true }).selectOption("ltr");
  await page.getByLabel("Panels per page").selectOption("5");
  await page
    .getByRole("button", { name: "Generate whole story prompts" })
    .click();
  await expect(
    page.getByRole("button", { name: "Stop after current scene" }),
  ).toBeVisible();
  await expect(page.getByLabel("Photography", { exact: true })).toBeDisabled();
  await page.getByRole("button", { name: "Stop after current scene" }).click();
  await expect(
    page.getByRole("button", { name: "Resume page prompts" }),
  ).toBeVisible();
  result = {
    ...result,
    status: "ready",
    scenes_done: 2,
    pages: [pagePrompt(1, 1), pagePrompt(2, 2)],
  };
  await page.reload();
  await expect(
    page.getByRole("article", { name: "Page prompt 2", exact: true }),
  ).toBeVisible();
  await page.getByLabel("Show chapters").selectOption("2");
  await expect(
    page.getByRole("article", { name: "Page prompt 1", exact: true }),
  ).toHaveCount(0);
  await expect(
    page.getByRole("article", { name: "Page prompt 2", exact: true }),
  ).toContainText("Chapter 2");
  await expect(
    page.getByRole("link", { name: "Prompts + references", exact: true }),
  ).toHaveAttribute(
    "href",
    "/api/project/atlas/page-prompts/export?format=zip",
  );
  await expect(
    page.getByRole("link", { name: "Download prompts", exact: true }),
  ).toHaveAttribute(
    "href",
    "/api/project/atlas/page-prompts/export?format=text",
  );
  await expect(
    page.getByRole("link", { name: "Image 1: Mira" }),
  ).toHaveAttribute("href", "/api/project/atlas/manga/cast/Mira/reference");
  await page.context().grantPermissions(["clipboard-read", "clipboard-write"]);
  await page.getByRole("button", { name: "Copy page prompt" }).click();
  await expect
    .poll(() => page.evaluate(() => navigator.clipboard.readText()))
    .toContain("page 2");
  await page.setViewportSize({ width: 390, height: 844 });
  await expect(
    page.getByRole("heading", { name: "Your story, frame by frame." }),
  ).toBeVisible();
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBe(true);
  await page.screenshot({
    path: "test-results/story-pages-mobile.png",
    fullPage: true,
  });
  result = { ...result, stale: true };
  await page.reload();
  await expect(
    page.getByText("The story or cast has changed.", { exact: false }),
  ).toBeVisible();
  await expect(
    page.getByRole("link", { name: "Download prompts", exact: true }),
  ).toHaveCount(0);
  await expect(
    page.getByRole("button", { name: "Copy page prompt" }).first(),
  ).toBeDisabled();
  expect(posts).toEqual([
    {
      action: "start",
      settings: { ...options, reading: "ltr", panels_per_page: 5 },
    },
    { action: "stop" },
  ]);
});

test("manga view storyboards chapters, switches prompt formats, and edits the cast", async ({
  page,
}) => {
  const identity = {
    age_range: "30s",
    gender: "female",
    face: "",
    hair: "",
    eyes: "",
    skin: "",
    build: "",
    height: "",
    distinctive_marks: "",
  };
  const style = {
    color: "bw",
    reading: "rtl",
    aspect: "2:3",
    panels_per_page: 5,
    art_style: "clean manga line art",
    style_tags: "manga",
    negative: "lowres",
    comfy: {
      checkpoint: "NoobAI-XL-v1.1.safetensors",
      steps: 28,
      cfg: 5,
      sampler: "euler_ancestral",
      scheduler: "normal",
      page_width: 1600,
      page_height: 2400,
      border: 8,
      gutter: 24,
      seed_offset: 0,
    },
  };
  const lora = { name: "", strength: 0.8, trigger: "" };
  const lettered = {
    page: 1,
    file: "x_p01_lettered.png",
    url: "/api/project/atlas/manga/chapter/2/render/x_p01_lettered.png?v=1",
    stale: true,
    warnings: ["Panel 1 uses a render made before its last edit."],
    bubbles: [
      { panel: 1, line: 0, type: "narration", x: 0.7, y: 0.1, w: 0.2, h: 0.1 },
    ],
    panels: [{ x: 0, y: 0, w: 1, h: 1 }],
  };
  const panel = {
    index: 1,
    size: "large",
    shot: "establishing",
    angle: "high",
    setting: "archive",
    lighting: "lamplight",
    description: "The archive at night.",
    characters: [
      { name: "Mira", expression: "", pose: "", action: "", outfit: "" },
    ],
    extras: "",
    dialogue: [{ speaker: "", type: "narration", text: "Night fell." }],
    natural: "Single manga panel of the archive at night.",
    tags: {
      positive: "manga, monochrome, scenery",
      negative: "lowres, nsfw",
      references: [{ name: "Mira", file: "refs/mira.png" }],
    },
  };
  const chapter = {
    status: "ready",
    error: "",
    title: "Chapter 2",
    scene_count: 1,
    scenes: [{ index: 0, excerpt: "The coastline shifted.", pages: 1 }],
    warnings: [],
    pages: [
      {
        number: 1,
        scene: 0,
        page_turn_hook: "The map moves.",
        layout: {
          tiers: 1,
          boxes: [
            {
              panel: 1,
              x: 0,
              y: 0,
              w: 1,
              h: 1,
              position: "full page",
            },
          ],
        },
        references: [
          {
            image: 1,
            name: "Mira",
            file: "refs/mira.png",
            has_reference: true,
          },
        ],
        natural: "Create one complete manga page. Image 1 = Mira.",
        lettering: "Panel 1 [narration] Narration: Night fell.",
        panels: [panel],
      },
    ],
  };
  const batch = {
    status: "stopped",
    chapter: 1,
    chapters: 9,
    chapter_index: 1,
    page: 3,
    pages: 12,
    pages_done: 2,
    pages_rendered: 2,
    message: "Stopped. Press Start to resume.",
    error: "",
    skipped: ["Chapter 4: storyboard failed (quota)"],
  };
  await fixtures(page, {
    "/api/project/atlas/manga/batch": { batch },
    "/api/project/atlas/manga": {
      cast: [
        {
          name: "Mira",
          reference: "refs/mira.png",
          identity,
          identity_tags: ["black hair"],
          notes: "",
          analyzed_with: "cloud",
          lora,
        },
      ],
      style,
    },
    "/api/manga/comfy/status": {
      reachable: true,
      url: "http://127.0.0.1:8188",
      error: "",
      checkpoints: ["NoobAI-XL-v1.1.safetensors"],
      loras: ["owo_mira.safetensors"],
      samplers: ["euler_ancestral"],
      schedulers: ["normal"],
    },
    "/api/project/atlas/manga/chapter/2/render": {
      reachable: true,
      jobs: [
        {
          key: "p01",
          page: 1,
          panel: null,
          status: "done",
          error: "",
          stale: false,
          url: "/api/project/atlas/manga/chapter/2/render/x_p01.png",
        },
      ],
      lettered: [lettered],
    },
    "/api/project/atlas/manga/chapter/2": chapter,
  });
  const requests: { method: string; path: string; body: unknown }[] = [];
  await page.route(
    /\/api\/project\/atlas\/manga\/(cast\/Mira|style|batch|chapter\/2(\/render|\/edit|\/lettered)?)$/,
    async (route) => {
      const request = route.request();
      if (request.method() === "GET") return route.fallback();
      const path = new URL(request.url()).pathname;
      requests.push({
        method: request.method(),
        path,
        body: request.postDataJSON(),
      });
      const edited = path.endsWith("/edit");
      await route.fulfill({
        status: request.method() === "POST" && !edited ? 202 : 200,
        json: path.endsWith("/batch")
          ? {
              batch: {
                ...batch,
                status:
                  request.postDataJSON().action === "start"
                    ? "running"
                    : "stopping",
                message: "Rendering chapter 1 page 3 in ComfyUI…",
              },
            }
          : path.endsWith("/style")
            ? { style: { ...style, reading: "ltr" } }
            : edited
              ? chapter
              : path.endsWith("/lettered")
                ? { lettered: { ...lettered, stale: false } }
                : { status: "generating", entry: {} },
      });
    },
  );
  await page.goto("/#view=reader&project=atlas");
  await page.getByRole("button", { name: "Chapter 2", exact: false }).click();
  await page.getByRole("button", { name: "Manga pages", exact: true }).click();
  await expect(
    page.getByRole("combobox", { name: "Chapter", exact: true }),
  ).toHaveValue("2");
  const maker = page.getByRole("region", { name: "Make manga" });
  await expect(maker).toContainText(
    "Chapter 1 (1 of 9) · page 3 of 12 · Stopped. Press Start to resume. · 2 pages done",
  );
  await expect(maker.getByRole("button", { name: "Stop" })).toBeDisabled();
  await maker.getByText("Skipped chapters (1)").click();
  await expect(maker).toContainText("Chapter 4: storyboard failed (quota)");
  await maker.getByRole("button", { name: "Resume making manga" }).click();
  await expect(maker).toContainText("Rendering chapter 1 page 3 in ComfyUI…");
  await maker.getByRole("button", { name: "Stop" }).click();
  await expect(maker).toContainText("Stopping after this step");
  const card = page.getByRole("article", { name: "Page 1" });
  await expect(card).toContainText("Image 1 = Mira.");
  await expect(card.getByText("Image 1: Mira")).toBeVisible();
  await page.getByRole("button", { name: "SD tags", exact: true }).click();
  await expect(card).toContainText("manga, monochrome, scenery");
  await expect(card).toContainText("Negative prompt: lowres, nsfw");
  await page.getByRole("button", { name: "Regenerate pages" }).click();
  await expect(page.getByText("Hand edits to these pages")).toBeVisible();
  await page.getByRole("button", { name: "Confirm", exact: true }).click();
  await page.getByText("Scenes (1)").click();
  await page.getByRole("button", { name: "Regenerate scene 1" }).click();
  await page.getByRole("button", { name: "Confirm", exact: true }).click();
  await expect(
    page.getByRole("link", { name: "Download bundle" }),
  ).toHaveAttribute(
    "href",
    "/api/project/atlas/manga/chapter/2/export?format=zip",
  );
  await expect(
    page.getByText("ComfyUI connected at http://127.0.0.1:8188"),
  ).toBeVisible();
  await expect(card.getByText("Page 1: done")).toBeVisible();
  await expect(
    card.getByRole("img", { name: "Page 1 render", exact: true }),
  ).toHaveAttribute(
    "src",
    "/api/project/atlas/manga/chapter/2/render/x_p01.png",
  );
  await expect(
    card.getByRole("link", { name: "Page workflow" }),
  ).toHaveAttribute(
    "href",
    "/api/project/atlas/manga/chapter/2/workflow?page=1",
  );
  await card.getByRole("button", { name: "Render page 1 in ComfyUI" }).click();
  await card.getByText("Render single panels").click();
  await card.getByRole("button", { name: "Render panel 1" }).click();
  await card.getByText("Edit panels").click();
  const editor = card.getByRole("group", { name: "Panel 1 editor" });
  await expect(editor).toContainText("auto seed");
  await expect(
    editor.getByRole("button", { name: "Delete panel 1" }),
  ).toBeDisabled();
  await editor.getByRole("button", { name: "Edit panel 1" }).click();
  await editor.getByLabel("Lighting").fill("moonlight");
  await editor.getByLabel("Mira expression").fill("wary");
  await editor.getByLabel("Line 1 text").fill("Night fell hard.");
  await editor.getByRole("button", { name: "Save panel 1" }).click();
  await editor.getByRole("button", { name: "Cancel" }).click();
  await editor.getByRole("button", { name: "Reroll panel 1" }).click();
  await expect(
    card.getByText("changed since this page was lettered"),
  ).toBeVisible();
  await expect(card.getByText("uses a render made before")).toBeVisible();
  await expect(
    card.getByRole("img", { name: "Lettered page 1" }),
  ).toHaveAttribute("src", lettered.url);
  await card.getByRole("button", { name: "Re-letter page 1" }).click();
  await card
    .getByRole("button", { name: "Move panel 1 narration 1" })
    .press("ArrowDown");
  await expect.poll(() => requests.length).toBe(11);
  await page.getByRole("button", { name: "Cast sheet" }).click();
  const mira = page.getByRole("article", { name: "Cast: Mira" });
  await mira.getByLabel("hair", { exact: true }).fill("long black braid");
  await mira.getByLabel("ComfyUI LoRA").selectOption("owo_mira.safetensors");
  await mira.getByLabel("LoRA trigger word").fill("owo_mira");
  await mira.getByRole("button", { name: "Save Mira" }).click();
  await page.getByRole("button", { name: "style", exact: true }).click();
  await page.getByLabel("Reading direction").selectOption("ltr");
  await page.getByRole("button", { name: "Save style" }).click();
  await expect(page.getByText("Manga style saved.")).toBeVisible();
  expect(requests).toEqual([
    {
      method: "POST",
      path: "/api/project/atlas/manga/batch",
      body: { action: "start" },
    },
    {
      method: "POST",
      path: "/api/project/atlas/manga/batch",
      body: { action: "stop" },
    },
    { method: "POST", path: "/api/project/atlas/manga/chapter/2", body: {} },
    {
      method: "POST",
      path: "/api/project/atlas/manga/chapter/2",
      body: { scene: 0 },
    },
    {
      method: "POST",
      path: "/api/project/atlas/manga/chapter/2/render",
      body: { page: 1 },
    },
    {
      method: "POST",
      path: "/api/project/atlas/manga/chapter/2/render",
      body: { page: 1, panel: 1 },
    },
    {
      method: "POST",
      path: "/api/project/atlas/manga/chapter/2/edit",
      body: {
        op: "update",
        page: 1,
        panel: 1,
        size: "large",
        shot: "establishing",
        angle: "high",
        setting: "archive",
        lighting: "moonlight",
        description: "The archive at night.",
        extras: "",
        characters: [{ ...panel.characters[0], expression: "wary" }],
        dialogue: [
          { speaker: "", type: "narration", text: "Night fell hard." },
        ],
      },
    },
    {
      method: "POST",
      path: "/api/project/atlas/manga/chapter/2/edit",
      body: { op: "reroll", page: 1, panel: 1 },
    },
    {
      method: "POST",
      path: "/api/project/atlas/manga/chapter/2/lettered",
      body: { page: 1 },
    },
    {
      method: "POST",
      path: "/api/project/atlas/manga/chapter/2/edit",
      body: {
        op: "update",
        page: 1,
        panel: 1,
        dialogue: [{ ...panel.dialogue[0], pos: [0.8, 0.17] }],
      },
    },
    {
      method: "POST",
      path: "/api/project/atlas/manga/chapter/2/lettered",
      body: { page: 1 },
    },
    {
      method: "PUT",
      path: "/api/project/atlas/manga/cast/Mira",
      body: {
        identity: { ...identity, hair: "long black braid" },
        identity_tags: ["black hair"],
        notes: "",
        lora: { ...lora, name: "owo_mira.safetensors", trigger: "owo_mira" },
      },
    },
    {
      method: "PUT",
      path: "/api/project/atlas/manga/style",
      body: { ...style, reading: "ltr" },
    },
  ]);
});
