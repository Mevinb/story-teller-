import { expect, test, type Page } from "@playwright/test";
import type {
  LocalMangaPage,
  LocalMangaPanel,
  LocalMangaScript,
  LocalMangaState,
} from "../src/types";

const base = "/api/project/atlas/local-manga";
const imageBytes = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAIAAAADCAIAAAA2iEnWAAAAFElEQVR4nGMsaStnYGBgYmBgQFAAG7QBd4AIOc4AAAAASUVORK5CYII=",
  "base64",
);
function initial(): LocalMangaState {
  return {
    status: "idle",
    message: "Ready to plan one chapter.",
    error: "",
    settings: {
      groq_model: "qwen/qwen3.8-27b",
      start_chapter: 1,
      end_chapter: 1,
      steps: 20,
      width: 1024,
      height: 1536,
    },
    chapters: [1, 2, 3].map((number) => ({
      number,
      title: `The archive ${number}`,
      scenes_total: 3,
    })),
    pages: [],
    cast_names: ["Mira", "Theo"],
    comfy: {
      reachable: true,
      url: "http://127.0.0.1:8188",
      models_ready: true,
      missing: [],
      error: "",
    },
    scenes_done: 0,
    scenes_total: 3,
    pages_done: 0,
  };
}
function storyboard(count = 4): LocalMangaScript {
  return {
    page_turn_hook: "The route ahead is uncertain.",
    panels: Array.from({ length: count }, (_, index): LocalMangaPanel => ({
      size: "medium",
      shot: "medium",
      angle: "eye_level",
      focus: "interaction",
      wardrobe_stage: 0,
      setting: "Map room",
      lighting: "Window light",
      description: `Mira studies route ${index + 1} on the map.`,
      extras: "",
      characters: [
        {
          name: "Mira",
          expression: "Thoughtful",
          pose: "Standing",
          action: "Holding the map",
          outfit: "Olive coat",
          visible_region: "full",
          coverage: "",
        },
      ],
      dialogue: [
        { speaker: "Mira", type: "speech", text: "The route is clear." },
      ],
    })),
  };
}
function savedPage(number: number, chapter = 1): LocalMangaPage {
  return {
    number,
    chapter,
    scene: number,
    panel_count: 4,
    status: "ready",
    prompt: `Saved local storyboard for page ${number}.`,
    image_url: `${base}/images/${number}`,
    error: "",
    revision: 1,
    dirty: false,
    script: storyboard(),
    allowed_names: ["Mira"],
    versions: [
      {
        id: 1,
        revision: 1,
        image_url: `${base}/images/${number}?version=1`,
        current: true,
      },
    ],
  };
}
async function fixtures(
  page: Page,
  get: () => LocalMangaState,
  mutate: (body: Record<string, unknown>) => LocalMangaState,
  fail: () => boolean = () => false,
) {
  const requests: string[] = [];
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    requests.push(`${route.request().method()} ${path}`);
    if (path.startsWith(`${base}/images/`)) {
      await route.fulfill({ contentType: "image/png", body: imageBytes });
      return;
    }
    if (path === base) {
      if (route.request().method() === "POST")
        await route.fulfill({ json: mutate(route.request().postDataJSON()) });
      else if (fail())
        await route.fulfill({
          status: 503,
          json: { error: "Local status connection interrupted" },
        });
      else await route.fulfill({ json: get() });
      return;
    }
    const data: Record<string, unknown> = {
      "/api/models": {
        active: "groq:other-writer",
        backend_mode: "groq",
        groq_models: [
          { id: "other-writer", name: "Other writer" },
          { id: "qwen/qwen3.8-27b", name: "Saved project Qwen" },
        ],
        gemini_models: [],
        openrouter_models: [],
        local_models: [],
      },
      "/api/projects": { projects: [] },
      "/api/project/atlas/activity": {
        generation: false,
        combine: false,
        manual: false,
      },
      "/api/project/atlas/page-prompts": {
        status: "idle",
        settings: {
          color: "color",
          reading: "rtl",
          aspect: "2:3",
          panels_per_page: 4,
        },
        pages: [],
        warnings: [],
        stale: false,
      },
      "/api/project/atlas/page-prompts/images": {
        status: "idle",
        settings: { model: "gpt-image-2.6-flare", quality: "high" },
        renders: [],
        connection: {
          configured: true,
          label: "Image MCP",
          message: "Configured",
        },
        warnings: [],
      },
    };
    await route.fulfill({ json: data[path] || {} });
  });
  return requests;
}

test("art style defaults for older runs, survives refresh errors and is saved with generation", async ({
  page,
}) => {
  let state = initial();
  state.pages = [savedPage(1)];
  let failing = false;
  const mutations: Record<string, unknown>[] = [];
  await fixtures(
    page,
    () => state,
    (body) => {
      mutations.push(body);
      state = {
        ...state,
        status: "running",
        phase: "planning",
        settings: body.settings as LocalMangaState["settings"],
      };
      return state;
    },
    () => failing,
  );
  await page.goto("/#view=local-manga&project=atlas");
  const style = page.getByLabel("Local manga art style");
  const controls = page.getByRole("region", { name: "Local manga generation" });
  await expect(style).toHaveValue("realistic");
  await expect(style.getByRole("option")).toHaveText(["Realistic", "Cartoon"]);
  await style.selectOption("cartoon");
  failing = true;
  await controls.getByRole("button", { name: "Refresh local status" }).click();
  await expect(controls.getByRole("alert")).toContainText(
    "Local status connection interrupted",
  );
  await expect(style).toHaveValue("cartoon");
  await expect(
    page.getByRole("img", { name: "Local manga page 1", exact: true }),
  ).toBeVisible();
  failing = false;
  await controls
    .getByRole("button", { name: "Generate selected chapters", exact: true })
    .click();
  expect(mutations).toEqual([
    {
      action: "start",
      settings: { ...initial().settings, visual_style: "cartoon" },
    },
  ]);
  await expect(style).toHaveValue("cartoon");
  await expect(style).toBeDisabled();
  state = { ...state, status: "ready", phase: "ready" };
  await page.reload();
  await expect(page.getByLabel("Local manga art style")).toHaveValue("cartoon");
  await expect(page.getByLabel("Local manga art style")).toBeEnabled();
  await expect(
    page.getByRole("img", { name: "Local manga page 1", exact: true }),
  ).toBeVisible();
});

test("Generate starts an offline local renderer and keeps choices and saved pages", async ({
  page,
}) => {
  let state = initial();
  state.pages = [savedPage(1)];
  state.comfy = {
    ...state.comfy,
    reachable: false,
    models_ready: false,
    can_start: true,
    error: "ComfyUI is offline.",
  };
  const mutations: Record<string, unknown>[] = [];
  const requests = await fixtures(
    page,
    () => state,
    (body) => {
      mutations.push(body);
      state = {
        ...state,
        status: "running",
        phase: "starting",
        message: "Starting local ComfyUI…",
        settings: body.settings as LocalMangaState["settings"],
      };
      return state;
    },
  );
  await page.goto("/#view=local-manga&project=atlas");
  const controls = page.getByRole("region", { name: "Local manga generation" });
  const service = page.getByRole("complementary", { name: "Local renderer" });
  await expect(
    service.getByText("ComfyUI is offline", { exact: true }),
  ).toBeVisible();
  await expect(
    service.getByText(
      "ComfyUI starts automatically when you generate, continue, or remake an image.",
    ),
  ).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Start local renderer", exact: true }),
  ).toHaveCount(0);
  await page.getByLabel("Local manga first chapter").selectOption("2");
  await page.getByLabel("Local manga last chapter").selectOption("3");
  await controls
    .getByRole("button", { name: "Generate selected chapters", exact: true })
    .click();
  await expect(
    service.getByText("Starting local renderer…", { exact: true }),
  ).toBeVisible();
  await expect(
    controls.getByRole("button", { name: "Pause after current page" }),
  ).toBeVisible();
  await expect(page.getByLabel("Local manga first chapter")).toHaveValue("2");
  await expect(page.getByLabel("Local manga last chapter")).toHaveValue("3");
  await expect(page.getByLabel("Local manga Groq model")).toHaveValue(
    "qwen/qwen3.8-27b",
  );
  await expect(
    page.getByRole("img", { name: "Local manga page 1", exact: true }),
  ).toBeVisible();
  expect(mutations).toEqual([
    {
      action: "start",
      settings: {
        ...initial().settings,
        visual_style: "realistic",
        start_chapter: 2,
        end_chapter: 3,
      },
    },
  ]);
  expect(requests.filter((request) => request.startsWith("POST "))).toEqual([
    `POST ${base}`,
  ]);
  state = {
    ...state,
    status: "ready",
    phase: "",
    comfy: { ...state.comfy, reachable: true, models_ready: true, error: "" },
  };
  await controls.getByRole("button", { name: "Refresh local status" }).click();
  await expect(
    service.getByText("Local renderer ready", { exact: true }),
  ).toBeVisible();
  await expect(
    controls.getByRole("button", {
      name: "Generate selected chapters",
      exact: true,
    }),
  ).toBeEnabled();
});

test("automatic local renderer startup failure keeps saved work and permits another attempt", async ({
  page,
}) => {
  let state = initial();
  state.pages = [savedPage(1)];
  state.comfy = {
    ...state.comfy,
    reachable: false,
    models_ready: false,
    can_start: true,
  };
  await fixtures(
    page,
    () => state,
    () => {
      state = { ...state, status: "running", phase: "starting" };
      return state;
    },
  );
  await page.goto("/#view=local-manga&project=atlas");
  const controls = page.getByRole("region", { name: "Local manga generation" });
  await controls
    .getByRole("button", { name: "Generate selected chapters", exact: true })
    .click();
  await expect(
    page.getByText("Starting local renderer…", { exact: true }),
  ).toBeVisible();
  state = {
    ...state,
    status: "failed",
    phase: "",
    error: "The ComfyUI launcher exited with code 1; see comfyui.log.",
  };
  await controls.getByRole("button", { name: "Refresh local status" }).click();
  await expect(controls.getByRole("alert")).toContainText(
    "The ComfyUI launcher exited with code 1",
  );
  await expect(
    controls.getByRole("button", {
      name: "Generate selected chapters",
      exact: true,
    }),
  ).toBeEnabled();
  await expect(
    controls.getByRole("button", {
      name: "Continue from saved progress",
      exact: true,
    }),
  ).toBeEnabled();
  await expect(
    page.getByRole("img", { name: "Local manga page 1", exact: true }),
  ).toBeVisible();
});

for (const request of [
  { button: "Continue from saved progress", body: { action: "continue" } },
  {
    button: "Remake image",
    body: {
      action: "remake",
      scope: "page",
      page: 1,
      settings: { visual_style: "cartoon" },
    },
  },
]) {
  test(`${request.button} can automatically start an offline local renderer`, async ({
    page,
  }) => {
    let state = {
      ...initial(),
      status: "stopped",
      pages: [savedPage(1)],
      can_continue: true,
    } as LocalMangaState;
    state.comfy = {
      ...state.comfy,
      reachable: false,
      models_ready: false,
      can_start: true,
    };
    const mutations: Record<string, unknown>[] = [];
    await fixtures(
      page,
      () => state,
      (body) => {
        mutations.push(body);
        state = { ...state, status: "running", phase: "starting" };
        return state;
      },
    );
    await page.goto("/#view=local-manga&project=atlas");
    await page.getByLabel("Local manga art style").selectOption("cartoon");
    await expect(
      page.getByText(
        /Continue uses the saved run’s chapter range and settings/,
      ),
    ).toContainText("Realistic art style");
    await page
      .getByRole("button", { name: request.button, exact: true })
      .click();
    await expect(
      page.getByText("Starting local renderer…", { exact: true }),
    ).toBeVisible();
    expect(mutations).toEqual([request.body]);
    await expect(page.getByLabel("Local manga art style")).toBeDisabled();
    await expect(
      page.getByRole("img", { name: "Local manga page 1", exact: true }),
    ).toBeVisible();
  });
}

test("Local manga is a separate project tab with its own Groq and local-render flow", async ({
  page,
}) => {
  let state = initial();
  const mutations: Record<string, unknown>[] = [];
  const requests = await fixtures(
    page,
    () => state,
    (body) => {
      mutations.push(body);
      state = {
        ...state,
        status: "running",
        phase: "planning",
        settings: body.settings as LocalMangaState["settings"],
        message: "Planning chapter 1 with Groq.",
      };
      return state;
    },
  );
  await page.goto("/#view=local-manga&project=atlas");
  const tabs = await page
    .getByRole("navigation", { name: "Story workspace" })
    .getByRole("button")
    .allTextContents();
  expect(tabs.indexOf("Local manga")).toBe(tabs.indexOf("Page prompts") + 1);
  await expect(
    page.getByRole("heading", { name: "Local manga", exact: true }),
  ).toBeVisible();
  const controls = page.getByRole("region", { name: "Local manga generation" });
  await expect(page.getByLabel("Local manga Groq model")).toHaveValue(
    "qwen/qwen3.8-27b",
  );
  await page.getByLabel("Local manga last chapter").selectOption("2");
  await expect(page.getByLabel("Local manga panels per page")).toHaveCount(0);
  await expect(
    page.getByText(/Panel counts and page layouts are planned/),
  ).toBeVisible();
  await controls.getByText("Render settings", { exact: true }).click();
  await page.getByLabel("Local manga page width").fill("700");
  await expect(
    controls.getByRole("button", {
      name: "Generate selected chapters",
      exact: true,
    }),
  ).toBeDisabled();
  await expect(
    controls.getByText(/Image dimensions must be multiples of 64/),
  ).toBeVisible();
  await page.getByLabel("Local manga sampling steps").fill("16");
  await page.getByLabel("Local manga page width").fill("768");
  await page.getByLabel("Local manga page height").fill("1152");
  await controls
    .getByRole("button", { name: "Generate selected chapters", exact: true })
    .click();
  await expect(
    controls.getByRole("button", { name: "Pause after current page" }),
  ).toBeVisible();
  expect(mutations).toEqual([
    {
      action: "start",
      settings: {
        groq_model: "qwen/qwen3.8-27b",
        visual_style: "realistic",
        start_chapter: 1,
        end_chapter: 2,
        steps: 16,
        width: 768,
        height: 1152,
      },
    },
  ]);
  state = {
    ...state,
    status: "ready",
    message: "The local page is saved.",
    scenes_done: 1,
    pages_done: 1,
    pages: [savedPage(1)],
  };
  await expect(
    page.getByRole("img", { name: "Local manga page 1", exact: true }),
  ).toBeVisible({ timeout: 10000 });
  const card = page.getByRole("article", {
    name: "Local manga page 1",
    exact: true,
  });
  await card.getByText("View saved storyboard", { exact: true }).click();
  await expect(
    card.getByText("Saved local storyboard for page 1.", { exact: true }),
  ).toBeVisible();
  await expect(
    card.getByRole("link", { name: "Download page", exact: true }),
  ).toHaveAttribute("download", "local_page_0001.png");
  expect(requests.some((request) => request.includes("/page-prompts"))).toBe(
    false,
  );
  expect(requests.filter((request) => request.startsWith("POST "))).toEqual([
    `POST ${base}`,
  ]);
  await page.reload();
  await expect(
    page.getByRole("img", { name: "Local manga page 1", exact: true }),
  ).toBeVisible();
});

test("offline local rendering keeps saved pages and supports refresh, resume and Stop", async ({
  page,
}) => {
  let state = {
    ...initial(),
    status: "stopped",
    message: "Saved work is available.",
    pages: [savedPage(1)],
    pages_done: 1,
    cursor: { chapter: 1, scene: 1, page: 1, scenes_done: 1, scenes_total: 3 },
  } as LocalMangaState;
  state.comfy = { ...state.comfy, reachable: false, models_ready: false };
  let failing = false;
  const mutations: Record<string, unknown>[] = [];
  await fixtures(
    page,
    () => state,
    (body) => {
      mutations.push(body);
      state =
        body.action === "pause"
          ? {
              ...state,
              status: "stopping",
              message: "Saving the current local render.",
            }
          : {
              ...state,
              status: "running",
              message: "Rendering panels locally.",
            };
      return state;
    },
    () => failing,
  );
  await page.goto("/#view=local-manga&project=atlas");
  const controls = page.getByRole("region", { name: "Local manga generation" });
  await expect(
    controls.getByText("Saved position: chapter 1, scene 1, page 1.", {
      exact: true,
    }),
  ).toBeVisible();
  await expect(
    controls.getByRole("button", { name: "Continue from saved progress" }),
  ).toBeDisabled();
  await expect(
    page.getByText("ComfyUI is offline", { exact: true }),
  ).toBeVisible();
  await expect(
    page.getByRole("img", { name: "Local manga page 1", exact: true }),
  ).toBeVisible();
  await page.getByLabel("Local manga first chapter").selectOption("2");
  state.comfy = { ...state.comfy, reachable: true, models_ready: true };
  await controls.getByRole("button", { name: "Refresh local status" }).click();
  await expect(
    controls.getByRole("button", { name: "Continue from saved progress" }),
  ).toBeEnabled();
  await expect(page.getByLabel("Local manga first chapter")).toHaveValue("2");
  await controls
    .getByRole("button", { name: "Continue from saved progress" })
    .click();
  await expect(
    controls.getByRole("button", { name: "Pause after current page" }),
  ).toBeVisible();
  failing = true;
  await controls.getByRole("button", { name: "Refresh local status" }).click();
  await expect(
    page
      .getByRole("alert")
      .filter({ hasText: "Local status connection interrupted" }),
  ).toBeVisible();
  await expect(
    page.getByRole("img", { name: "Local manga page 1", exact: true }),
  ).toBeVisible();
  failing = false;
  await controls
    .getByRole("button", { name: "Pause after current page" })
    .click();
  await expect(
    controls.getByRole("button", { name: "Pausing after current page…" }),
  ).toBeDisabled();
  state = {
    ...state,
    status: "stopped",
    message: "Stopped with saved panels.",
  };
  await expect(
    controls.getByRole("button", { name: "Continue from saved progress" }),
  ).toBeVisible({ timeout: 10000 });
  expect(mutations).toEqual([{ action: "continue" }, { action: "pause" }]);
});

test("local page history is paginated and chapter selection survives refresh failures on mobile", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  let state = {
    ...initial(),
    status: "ready",
    pages: Array.from({ length: 27 }, (_, index) =>
      savedPage(index + 1, index < 15 ? 1 : 2),
    ),
    pages_done: 27,
  } as LocalMangaState;
  let failing = false;
  await fixtures(
    page,
    () => state,
    () => state,
    () => failing,
  );
  await page.goto("/#view=local-manga&project=atlas");
  const gallery = page.getByRole("region", {
    name: "Local manga pages",
    exact: true,
  });
  await expect(gallery.getByRole("article")).toHaveCount(12);
  await gallery.getByRole("button", { name: "Next pages" }).click();
  await expect(
    gallery.getByRole("article", { name: "Local manga page 13", exact: true }),
  ).toBeVisible();
  failing = true;
  await page.getByRole("button", { name: "Refresh local status" }).click();
  await expect(
    page
      .getByRole("alert")
      .filter({ hasText: "Local status connection interrupted" }),
  ).toBeVisible();
  await expect(
    gallery.getByRole("article", { name: "Local manga page 13", exact: true }),
  ).toBeVisible();
  failing = false;
  await page.getByRole("button", { name: "Refresh local status" }).click();
  await page.getByLabel("Local manga gallery chapter").selectOption("2");
  await expect(gallery.getByRole("article")).toHaveCount(12);
  await expect(
    gallery.getByRole("article", { name: "Local manga page 16", exact: true }),
  ).toBeVisible();
  await expect(
    gallery.getByRole("article", { name: "Local manga page 1", exact: true }),
  ).toHaveCount(0);
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBe(true);
  state = {
    ...state,
    comfy: {
      ...state.comfy,
      reachable: true,
      models_ready: false,
      missing: ["qwen_image_2.1_Q4_K_M.gguf"],
    },
  };
  await page.getByRole("button", { name: "Refresh local status" }).click();
  await expect(
    page.getByText("Required models are missing", { exact: true }),
  ).toBeVisible();
  await expect(
    page.getByRole("button", {
      name: "Generate selected chapters",
      exact: true,
    }),
  ).toBeDisabled();
  await expect(
    gallery.getByRole("article", { name: "Local manga page 16", exact: true }),
  ).toBeVisible();
});

test("storyboard edits change panel pacing, actors and dialogue offline without starting a model", async ({
  page,
}) => {
  let state = {
    ...initial(),
    status: "stopped",
    pages: [{ ...savedPage(1), panel_count: 2, script: storyboard(2) }],
  } as LocalMangaState;
  state.comfy = { ...state.comfy, reachable: false, models_ready: false };
  const requests = await fixtures(
    page,
    () => state,
    () => state,
  );
  const patches: Record<string, unknown>[] = [];
  await page.route(`**${base}/pages/1`, async (route) => {
    expect(route.request().method()).toBe("PATCH");
    const body = route.request().postDataJSON();
    patches.push(body);
    state = {
      ...state,
      can_continue: true,
      pages: [
        {
          ...state.pages[0],
          revision: 2,
          dirty: true,
          status: "stale",
          panel_count: body.script.panels.length,
          script: body.script,
        },
      ],
    };
    await route.fulfill({ json: state });
  });
  await page.goto("/#view=local-manga&project=atlas");
  const card = page.getByRole("article", {
    name: "Local manga page 1",
    exact: true,
  });
  await card
    .getByRole("button", { name: "Edit storyboard", exact: true })
    .click();
  const editor = page.getByRole("dialog", { name: "Edit page 1 storyboard" });
  await editor
    .getByRole("button", { name: "Remove panel", exact: true })
    .click();
  await editor.getByRole("button", { name: "Add panel", exact: true }).click();
  await editor
    .getByLabel("Description", { exact: true })
    .fill("Mira holds the letter beside the open map.");
  await editor
    .getByRole("button", { name: "Add character", exact: true })
    .click();
  await expect(
    editor
      .getByLabel("Character name")
      .getByRole("option", { name: "Theo", exact: true }),
  ).toHaveCount(0);
  await editor.getByLabel("Visible outfit", { exact: true }).fill("Olive coat");
  await editor.getByLabel("Expression", { exact: true }).fill("Decisive");
  await editor
    .getByLabel("Pose", { exact: true })
    .fill("Standing beside the map");
  await editor.getByLabel("Action", { exact: true }).fill("Holding the letter");
  await editor
    .getByRole("button", { name: "Add dialogue", exact: true })
    .click();
  await editor.getByLabel("Text", { exact: true }).fill("The trail is clear.");
  await editor
    .getByRole("button", { name: "Move earlier", exact: true })
    .click();
  await editor
    .getByLabel("Page-turn hook", { exact: true })
    .fill("The journey starts.");
  await editor
    .getByRole("button", { name: "Save storyboard", exact: true })
    .click();
  await expect(editor).toHaveCount(0);
  expect(patches).toHaveLength(1);
  expect(patches[0].revision).toBe(1);
  const script = patches[0].script as LocalMangaScript;
  expect(script.panels).toHaveLength(2);
  expect(script.panels[0].description).toBe(
    "Mira holds the letter beside the open map.",
  );
  expect(script.panels[0].characters[0].name).toBe("Mira");
  expect(script.panels[0].dialogue[0].text).toBe("The trail is clear.");
  expect(script.page_turn_hook).toBe("The journey starts.");
  await expect(
    card.getByText("Needs new image", { exact: true }),
  ).toBeVisible();
  await expect(card.getByRole("img")).toBeVisible();
  await expect(
    card.getByRole("button", { name: "Remake image", exact: true }),
  ).toBeDisabled();
  expect(requests.filter((request) => request.startsWith("POST "))).toEqual([]);
});

test("a revision conflict retains the editor draft until the latest storyboard is loaded", async ({
  page,
}) => {
  let state = {
    ...initial(),
    status: "ready",
    pages: [{ ...savedPage(1), panel_count: 1, script: storyboard(1) }],
  } as LocalMangaState;
  await fixtures(
    page,
    () => state,
    () => state,
  );
  const revisions: number[] = [];
  await page.route(`**${base}/pages/1`, async (route) => {
    const body = route.request().postDataJSON();
    revisions.push(body.revision);
    if (revisions.length === 1) {
      const script = storyboard(1);
      script.panels[0].description = "Mira checks the newly saved route.";
      state = { ...state, pages: [{ ...state.pages[0], revision: 2, script }] };
      await route.fulfill({
        status: 409,
        json: {
          error:
            "This storyboard changed. Reload its saved revision before editing again.",
        },
      });
    } else {
      state = {
        ...state,
        pages: [{ ...state.pages[0], revision: 3, script: body.script }],
      };
      await route.fulfill({ json: state });
    }
  });
  await page.goto("/#view=local-manga&project=atlas");
  await page
    .getByRole("button", { name: "Edit storyboard", exact: true })
    .click();
  const editor = page.getByRole("dialog", { name: "Edit page 1 storyboard" });
  await editor
    .getByLabel("Description", { exact: true })
    .fill("My unsaved draft remains here.");
  await editor
    .getByRole("button", { name: "Save storyboard", exact: true })
    .click();
  await expect(editor.getByRole("alert")).toContainText(
    "This storyboard changed",
  );
  await expect(editor.getByLabel("Description", { exact: true })).toHaveValue(
    "My unsaved draft remains here.",
  );
  await editor
    .getByRole("button", { name: "Reload saved page", exact: true })
    .click();
  await expect(editor.getByLabel("Description", { exact: true })).toHaveValue(
    "Mira checks the newly saved route.",
  );
  await editor
    .getByRole("button", { name: "Save storyboard", exact: true })
    .click();
  await expect(editor).toHaveCount(0);
  expect(revisions).toEqual([1, 2]);
});

test("image and scene remakes use stable IDs while prior versions and archived layouts stay viewable", async ({
  page,
}) => {
  const first = {
    ...savedPage(4),
    scene: 1,
    display_number: 1,
    panel_count: 1,
    script: storyboard(1),
  };
  const second = {
    ...savedPage(9),
    scene: 2,
    display_number: 2,
    panel_count: 6,
    script: storyboard(6),
    revision: 2,
    versions: [
      {
        id: 1,
        revision: 1,
        image_url: `${base}/images/9?version=1`,
        current: false,
      },
      {
        id: 2,
        revision: 2,
        image_url: `${base}/images/9?version=2`,
        current: true,
      },
    ],
  };
  let state = {
    ...initial(),
    status: "ready",
    pages: [first, second],
    archived_pages: [
      { ...savedPage(3), scene: 1, archived: true, superseded: true },
    ],
  } as LocalMangaState;
  const mutations: Record<string, unknown>[] = [];
  await fixtures(
    page,
    () => state,
    (body) => {
      mutations.push(body);
      return state;
    },
  );
  await page.goto("/#view=local-manga&project=atlas");
  const gallery = page.getByRole("region", {
    name: "Local manga pages",
    exact: true,
  });
  await expect(gallery.getByRole("article")).toHaveCount(2);
  await expect(
    gallery.getByText("Chapter 1 · Scene 1 · 1 panel", { exact: true }),
  ).toBeVisible();
  const card = gallery.getByRole("article", {
    name: "Local manga page 2",
    exact: true,
  });
  await expect(
    card.getByText("Chapter 1 · Scene 2 · 6 panels", { exact: true }),
  ).toBeVisible();
  await card.getByLabel("Image version for page 2").selectOption("1");
  await expect(card.getByRole("img")).toHaveAttribute(
    "src",
    `${base}/images/9?version=1`,
  );
  await page.getByLabel("Local manga art style").selectOption("cartoon");
  await card.getByRole("button", { name: "Remake image", exact: true }).click();
  await card.getByRole("button", { name: "Remake scene", exact: true }).click();
  expect(mutations).toEqual([
    {
      action: "remake",
      scope: "page",
      page: 9,
      settings: { visual_style: "cartoon" },
    },
    {
      action: "remake",
      scope: "scene",
      chapter: 1,
      scene: 2,
      settings: { visual_style: "cartoon" },
    },
  ]);
  await card
    .getByRole("button", { name: "Edit storyboard", exact: true })
    .click();
  await expect(
    page.getByRole("dialog", { name: "Edit page 2 storyboard" }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Cancel edits", exact: true }).click();
  await page.getByRole("checkbox", { name: "Show archived pages (1)" }).check();
  await expect(gallery.getByRole("article")).toHaveCount(3);
  const archived = gallery.getByRole("article", {
    name: "Local manga page 3",
    exact: true,
  });
  await expect(
    archived.getByText("Archived layout", { exact: true }),
  ).toBeVisible();
  await expect(
    archived.getByRole("button", { name: "Edit storyboard", exact: true }),
  ).toBeDisabled();
  await expect(
    archived.getByRole("link", { name: "Download page", exact: true }),
  ).toBeVisible();
});
