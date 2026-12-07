import { expect, test, type Page } from "@playwright/test";
import type {
  StoryPageCharacterReference,
  StoryPageImages,
  StoryPagePrompts,
} from "../src/types";

const base = "/api/project/atlas/page-prompts";
const imageBase = `${base}/images`;
const imageBytes = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAIAAAADCAIAAAA2iEnWAAAAFElEQVR4nGMsaStnYGBgYmBgQFAAG7QBd4AIOc4AAAAASUVORK5CYII=",
  "base64",
);
function prompts(): StoryPagePrompts {
  return {
    status: "stopped",
    settings: {
      color: "color",
      reading: "rtl",
      aspect: "2:3",
      panels_per_page: 4,
    },
    stale: false,
    has_saved_data: true,
    scenes_done: 2,
    scenes_total: 12,
    warnings: [],
    pages: [1, 2, 3].map((number) => ({
      number,
      chapter: 1,
      scene: number,
      prompt: `Photographic page ${number} in the island archive.`,
      adaptation: { approach: "direct", note: "" },
      references: [],
      layout: {
        tiers: 1,
        boxes: [{ panel: 1, x: 0, y: 0, w: 1, h: 1, position: "full page" }],
      },
    })),
  };
}
function images(): StoryPageImages {
  return {
    status: "idle",
    message: "",
    error: "",
    pages_total: 3,
    pages_done: 0,
    pages_failed: 0,
    settings: { model: "gpt-image-2.6-flare", quality: "high" },
    connection: {
      configured: true,
      label: "Image Harness MCP",
      message: "Ready to make images.",
    },
    renders: [1, 2, 3].map((number) => ({ number, status: "queued" })),
    warnings: [],
  };
}
async function fixtures(
  page: Page,
  getPrompts: () => StoryPagePrompts,
  getImages: () => StoryPageImages,
  mutate: (body: Record<string, unknown>) => StoryPageImages,
  failRead: () => boolean = () => false,
) {
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (
      path.startsWith(`${imageBase}/`) ||
      path.startsWith(`${base}/characters/`)
    ) {
      await route.fulfill({ contentType: "image/png", body: imageBytes });
      return;
    }
    if (path === imageBase) {
      if (route.request().method() === "POST") {
        await route.fulfill({ json: mutate(route.request().postDataJSON()) });
      } else if (failRead()) {
        await route.fulfill({
          status: 503,
          json: { error: "Image status connection lost" },
        });
      } else await route.fulfill({ json: getImages() });
      return;
    }
    const data: Record<string, unknown> = {
      [base]: getPrompts(),
      "/api/models": {
        active: "groq:qwen/test",
        backend_mode: "groq",
        groq_models: [],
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
    };
    await route.fulfill({ json: data[path] || {} });
  });
}

test("page image generation sends the selected model and page and saves a preview", async ({
  page,
}) => {
  let result = images();
  const mutations: Record<string, unknown>[] = [];
  await fixtures(
    page,
    prompts,
    () => result,
    (body) => {
      mutations.push(body);
      result = {
        ...result,
        status: "running",
        current_page: 2,
        settings: body.settings as StoryPageImages["settings"],
        renders: [{ number: 2, status: "rendering" }],
        message: "Generating page 2 with its character references.",
      };
      return result;
    },
  );
  await page.goto("/#view=page-prompts&project=atlas");
  const controls = page.getByRole("region", {
    name: "Page images",
    exact: true,
  });
  await expect(controls).toContainText("Image Harness MCP · Configured");
  await expect(page.getByLabel("Image model", { exact: true })).toHaveValue(
    "gpt-image-2.6-flare",
  );
  await page
    .getByLabel("Image model", { exact: true })
    .selectOption("gpt-image-2.6-sunburst");
  await page.getByLabel("Image quality", { exact: true }).selectOption("low");
  const second = page.getByRole("region", {
    name: "Page 2 image",
    exact: true,
  });
  await expect(
    second.getByText("Not generated", { exact: true }),
  ).toBeVisible();
  await second
    .getByRole("button", { name: "Generate image", exact: true })
    .click();
  expect(mutations).toEqual([
    {
      action: "start",
      pages: [2],
      settings: { model: "gpt-image-2.6-sunburst", quality: "low" },
    },
  ]);
  await expect(
    second.getByText("Generating image", { exact: true }),
  ).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Resume page prompts", exact: true }),
  ).toBeDisabled();
  await expect(
    page.getByRole("button", { name: "Clear all saved prompts", exact: true }),
  ).toBeDisabled();
  result = {
    ...result,
    status: "ready",
    current_page: undefined,
    pages_done: 1,
    renders: [
      {
        number: 2,
        status: "ready",
        url: `${imageBase}/2`,
        file: "page_0002.png",
        updated_at: 10,
      },
    ],
    message: "Page 2 image saved.",
  };
  await expect(
    second.getByRole("img", { name: "Generated page 2", exact: true }),
  ).toBeVisible({ timeout: 10000 });
  await expect(
    second.getByRole("link", { name: "Download image", exact: true }),
  ).toHaveAttribute("href", `${imageBase}/2`);
  await expect(
    second.getByRole("link", { name: "Download image", exact: true }),
  ).toHaveAttribute("download", "page_0002.png");
  await expect(
    page.getByRole("button", { name: "Resume page prompts", exact: true }),
  ).toBeEnabled();
  await second
    .getByRole("button", { name: "Regenerate image", exact: true })
    .click();
  expect(mutations[1]).toEqual({
    action: "start",
    pages: [2],
    force: true,
    settings: { model: "gpt-image-2.6-sunburst", quality: "low" },
  });
});

test("batch image generation keeps saved pages, recovers polling, and stops with failures visible", async ({
  page,
}) => {
  let result: StoryPageImages = {
    ...images(),
    status: "stopped",
    pages_done: 1,
    pages_failed: 1,
    renders: [
      { number: 1, status: "ready", url: `${imageBase}/1`, updated_at: 1 },
      {
        number: 2,
        status: "failed",
        error: "The image provider could not finish this page.",
        missing_references: ["Mira"],
      },
    ],
  };
  let failNext = false;
  const mutations: Record<string, unknown>[] = [];
  await fixtures(
    page,
    prompts,
    () => result,
    (body) => {
      mutations.push(body);
      const requested = (body.pages as number[] | undefined) || [2, 3];
      result =
        body.action === "stop"
          ? {
              ...result,
              status: "stopped",
              message: "Paused. Saved page images are kept.",
            }
          : {
              ...result,
              status: "running",
              current_page: requested[0],
              message: "Generating the missing images.",
              renders: [1, 2, 3].map((number) =>
                requested.includes(number)
                  ? {
                      number,
                      status: number === requested[0] ? "rendering" : "queued",
                    }
                  : result.renders.find((render) => render.number === number)!,
              ),
            };
      return result;
    },
    () => {
      if (!failNext) return false;
      failNext = false;
      return true;
    },
  );
  await page.goto("/#view=page-prompts&project=atlas");
  const first = page.getByRole("region", { name: "Page 1 image", exact: true });
  const third = page.getByRole("region", { name: "Page 3 image", exact: true });
  await expect(first.getByRole("img")).toBeVisible();
  await expect(
    page.getByText(
      "Missing character references: Mira. They will be created before this page is generated.",
      { exact: true },
    ),
  ).toBeVisible();
  await expect(page.getByRole("alert")).toContainText(
    "could not finish this page",
  );
  await page
    .getByRole("button", { name: "Generate missing page images", exact: true })
    .click();
  expect(mutations[0]).toEqual({
    action: "start",
    settings: { model: "gpt-image-2.6-flare", quality: "high" },
  });
  await expect(first.getByRole("img")).toBeVisible();
  await expect(third.getByText("Queued", { exact: true })).toBeVisible();
  failNext = true;
  await expect(page.getByRole("alert")).toContainText(
    "Image status connection lost",
    { timeout: 10000 },
  );
  await expect(first.getByRole("img")).toBeVisible();
  await expect(third.getByText("Queued", { exact: true })).toBeVisible();
  result = {
    ...result,
    status: "ready",
    current_page: undefined,
    pages_done: 2,
    pages_failed: 1,
    renders: [
      result.renders[0],
      { number: 2, status: "ready", url: `${imageBase}/2`, updated_at: 2 },
      { number: 3, status: "failed", error: "Try this page again." },
    ],
    message: "Two images saved. One page can be retried.",
  };
  await expect(third.getByRole("alert")).toContainText("Try this page again.", {
    timeout: 10000,
  });
  await expect(
    page.getByRole("region", { name: "Page images", exact: true }),
  ).toContainText("2 of 3 images saved · 1 failed");
  await expect(first.getByRole("img")).toBeVisible();
  await third
    .getByRole("button", { name: "Generate image", exact: true })
    .click();
  expect(mutations[1]).toEqual({
    action: "start",
    pages: [3],
    settings: { model: "gpt-image-2.6-flare", quality: "high" },
  });
  await page
    .getByRole("button", { name: "Stop after current image", exact: true })
    .click();
  await expect(
    page.getByRole("button", {
      name: "Generate missing page images",
      exact: true,
    }),
  ).toBeEnabled();
  await expect(first.getByRole("img")).toBeVisible();
  expect(mutations[2]).toEqual({ action: "stop" });
  await page.setViewportSize({ width: 390, height: 844 });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
});

test("image controls prevent stale, conflicting, disconnected or empty generation", async ({
  page,
}) => {
  let source = prompts();
  let result = images();
  await fixtures(
    page,
    () => source,
    () => result,
    () => {
      throw new Error("No generation should start");
    },
  );
  await page.goto("/#view=page-prompts&project=atlas");
  const batch = page.getByRole("button", {
    name: "Generate missing page images",
    exact: true,
  });
  await expect(batch).toBeEnabled();
  source = { ...source, stale: true };
  await page.reload();
  await expect(batch).toBeDisabled();
  await expect(
    page.getByRole("button", { name: "Generate image", exact: true }).first(),
  ).toBeDisabled();
  source = { ...source, stale: false, status: "running" };
  await page.reload();
  await expect(batch).toBeDisabled();
  await expect(page.getByLabel("Image model", { exact: true })).toBeDisabled();
  source = { ...source, status: "stopped" };
  result = {
    ...result,
    connection: {
      ...result.connection,
      configured: false,
      message: "Image generation is not connected yet.",
    },
  };
  await page.reload();
  await expect(page.getByText(/Not configured/)).toBeVisible();
  await expect(batch).toBeDisabled();
  result = images();
  source = { ...source, pages: [] };
  await page.reload();
  await expect(batch).toBeDisabled();
  await expect(
    page.getByText(
      "Generate page prompts first, then make their images here.",
      { exact: true },
    ),
  ).toBeVisible();
});

function characterReferences(): StoryPageCharacterReference[] {
  return [
    {
      id: "asin-provided",
      name: "Asin",
      variant: "adult",
      label: "Asin",
      origin: "provided",
      status: "ready",
      description: "The provided image establishes Asin's appearance.",
      url: `${base}/characters/asin-provided/image`,
      file: "characters/asin.png",
    },
    {
      id: "mira-adult",
      name: "Mira",
      variant: "adult",
      label: "Mira (adult)",
      origin: "generated",
      status: "missing",
      description:
        "An adult cartographer with a composed expression and short dark hair.",
    },
  ];
}

test("automatic character references show saved descriptions and are reused across pages and reloads", async ({
  page,
}) => {
  let result: StoryPageImages = {
    ...images(),
    characters: characterReferences(),
  };
  const mutations: Record<string, unknown>[] = [];
  let created = 0;
  await fixtures(
    page,
    prompts,
    () => result,
    (body) => {
      mutations.push(body);
      const number = (body.pages as number[])[0];
      if (result.characters![1].status === "missing") {
        created++;
        result = {
          ...result,
          status: "running",
          phase: "generating_character",
          current_page: number,
          current_character: "Mira (adult)",
          message: "Creating a reusable reference for Mira before page 1.",
          characters: [
            result.characters![0],
            { ...result.characters![1], status: "generating" },
          ],
        };
      } else {
        result = {
          ...result,
          status: "ready",
          current_page: undefined,
          pages_done: 2,
          renders: [
            ...result.renders.filter((render) => render.number !== number),
            {
              number,
              status: "ready",
              url: `${imageBase}/${number}`,
              generated_references: ["Mira (adult)"],
            },
          ],
          message: "Page 2 saved using the existing character references.",
        };
      }
      return result;
    },
  );
  await page.goto("/#view=page-prompts&project=atlas");
  await expect(
    page.getByText("Character references · 1 saved · 1 pending", {
      exact: true,
    }),
  ).toBeVisible();
  const library = page.locator("details.page-character-references");
  await library.locator("summary").click();
  const provided = library.getByRole("article", {
    name: "Asin character reference",
    exact: true,
  });
  const automatic = library.getByRole("article", {
    name: "Mira (adult) character reference",
    exact: true,
  });
  await expect(
    provided.getByText("Provided reference", { exact: true }),
  ).toBeVisible();
  await expect(
    provided.getByRole("img", { name: "Asin reference", exact: true }),
  ).toBeVisible();
  const providedSource = await provided.getByRole("img").getAttribute("src");
  await expect(
    automatic.getByText("Needs generation", { exact: true }),
  ).toBeVisible();
  await expect(automatic).toContainText(
    "An adult cartographer with a composed expression and short dark hair.",
  );
  expect(mutations).toEqual([]);
  const first = page.getByRole("region", { name: "Page 1 image", exact: true });
  await first
    .getByRole("button", { name: "Generate image", exact: true })
    .click();
  await expect(
    page.getByText("Current character: Mira (adult)", { exact: true }),
  ).toBeVisible();
  await expect(
    page.getByText("Creating character reference", { exact: true }),
  ).toBeVisible();
  await expect(
    automatic.getByText("Creating reference", { exact: true }),
  ).toBeVisible();
  await expect(library).toHaveAttribute("open", "");
  result = {
    ...result,
    phase: "generating_page",
    current_character: undefined,
    message: "Character reference saved. Generating page 1.",
    characters: [
      result.characters![0],
      {
        ...result.characters![1],
        status: "ready",
        generated_at: 25,
        url: `${base}/characters/mira-adult/image`,
        file: "characters/mira-adult.png",
      },
    ],
    renders: [
      {
        number: 1,
        status: "rendering",
        generated_references: ["Mira (adult)"],
      },
    ],
  };
  await expect(
    automatic.getByText("Auto-generated", { exact: true }),
  ).toBeVisible({ timeout: 10000 });
  await expect(
    automatic.getByRole("img", { name: "Mira (adult) reference", exact: true }),
  ).toBeVisible();
  await expect(
    automatic.getByRole("link", { name: "Download reference", exact: true }),
  ).toHaveAttribute("href", `${base}/characters/mira-adult/image`);
  await expect(provided.getByRole("img")).toHaveAttribute(
    "src",
    providedSource!,
  );
  result = {
    ...result,
    status: "ready",
    pages_done: 1,
    renders: [
      {
        number: 1,
        status: "ready",
        url: `${imageBase}/1`,
        generated_references: ["Mira (adult)"],
      },
    ],
  };
  await expect(
    first.getByRole("img", { name: "Generated page 1", exact: true }),
  ).toBeVisible({ timeout: 10000 });
  await expect(
    first.getByText("Auto-generated references: Mira (adult).", {
      exact: true,
    }),
  ).toBeVisible();
  const second = page.getByRole("region", {
    name: "Page 2 image",
    exact: true,
  });
  await second
    .getByRole("button", { name: "Generate image", exact: true })
    .click();
  await expect(
    second.getByText("Auto-generated references: Mira (adult).", {
      exact: true,
    }),
  ).toBeVisible();
  expect(created).toBe(1);
  expect(mutations.map((body) => body.pages)).toEqual([[1], [2]]);
  await page.reload();
  await expect(
    page.getByText("Character references · 2 saved", { exact: true }),
  ).toBeVisible();
  await library.locator("summary").click();
  await expect(
    provided.getByText("Provided reference", { exact: true }),
  ).toBeVisible();
  await expect(provided.getByRole("img")).toHaveAttribute(
    "src",
    providedSource!,
  );
  await expect(
    automatic.getByText("Auto-generated", { exact: true }),
  ).toBeVisible();
  await expect(automatic).toContainText(
    "An adult cartographer with a composed expression and short dark hair.",
  );
  expect(mutations).toHaveLength(2);
  await page.screenshot({
    path: "test-results/page-character-references-desktop.png",
    fullPage: true,
  });
  await page.setViewportSize({ width: 390, height: 844 });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
  await page.screenshot({
    path: "test-results/page-character-references-mobile.png",
    fullPage: true,
  });
});

test("character reference errors remain visible without claiming the page was generated", async ({
  page,
}) => {
  const characters = characterReferences();
  let result: StoryPageImages = {
    ...images(),
    status: "running",
    phase: "generating_character",
    current_character: "Mira (adult)",
    message: "Creating Mira's character reference.",
    characters: [characters[0], { ...characters[1], status: "generating" }],
  };
  await fixtures(
    page,
    prompts,
    () => result,
    () => {
      throw new Error("GET must not create references");
    },
  );
  await page.goto("/#view=page-prompts&project=atlas");
  const library = page.locator("details.page-character-references");
  await library.locator("summary").click();
  const automatic = library.getByRole("article", {
    name: "Mira (adult) character reference",
    exact: true,
  });
  await expect(
    automatic.getByText("Creating reference", { exact: true }),
  ).toBeVisible();
  result = {
    ...result,
    status: "failed",
    phase: "failed",
    current_character: undefined,
    message: "Character reference could not be created. Retry the page image.",
    characters: [
      characters[0],
      {
        ...characters[1],
        status: "failed",
        error: "Could not create Mira's reference.",
      },
    ],
    renders: [
      {
        number: 1,
        status: "failed",
        error: "The required character reference is not ready.",
      },
    ],
  };
  await expect(automatic.getByRole("alert")).toContainText(
    "Could not create Mira's reference.",
    { timeout: 10000 },
  );
  await expect(
    automatic.getByText("Generation failed", { exact: true }),
  ).toBeVisible();
  await expect(
    automatic.getByText("Auto-generated", { exact: true }),
  ).toHaveCount(0);
  await expect(
    page
      .getByRole("region", { name: "Page 1 image", exact: true })
      .getByRole("img"),
  ).toHaveCount(0);
  await expect(
    page.getByRole("button", {
      name: "Generate missing page images",
      exact: true,
    }),
  ).toBeEnabled();
});
