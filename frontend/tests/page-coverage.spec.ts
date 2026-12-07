import { expect, test, type Page } from "@playwright/test";
import type { StoryPagePrompts } from "../src/types";

const base = "/api/project/atlas/page-prompts";
function prompt(number: number): StoryPagePrompts["pages"][number] {
  return {
    number,
    chapter: number,
    scene: 1,
    prompt: `Photographic page from chapter ${number}.`,
    adaptation: { approach: "direct", note: "" },
    layout: {
      tiers: 1,
      boxes: [{ panel: 1, x: 0, y: 0, w: 1, h: 1, position: "full page" }],
    },
    references: [],
  };
}
function source(): StoryPagePrompts {
  return {
    status: "stopped",
    message: "Interrupted. Resume to continue from saved scenes.",
    settings: {
      color: "color",
      reading: "rtl",
      aspect: "2:3",
      panels_per_page: 4,
    },
    stale: false,
    has_saved_data: true,
    scenes_done: 2,
    scenes_total: 4,
    chapters: 3,
    chapters_done: 1,
    chapter_coverage: [
      {
        number: 1,
        title: "Chapter 1 — The archive",
        status: "complete",
        scenes_done: 1,
        scenes_total: 1,
        pages: 1,
      },
      {
        number: 2,
        title: "The coastline",
        status: "in_progress",
        scenes_done: 1,
        scenes_total: 2,
        pages: 1,
      },
      {
        number: 3,
        title:
          "The journey to the distant shore beyond the northern lighthouse",
        status: "pending",
        scenes_done: 0,
        scenes_total: 1,
        pages: 0,
      },
    ],
    warnings: [],
    pages: [prompt(1), prompt(2)],
  };
}
async function fixtures(page: Page, read: () => StoryPagePrompts) {
  await page.route("**/api/**", async (route) => {
    if (route.request().method() !== "GET")
      throw new Error("Coverage checks must not start generation");
    const data: Record<string, unknown> = {
      [base]: read(),
      [`${base}/images`]: {
        status: "idle",
        message: "",
        error: "",
        pages_total: 0,
        pages_done: 0,
        pages_failed: 0,
        settings: { model: "gpt-image-2.6-flare", quality: "high" },
        connection: {
          configured: false,
          label: "Image Harness MCP",
          message: "Not configured in this fixture.",
        },
        renders: [],
        warnings: [],
      },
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
    await route.fulfill({
      json: data[new URL(route.request().url()).pathname] || {},
    });
  });
}

test("chapter coverage includes pending source chapters and explains interrupted progress", async ({
  page,
}) => {
  let result = source();
  await fixtures(page, () => result);
  await page.goto("/#view=page-prompts&project=atlas");
  await expect(
    page.getByLabel("Chapter adaptation progress", { exact: true }),
  ).toHaveText("1 of 3 chapters complete · 1 in progress · 1 pending");
  await page.getByText("Chapter coverage", { exact: true }).click();
  const coverage = page.getByRole("list", {
    name: "Chapter coverage list",
    exact: true,
  });
  await expect(coverage.getByRole("listitem")).toHaveCount(3);
  await expect(coverage).toContainText("Chapter 1 — The archive");
  await expect(coverage).toContainText("1 of 2 scenes saved · 1 page prompt");
  await expect(coverage).toContainText("Pending");
  const chapters = page.getByLabel("Show chapters", { exact: true });
  await expect(chapters.locator("option")).toHaveCount(4);
  await expect(chapters.locator('option[value="1"]')).toHaveText(
    "Chapter 1 — The archive · Complete",
  );
  await expect(chapters).toHaveValue("0");
  await chapters.selectOption("3");
  await expect(
    page.getByRole("heading", {
      name: "Chapter 3 is waiting for adaptation",
      exact: true,
    }),
  ).toBeVisible();
  await expect(
    page.getByText(/Chapter 3 — The journey.*0 of 1 scenes saved\./),
  ).toBeVisible();
  await expect(
    page.getByText(
      "Resume page prompts to continue through the remaining chapters. Your completed scenes are kept.",
      { exact: true },
    ),
  ).toBeVisible();
  await expect(page.getByRole("article")).toHaveCount(0);
  await expect(
    page.getByRole("button", { name: "Resume page prompts", exact: true }),
  ).toBeEnabled();
  await chapters.selectOption("2");
  await expect(
    page.getByRole("article", { name: "Page prompt 2", exact: true }),
  ).toBeVisible();
  await page.setViewportSize({ width: 390, height: 844 });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
  result = {
    ...result,
    status: "idle",
    message: "",
    pages: [],
    scenes_done: 0,
    chapters_done: 0,
    chapter_coverage: result.chapter_coverage!.map((chapter) => ({
      ...chapter,
      status: "pending",
      scenes_done: 0,
      pages: 0,
    })),
  };
  await page.reload();
  await chapters.selectOption("3");
  await expect(
    page.getByText(
      "Generate whole story prompts to adapt every chapter in order.",
      { exact: true },
    ),
  ).toBeVisible();
});

test("a selected pending chapter receives its pages through polling without changing the filter", async ({
  page,
}) => {
  let result: StoryPagePrompts = {
    ...source(),
    status: "running",
    message: "Preparing the whole story…",
    scenes_done: 0,
    chapters_done: 0,
    pages: [],
    chapter_coverage: source().chapter_coverage!.map((chapter) => ({
      ...chapter,
      status: "pending",
      scenes_done: 0,
      pages: 0,
    })),
  };
  await fixtures(page, () => result);
  await page.goto("/#view=page-prompts&project=atlas");
  await expect(
    page.getByRole("region", { name: "Page prompt progress", exact: true }),
  ).toBeVisible();
  const chapters = page.getByLabel("Show chapters", { exact: true });
  await expect(chapters.locator("option")).toHaveCount(4);
  await chapters.selectOption("3");
  await expect(
    page.getByRole("heading", {
      name: "Chapter 3 is waiting for adaptation",
      exact: true,
    }),
  ).toBeVisible();
  await expect(
    page.getByText(
      "Generation will reach this chapter in story order. Its saved pages will appear here automatically.",
      { exact: true },
    ),
  ).toBeVisible();
  result = {
    ...result,
    status: "ready",
    message: "All saved chapters have page prompts.",
    scenes_done: 4,
    chapters_done: 3,
    pages: [prompt(1), prompt(2), prompt(3)],
    chapter_coverage: source().chapter_coverage!.map((chapter) => ({
      ...chapter,
      status: "complete",
      scenes_done: chapter.scenes_total,
      pages: 1,
    })),
  };
  await expect(
    page.getByRole("article", { name: "Page prompt 3", exact: true }),
  ).toBeVisible({ timeout: 10000 });
  await expect(chapters).toHaveValue("3");
  await expect(
    page.getByRole("article", { name: "Page prompt 1", exact: true }),
  ).toHaveCount(0);
  await expect(
    page.getByRole("article", { name: "Page prompt 2", exact: true }),
  ).toHaveCount(0);
  await expect(
    page.getByLabel("Chapter adaptation progress", { exact: true }),
  ).toHaveText("3 of 3 chapters complete");
  await expect(chapters.locator('option[value="3"]')).toContainText("Complete");
});

test("older prompt responses retain their existing chapter filter", async ({
  page,
}) => {
  const result = {
    ...source(),
    chapter_coverage: undefined,
    chapters_done: undefined,
  };
  await fixtures(page, () => result);
  await page.goto("/#view=page-prompts&project=atlas");
  const chapters = page.getByLabel("Show chapters", { exact: true });
  await expect(chapters.locator("option")).toHaveCount(3);
  await expect(chapters.locator('option[value="2"]')).toHaveText("Chapter 2");
  await expect(
    page.getByLabel("Chapter adaptation progress", { exact: true }),
  ).toHaveCount(0);
  await chapters.selectOption("2");
  await expect(
    page.getByRole("article", { name: "Page prompt 2", exact: true }),
  ).toBeVisible();
});
