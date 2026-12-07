import {
  expect,
  test,
  type APIRequestContext,
  type Page,
} from "@playwright/test";

// A 400 × 600 abstract panel layout; tests never open a user's story artwork.
const imageBytes = Buffer.from(
  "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",
  "base64",
);

async function createProject(request: APIRequestContext, title: string) {
  const response = await request.post("/api/project/create", {
    data: {
      title,
      genre: "Mystery",
      premise: "A mapmaker follows a lantern through an old archive.",
    },
  });
  expect(response.ok()).toBe(true);
  return (await response.json()).project as string;
}

const libraryUrl = (project: string) =>
  `/api/project/${encodeURIComponent(project)}/manga-pages`;

async function saveImage(
  request: APIRequestContext,
  project: string,
  label: string,
) {
  const response = await request.post(libraryUrl(project), {
    multipart: {
      label,
      image: {
        name: "archive.png",
        mimeType: "image/png",
        buffer: imageBytes,
      },
    },
  });
  expect(response.ok()).toBe(true);
}

async function fillImage(page: Page) {
  await page.getByLabel("Page image", { exact: true }).setInputFiles({
    name: "archive.png",
    mimeType: "image/png",
    buffer: imageBytes,
  });
}

test("real Flask: upload and insert finished pages without renumbering later pages", async ({
  page,
  request,
}) => {
  const project = await createProject(request, "Manga browser insertion");
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto(`/#view=manga-pages&project=${project}`);
  await expect(
    page
      .getByRole("navigation", { name: "Story workspace" })
      .getByRole("button", { name: "Manga pages", exact: true }),
  ).toHaveAttribute("aria-current", "page");
  await expect(
    page.getByRole("heading", { name: "Manga pages", exact: true }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Add page", exact: true }).click();
  await page.getByLabel("Page label", { exact: true }).fill("123");
  await fillImage(page);
  await page.getByRole("button", { name: "Save page", exact: true }).click();
  await expect(
    page.getByRole("heading", { name: "Page 123", exact: true }),
  ).toBeVisible();
  await saveImage(request, project, "124");
  await page.reload();
  await page
    .getByRole("button", { name: "Read page 123", exact: true })
    .click();
  await expect(
    page.getByRole("heading", { name: "Page 123", exact: true }),
  ).toBeVisible();

  for (const label of ["123_a", "123_b"]) {
    await page
      .getByRole("button", { name: "Insert after this page", exact: true })
      .click();
    await expect(page.getByLabel("Page label", { exact: true })).toHaveValue(
      label,
    );
    await fillImage(page);
    await page.getByRole("button", { name: "Save page", exact: true }).click();
    await expect(
      page.getByRole("heading", { name: `Page ${label}`, exact: true }),
    ).toBeVisible();
  }

  const jump = page.getByRole("combobox", {
    name: "Go to manga page",
    exact: true,
  });
  await expect(jump.locator("option")).toHaveText([
    "Page 123",
    "Page 123_a",
    "Page 123_b",
    "Page 124",
  ]);
  await page.getByRole("button", { name: "Next page", exact: true }).click();
  await expect(jump).toHaveValue("124");
  await expect(
    page.getByRole("button", { name: "Next page", exact: true }),
  ).toBeDisabled();
  await page
    .getByRole("button", { name: "Previous page", exact: true })
    .click();
  await expect(jump).toHaveValue("123_b");
  await page.getByRole("heading", { name: "Page 123_b", exact: true }).click();
  await page.keyboard.press("ArrowLeft");
  await expect(jump).toHaveValue("123_a");

  const response = await request.get(libraryUrl(project));
  const saved = await response.json();
  expect(saved.folder).toContain(`${project}/manga_pages`);
  expect(saved.pages.map((item: { label: string }) => item.label)).toEqual([
    "123",
    "123_a",
    "123_b",
    "124",
  ]);
  await page.reload();
  for (const label of ["123", "123_a", "123_b", "124"])
    await expect(
      page.getByRole("button", { name: `Read page ${label}`, exact: true }),
    ).toBeVisible();
  expect(errors).toEqual([]);
});

test("real Flask: renaming persists and duplicate labels preserve both saved images", async ({
  page,
  request,
}) => {
  const project = await createProject(request, "Manga browser rename");
  await saveImage(request, project, "123");
  await saveImage(request, project, "123_a");
  await page.goto(`/#view=manga-pages&project=${project}`);
  await page
    .getByRole("button", { name: "Read page 123_a", exact: true })
    .click();
  const rename = page.getByRole("form", { name: "Rename manga page" });
  await rename.getByLabel("New page label", { exact: true }).fill("123_b");
  await rename
    .getByRole("button", { name: "Rename page", exact: true })
    .click();
  await expect(
    page.getByRole("heading", { name: "Page 123_b", exact: true }),
  ).toBeVisible();
  await rename.getByLabel("New page label", { exact: true }).fill("123");
  await rename
    .getByRole("button", { name: "Rename page", exact: true })
    .click();
  await expect(page.getByRole("alert")).toBeVisible();
  await expect(
    page.getByRole("heading", { name: "Page 123_b", exact: true }),
  ).toBeVisible();

  const download = await request.get(
    `${libraryUrl(project)}/123_b/image?download=1`,
  );
  expect(download.ok()).toBe(true);
  expect(download.headers()["content-disposition"]).toContain("123_b.png");
  expect(await download.body()).toEqual(imageBytes);
  await page.reload();
  await expect(
    page.getByRole("button", { name: "Read page 123_b", exact: true }),
  ).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Read page 123_a", exact: true }),
  ).toHaveCount(0);
  const saved = await (await request.get(libraryUrl(project))).json();
  expect(saved.pages.map((item: { label: string }) => item.label)).toEqual([
    "123",
    "123_b",
  ]);
});

test("real Flask: mobile gallery and reader fit the viewport", async ({
  page,
  request,
}) => {
  const project = await createProject(request, "Manga browser mobile");
  for (const label of ["124", "123_b", "123", "123_a"])
    await saveImage(request, project, label);
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(`/#view=manga-pages&project=${project}`);
  const thumbs = page.getByRole("button", { name: /^Read page / });
  await expect(thumbs).toHaveCount(4);
  await expect(thumbs.first().getByRole("img")).toHaveJSProperty(
    "naturalWidth",
    400,
  );
  expect(
    await thumbs.evaluateAll((buttons) =>
      buttons.map((button) => button.getAttribute("aria-label")),
    ),
  ).toEqual([
    "Read page 123",
    "Read page 123_a",
    "Read page 123_b",
    "Read page 124",
  ]);
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
  await page.screenshot({
    path: "test-results/manga-pages-mobile-library.png",
    fullPage: true,
  });
  await thumbs.first().click();
  await expect(
    page.getByRole("heading", { name: "Page 123", exact: true }),
  ).toBeVisible();
  await expect(
    page.getByRole("img", { name: "Manga page 123", exact: true }),
  ).toHaveJSProperty("naturalWidth", 400);
  await expect(
    page.getByRole("button", { name: "Previous page", exact: true }),
  ).toBeDisabled();
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
  await page.screenshot({
    path: "test-results/manga-pages-mobile-reader.png",
    fullPage: true,
  });
  await page.getByRole("button", { name: "Page library", exact: true }).click();
  await expect(thumbs).toHaveCount(4);
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.screenshot({
    path: "test-results/manga-pages-desktop-library.png",
    fullPage: true,
  });
});
