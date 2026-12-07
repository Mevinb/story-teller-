import {
  expect,
  test,
  type APIRequestContext,
  type Page,
} from "@playwright/test";

// Abstract test art; generation endpoints are mocked and never contact a provider.
const imageBytes = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAIAAAADCAIAAAA2iEnWAAAAFElEQVR4nGMsaStnYGBgYmBgQFAAG7QBd4AIOc4AAAAASUVORK5CYII=",
  "base64",
);

interface Generation {
  id?: string;
  status: "idle" | "running" | "ready" | "failed" | "stopped";
  label?: string;
  after?: string;
  message: string;
  error: string;
  connection: { configured: boolean; label: string; message: string };
  options: { model: string; quality: "low" | "medium" | "high" };
}

const libraryUrl = (project: string) =>
  `/api/project/${encodeURIComponent(project)}/manga-pages`;

function generation(): Generation {
  return {
    status: "idle",
    message: "Ready to make an inserted page.",
    error: "",
    connection: {
      configured: true,
      label: "Image Harness MCP",
      message: "Uses the configured image connection.",
    },
    options: { model: "gpt-image-2.6-flare", quality: "high" },
  };
}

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

async function mockGeneration(
  page: Page,
  project: string,
  initial = generation(),
) {
  let state = initial;
  const submissions: Record<string, unknown>[] = [];
  await page.route(`**${libraryUrl(project)}/generation`, (route) =>
    route.fulfill({ json: state }),
  );
  await page.route(`**${libraryUrl(project)}/generate`, async (route) => {
    const body = route.request().postDataJSON();
    submissions.push(body);
    state = {
      ...state,
      id: `test-render-${submissions.length}`,
      status: "running",
      label: body.label,
      after: body.after,
      options: body.options,
      message: `Rendering page ${body.label} with Image Harness…`,
      error: "",
    };
    await route.fulfill({ status: 202, json: state });
  });
  return {
    submissions,
    update: (changes: Partial<Generation>) => {
      state = { ...state, ...changes };
    },
  };
}

async function openInsert(page: Page, project: string) {
  await page.goto(`/#view=manga-pages&project=${project}`);
  await page
    .getByRole("button", { name: "Read page 123", exact: true })
    .click();
  await page
    .getByRole("button", { name: "Insert after this page", exact: true })
    .click();
  await page
    .getByRole("button", { name: "Generate with Image Harness", exact: true })
    .click();
}

test("inserted Image Harness page uses selected context and joins the real library in order", async ({
  page,
  request,
}) => {
  const project = await createProject(request, "Harness insertion context");
  await saveImage(request, project, "123");
  await saveImage(request, project, "124");
  const mocked = await mockGeneration(page, project);
  await openInsert(page, project);
  await expect(page.getByLabel("Page label", { exact: true })).toHaveValue(
    "123_a",
  );
  await page
    .getByLabel("What happens on this page", { exact: true })
    .fill("Mira examines the map beneath the lantern.");
  await page
    .getByLabel("Image model", { exact: true })
    .selectOption("gpt-image-2.6-sunburst");
  await page
    .getByLabel("Image quality", { exact: true })
    .selectOption("medium");
  await page.screenshot({
    path: "test-results/manga-page-generation-desktop-form.png",
    fullPage: true,
  });
  await page
    .getByRole("button", { name: "Generate and insert page", exact: true })
    .click();
  await expect.poll(() => mocked.submissions.length).toBe(1);
  expect(mocked.submissions[0]).toEqual({
    label: "123_a",
    after: "123",
    before: "124",
    prompt: "Mira examines the map beneath the lantern.",
    options: { model: "gpt-image-2.6-sunburst", quality: "medium" },
  });
  await expect(
    page.getByText("Rendering page 123_a with Image Harness…"),
  ).toBeVisible();
  await saveImage(request, project, "123_a");
  mocked.update({
    status: "ready",
    message: "Page 123_a saved.",
  });
  await expect(
    page.getByRole("heading", { name: "Page 123_a", exact: true }),
  ).toBeVisible();
  await expect(
    page.getByRole("combobox", { name: "Go to manga page" }).locator("option"),
  ).toHaveText(["Page 123", "Page 123_a", "Page 124"]);
  const saved = await (await request.get(libraryUrl(project))).json();
  expect(saved.pages.map((item: { label: string }) => item.label)).toEqual([
    "123",
    "123_a",
    "124",
  ]);
  for (const label of ["123", "124"]) {
    const original = await request.get(`${libraryUrl(project)}/${label}/image`);
    expect(await original.body()).toEqual(imageBytes);
  }
  await page.reload();
  await expect(
    page.getByRole("button", { name: "Read page 123_a", exact: true }),
  ).toBeVisible();
  expect(mocked.submissions).toHaveLength(1);
});

test("failed generation retains insertion instructions for retry", async ({
  page,
  request,
}) => {
  const project = await createProject(request, "Harness insertion retry");
  await saveImage(request, project, "123");
  await saveImage(request, project, "124");
  const mocked = await mockGeneration(page, project);
  await openInsert(page, project);
  const instructions = page.getByLabel("What happens on this page", {
    exact: true,
  });
  await instructions.fill("A close view of the map's hidden compass.");
  await page
    .getByRole("button", { name: "Generate and insert page", exact: true })
    .click();
  await expect.poll(() => mocked.submissions.length).toBe(1);
  mocked.update({
    status: "failed",
    error: "Image service is unavailable. Retry this page.",
    message: "Page generation failed.",
  });
  await expect(
    page.getByText("Image service is unavailable. Retry this page."),
  ).toBeVisible();
  await expect(instructions).toHaveValue(
    "A close view of the map's hidden compass.",
  );
  await expect(page.getByLabel("Page label", { exact: true })).toHaveValue(
    "123_a",
  );
  const before = await (await request.get(libraryUrl(project))).json();
  expect(before.pages.map((item: { label: string }) => item.label)).toEqual([
    "123",
    "124",
  ]);
  await page
    .getByRole("button", { name: "Generate and insert page", exact: true })
    .click();
  await expect.poll(() => mocked.submissions.length).toBe(2);
  expect(mocked.submissions[1]).toEqual(mocked.submissions[0]);
  await saveImage(request, project, "123_a");
  mocked.update({ status: "ready", message: "Page 123_a saved." });
  await expect(
    page.getByRole("heading", { name: "Page 123_a", exact: true }),
  ).toBeVisible();
});

test("unconfigured Image Harness explains setup while uploads remain available", async ({
  page,
  request,
}) => {
  const project = await createProject(
    request,
    "Harness insertion configuration",
  );
  const initial = generation();
  initial.connection = {
    configured: false,
    label: "Image Harness MCP",
    message: "Configure the existing Image Harness connection on the server.",
  };
  const mocked = await mockGeneration(page, project, initial);
  await page.goto(`/#view=manga-pages&project=${project}`);
  await page.getByRole("button", { name: "Add page", exact: true }).click();
  await page
    .getByRole("button", { name: "Generate with Image Harness", exact: true })
    .click();
  await expect(
    page.getByText(
      "Configure the existing Image Harness connection on the server.",
    ),
  ).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Generate and insert page", exact: true }),
  ).toBeDisabled();
  await page.setViewportSize({ width: 390, height: 844 });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
  await page.screenshot({
    path: "test-results/manga-page-generation-mobile-form.png",
    fullPage: true,
  });
  await page.getByRole("button", { name: "Upload image", exact: true }).click();
  await expect(page.getByLabel("Page image", { exact: true })).toBeVisible();
  expect(mocked.submissions).toHaveLength(0);
});

test("running insertion survives a browser reload and fits a mobile viewport", async ({
  page,
  request,
}) => {
  const project = await createProject(request, "Harness insertion reload");
  await saveImage(request, project, "123");
  await saveImage(request, project, "124");
  const mocked = await mockGeneration(page, project, {
    ...generation(),
    id: "existing-render",
    status: "running",
    label: "123_a",
    after: "123",
    message: "Rendering page 123_a with Image Harness…",
  });
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(`/#view=manga-pages&project=${project}`);
  await expect(
    page.getByText("Rendering page 123_a with Image Harness…"),
  ).toBeVisible();
  await page.reload();
  await expect(
    page.getByText("Rendering page 123_a with Image Harness…"),
  ).toBeVisible();
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
  expect(mocked.submissions).toHaveLength(0);
  await saveImage(request, project, "123_a");
  mocked.update({ status: "ready", message: "Page 123_a saved." });
  await expect(
    page.getByRole("heading", { name: "Page 123_a", exact: true }),
  ).toBeVisible();
  expect(mocked.submissions).toHaveLength(0);
});
