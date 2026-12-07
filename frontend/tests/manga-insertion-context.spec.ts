import {
  expect,
  test,
  type APIRequestContext,
  type Page,
} from "@playwright/test";

// Abstract fixture art. Only generation transport is mocked; page storage is Flask.
const imageBytes = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAIAAAADCAIAAAA2iEnWAAAAFElEQVR4nGMsaStnYGBgYmBgQFAAG7QBd4AIOc4AAAAASUVORK5CYII=",
  "base64",
);
const originalLabels = ["2", "2_a", "3", "100"];
const libraryUrl = (project: string) =>
  `/api/project/${encodeURIComponent(project)}/manga-pages`;

interface GenerationState {
  id: string;
  status: "ready" | "running";
  label: string;
  after?: string;
  before?: string | null;
  message: string;
  error: string;
  connection: { configured: boolean; label: string; message: string };
  options: { model: string; quality: string };
}

async function saveImage(
  request: APIRequestContext,
  project: string,
  label: string,
  gap?: { after: string; before: string | null },
) {
  const response = await request.post(libraryUrl(project), {
    multipart: {
      label,
      ...(gap ? { after: gap.after, before: gap.before ?? "" } : {}),
      image: {
        name: "lantern.png",
        mimeType: "image/png",
        buffer: imageBytes,
      },
    },
  });
  expect(response.ok(), await response.text()).toBe(true);
}

async function createLibrary(request: APIRequestContext, title: string) {
  const created = await request.post("/api/project/create", {
    data: {
      title,
      genre: "Mystery",
      premise: "A mapmaker examines a lantern in an old archive.",
    },
  });
  expect(created.ok()).toBe(true);
  const project = (await created.json()).project as string;
  for (const label of originalLabels) await saveImage(request, project, label);
  return project;
}

async function mockGeneration(page: Page, project: string) {
  // A previous end-of-book render must never choose the next insertion context.
  let state: GenerationState = {
    id: "historical-ending-render",
    status: "ready",
    label: "101",
    after: "100",
    before: null,
    message: "Page 101 was saved earlier.",
    error: "",
    connection: {
      configured: true,
      label: "Image Harness MCP",
      message: "Existing test connection.",
    },
    options: { model: "gpt-image-2.6-flare", quality: "high" },
  };
  const submissions: Record<string, unknown>[] = [];
  await page.route(`**${libraryUrl(project)}/generation`, (route) =>
    route.fulfill({ json: state }),
  );
  await page.route(`**${libraryUrl(project)}/generate`, async (route) => {
    const body = route.request().postDataJSON();
    submissions.push(body);
    state = {
      ...state,
      id: `middle-page-job-${submissions.length}`,
      status: "running",
      label: body.label,
      after: body.after,
      before: body.before,
      options: body.options,
      message: `Rendering inserted page ${body.label}…`,
    };
    await route.fulfill({ status: 202, json: state });
  });
  return {
    submissions,
    finish: () => {
      state = {
        ...state,
        status: "ready",
        message: `Page ${state.label} saved.`,
      };
    },
  };
}

async function readPageTwo(page: Page, project: string) {
  await page.goto(`/#view=manga-pages&project=${project}`);
  await page.getByRole("button", { name: "Read page 2", exact: true }).click();
  await expect(
    page.getByRole("heading", { name: "Page 2", exact: true }),
  ).toBeVisible();
}

async function expectLibraryOrder(
  request: APIRequestContext,
  project: string,
  labels: string[],
) {
  const saved = await (await request.get(libraryUrl(project))).json();
  expect(saved.pages.map((item: { label: string }) => item.label)).toEqual(
    labels,
  );
}

test("top Add uses the selected middle gap despite an ending render and a later-numbered label", async ({
  page,
  request,
}) => {
  const project = await createLibrary(
    request,
    "Middle manga generation context",
  );
  const mocked = await mockGeneration(page, project);
  await readPageTwo(page, project);
  await page
    .getByRole("button", { name: "Refresh pages", exact: true })
    .click();
  await expect(
    page.getByRole("heading", { name: "Page 2", exact: true }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Add page", exact: true }).click();
  await expect(
    page.getByLabel("Insert after page", { exact: true }),
  ).toHaveValue("2");
  await expect(page.getByLabel("Page label", { exact: true })).toHaveValue(
    "2_b",
  );
  await page
    .getByRole("button", { name: "Generate with Image Harness", exact: true })
    .click();
  await page.getByLabel("Page label", { exact: true }).fill("999");
  await expect(
    page.getByText("Between pages 2 and 2_a", { exact: true }),
  ).toBeVisible();
  await expect(
    page.getByLabel("Insert after page", { exact: true }),
  ).toHaveValue("2");
  await page
    .getByLabel("What happens on this page", { exact: true })
    .fill("A close view of the lantern's engraved compass.");
  await page
    .getByRole("button", { name: "Generate and insert page", exact: true })
    .click();
  await expect.poll(() => mocked.submissions.length).toBe(1);
  expect(mocked.submissions[0]).toMatchObject({
    label: "999",
    after: "2",
    before: "2_a",
    prompt: "A close view of the lantern's engraved compass.",
  });
  await saveImage(request, project, "999", { after: "2", before: "2_a" });
  mocked.finish();
  await expect(
    page.getByRole("heading", { name: "Page 999", exact: true }),
  ).toBeVisible();
  const ordered = ["2", "999", "2_a", "3", "100"];
  await expect(
    page.getByRole("combobox", { name: "Go to manga page" }).locator("option"),
  ).toHaveText(ordered.map((label) => `Page ${label}`));
  await page.getByRole("button", { name: "Next page", exact: true }).click();
  await expect(
    page.getByRole("heading", { name: "Page 2_a", exact: true }),
  ).toBeVisible();
  await expectLibraryOrder(request, project, ordered);
  for (const label of originalLabels) {
    const original = await request.get(`${libraryUrl(project)}/${label}/image`);
    expect(await original.body()).toEqual(imageBytes);
  }
  await page.reload();
  await expect(page.getByRole("button", { name: /^Read page / })).toHaveText(
    ordered.map((label) => new RegExp(`Page ${label}`)),
  );
  await expectLibraryOrder(request, project, ordered);
  expect(mocked.submissions).toHaveLength(1);
});

test("choosing another insertion gap updates the suggestion and request context independently of its label", async ({
  page,
  request,
}) => {
  const project = await createLibrary(request, "Choose middle manga gap");
  const mocked = await mockGeneration(page, project);
  await readPageTwo(page, project);
  await page
    .getByRole("button", { name: "Insert after this page", exact: true })
    .click();
  const anchor = page.getByLabel("Insert after page", { exact: true });
  await expect(anchor).toHaveValue("2");
  await anchor.selectOption("3");
  await expect(
    page.getByText("Between pages 3 and 100", { exact: true }),
  ).toBeVisible();
  await expect(page.getByLabel("Page label", { exact: true })).toHaveValue(
    "3_a",
  );
  await page.getByLabel("Page label", { exact: true }).fill("777");
  await expect(anchor).toHaveValue("3");
  await page
    .getByRole("button", { name: "Generate with Image Harness", exact: true })
    .click();
  await page
    .getByRole("button", { name: "Generate and insert page", exact: true })
    .click();
  await expect.poll(() => mocked.submissions.length).toBe(1);
  expect(mocked.submissions[0]).toMatchObject({
    label: "777",
    after: "3",
    before: "100",
    prompt: "",
  });
  await saveImage(request, project, "777", { after: "3", before: "100" });
  mocked.finish();
  await expect(
    page.getByRole("heading", { name: "Page 777", exact: true }),
  ).toBeVisible();
  await expectLibraryOrder(request, project, ["2", "2_a", "3", "777", "100"]);
});

test("upload insertion stays directly after the selected page when the first suffix is occupied", async ({
  page,
  request,
}) => {
  const project = await createLibrary(
    request,
    "Upload occupied middle manga gap",
  );
  const mocked = await mockGeneration(page, project);
  await readPageTwo(page, project);
  await page
    .getByRole("button", { name: "Insert after this page", exact: true })
    .click();
  await expect(
    page.getByLabel("Insert after page", { exact: true }),
  ).toHaveValue("2");
  await expect(page.getByLabel("Page label", { exact: true })).toHaveValue(
    "2_b",
  );
  await page.getByLabel("Page image", { exact: true }).setInputFiles({
    name: "lantern.png",
    mimeType: "image/png",
    buffer: imageBytes,
  });
  await page.getByRole("button", { name: "Save page", exact: true }).click();
  await expect(
    page.getByRole("heading", { name: "Page 2_b", exact: true }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Next page", exact: true }).click();
  await expect(
    page.getByRole("heading", { name: "Page 2_a", exact: true }),
  ).toBeVisible();
  const ordered = ["2", "2_b", "2_a", "3", "100"];
  await expectLibraryOrder(request, project, ordered);
  await page.reload();
  await expect(page.getByRole("button", { name: /^Read page / })).toHaveCount(
    5,
  );
  const labels = await page
    .getByRole("button", { name: /^Read page / })
    .evaluateAll((buttons) =>
      buttons.map((button) => button.getAttribute("aria-label")),
    );
  expect(labels).toEqual(ordered.map((label) => `Read page ${label}`));
  expect(mocked.submissions).toHaveLength(0);
});
