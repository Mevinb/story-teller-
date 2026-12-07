export type View =
  | "library"
  | "create"
  | "edit"
  | "premise"
  | "generate"
  | "manual"
  | "reader"
  | "combine"
  | "bible"
  | "logs"
  | "manga"
  | "page-prompts"
  | "local-manga"
  | "manga-pages"
  | "vision"
  | "settings";
export interface Character {
  description?: string;
  traits?: string[];
  [key: string]: unknown;
}
export interface StoryPageSettings {
  model_backend?: "selected" | "groq";
  groq_model?: string;
  color: "color" | "bw";
  reading: "rtl" | "ltr";
  aspect: string;
  panels_per_page: number;
}
export interface StoryChapterCoverage {
  number: number;
  title: string;
  status: "complete" | "in_progress" | "pending" | "empty" | "stale";
  scenes_done: number;
  scenes_total: number;
  pages: number;
}
export interface StoryPagePrompts {
  has_saved_data?: boolean;
  saved_files?: { text: string; json: string; pages: string };
  status: "idle" | "running" | "stopping" | "stopped" | "failed" | "ready";
  phase?: string;
  settings: StoryPageSettings;
  stale: boolean;
  message?: string;
  error?: string;
  chapters?: number;
  chapters_done?: number;
  chapter_coverage?: StoryChapterCoverage[];
  scenes_total?: number;
  scenes_done?: number;
  retry_count?: number;
  retry_at?: number;
  recovered_scenes?: number;
  warnings: string[];
  pages: {
    number: number;
    chapter: number;
    scene: number;
    prompt: string;
    adaptation: { approach: string; note: string };
    recovery?: {
      method: "schema_repair" | "minimal_storyboard" | "validated_partial";
      attempts: number;
      reasons: string[];
    };
    context?: {
      transition: string;
      continuity_label: string;
      location: string;
      time: string;
    };
    layout: { tiers: number; boxes: MangaBox[] };
    references: (MangaReference & { available: boolean })[];
  }[];
}
export interface StoryPageImageSettings {
  model: string;
  quality: "low" | "medium" | "high";
}
export interface LocalMangaSettings {
  groq_model: string;
  visual_style?: "realistic" | "cartoon";
  start_chapter: number;
  end_chapter: number;
  pacing?: "scene";
  steps: number;
  width: number;
  height: number;
}
export interface LocalMangaCharacter {
  name: string;
  expression: string;
  pose: string;
  action: string;
  outfit: string;
  visible_region?: "face" | "hands" | "upper_body" | "full";
  coverage?: string;
}
export interface LocalMangaPanel {
  size: string;
  shot: string;
  angle: string;
  setting: string;
  lighting: string;
  description: string;
  focus: "interaction" | "faces" | "hands" | "detail" | "environment";
  wardrobe_stage?: number;
  characters: LocalMangaCharacter[];
  extras: string;
  dialogue: MangaLine[];
  seed?: number;
}
export interface LocalMangaScript {
  panels: LocalMangaPanel[];
  page_turn_hook?: string;
}
export interface LocalMangaVersion {
  id: number;
  revision: number;
  image_url?: string;
  created_at?: number;
  current?: boolean;
}
export interface LocalMangaPage {
  number: number;
  display_number?: number;
  scene_page_index?: number;
  superseded?: boolean;
  archived?: boolean;
  chapter: number;
  scene: number;
  panel_count: number;
  status: string;
  prompt: string;
  image_url?: string;
  error?: string;
  revision?: number;
  dirty?: boolean;
  script?: LocalMangaScript;
  allowed_names?: string[];
  versions?: LocalMangaVersion[];
}
export interface LocalMangaState {
  status: "idle" | "running" | "stopping" | "stopped" | "ready" | "failed";
  phase?: string;
  message?: string;
  error?: string;
  settings: LocalMangaSettings;
  chapters: { number: number; title: string; scenes_total: number }[];
  pages: LocalMangaPage[];
  archived_pages?: LocalMangaPage[];
  can_continue?: boolean;
  cast_names?: string[];
  cursor?: {
    chapter?: number;
    scene?: number;
    page?: number;
    phase?: string;
    scenes_done?: number;
    scenes_total?: number;
  };
  comfy: {
    reachable: boolean;
    can_start?: boolean;
    url: string;
    error?: string;
    models_ready: boolean;
    missing: string[];
  };
  scenes_done: number;
  scenes_total: number;
  pages_done: number;
}
export interface StoryPageImageRender {
  number: number;
  status: "queued" | "rendering" | "ready" | "failed" | "stale";
  url?: string;
  file?: string;
  error?: string;
  missing_references?: string[];
  generated_references?: string[];
  updated_at?: number;
}
export interface StoryPageCharacterReference {
  id: string;
  name: string;
  variant: string;
  label: string;
  origin: "provided" | "generated";
  status: "ready" | "missing" | "generating" | "failed";
  description: string;
  file?: string;
  url?: string;
  error?: string;
  generated_at?: number;
}
export interface StoryPageImages {
  status: "idle" | "running" | "stopping" | "stopped" | "ready" | "failed";
  message: string;
  error: string;
  phase?: string;
  current_character?: string;
  characters?: StoryPageCharacterReference[];
  current_page?: number;
  pages_total: number;
  pages_done: number;
  pages_failed: number;
  settings: StoryPageImageSettings;
  connection: { configured: boolean; label: string; message: string };
  renders: StoryPageImageRender[];
  warnings: string[];
}
export interface Metadata {
  title?: string;
  genre?: string;
  premise?: string;
  setting?: string;
  themes?: string[];
  current_chapter?: number;
  [key: string]: unknown;
}
export interface StoryState {
  metadata: Metadata;
  characters: Record<string, Character>;
  [key: string]: unknown;
}
export interface Project {
  name: string;
  title: string;
  genre: string;
  premise: string;
  total_chapters: number;
  word_count: number;
  characters: string[];
  created_at?: string;
}
export interface Model {
  id: string;
  name?: string;
  description?: string;
  context_window?: number;
  [key: string]: unknown;
}
export interface Catalog {
  active: string;
  backend_mode: string;
  groq_models: Model[];
  gemini_models: Model[];
  openrouter_models: Model[];
  local_models: string[];
  gemini_model: string;
}
export interface Chapter {
  number: number;
  title: string;
  words: number;
  status: string;
}
export interface ChapterText {
  chapter: number;
  content: string;
  title: string;
  status?: string;
}
export interface ManualStatus {
  active: boolean;
  chapter_num?: number;
  chapter_title?: string;
  scenes_completed?: number;
  completed_scenes?: (string | { text: string })[];
  is_generating?: boolean;
}
export interface Version {
  suffix: string;
  label: string;
  timestamp: number;
}
export interface PromptHighlight {
  title: string;
  context: string;
  prompt: string;
  references: string[];
}
export interface PromptResult {
  status: string;
  highlights: PromptHighlight[];
  error?: string;
}
export const identityFields = [
  "age_range",
  "gender",
  "face",
  "hair",
  "eyes",
  "skin",
  "build",
  "height",
  "distinctive_marks",
] as const;
export type IdentityField = (typeof identityFields)[number];
export interface CastEntry {
  name: string;
  reference: string;
  identity: Record<IdentityField, string>;
  identity_tags: string[];
  notes: string;
  analyzed_with: string;
  lora: { name: string; strength: number; trigger: string };
}
export interface ComfySettings {
  engine: "noobai" | "qwen";
  checkpoint: string;
  steps: number;
  cfg: number;
  sampler: string;
  scheduler: string;
  qwen_unet: string;
  qwen_clip: string;
  qwen_vae: string;
  qwen_steps: number;
  qwen_cfg: number;
  qwen_sampler: string;
  qwen_scheduler: string;
  qwen_resolution: number;
  page_width: number;
  page_height: number;
  border: number;
  gutter: number;
  seed_offset: number;
}
export interface MangaStyle {
  color: "bw" | "color";
  reading: "rtl" | "ltr";
  aspect: string;
  panels_per_page: number;
  art_style: string;
  style_tags: string;
  negative: string;
  letter_font: string;
  letter_size: number;
  comfy: ComfySettings;
}
export interface ComfyStatus {
  reachable: boolean;
  url: string;
  error: string;
  checkpoints: string[];
  loras: string[];
  unets?: string[];
  clips?: string[];
  vaes?: string[];
  samplers: string[];
  schedulers: string[];
  nodes?: string[];
}
export interface MangaBatch {
  status: "idle" | "running" | "stopping" | "stopped" | "done" | "failed";
  step?: string;
  chapter?: number | null;
  chapters?: number;
  chapter_index?: number;
  page?: number | null;
  pages?: number | null;
  pages_done?: number;
  pages_rendered?: number;
  message?: string;
  error?: string;
  skipped?: string[];
}
export interface LetteredPage {
  page: number;
  url: string;
  stale: boolean;
  warnings: string[];
  bubbles: {
    panel: number;
    line: number;
    type: MangaLine["type"];
    x: number;
    y: number;
    w: number;
    h: number;
  }[];
  panels: { x: number; y: number; w: number; h: number }[];
}
export interface RenderJob {
  key: string;
  page: number;
  panel: number | null;
  status: "queued" | "running" | "done" | "failed";
  error: string;
  stale: boolean;
  url: string;
}
export interface MangaReference {
  image: number | null;
  name: string;
  file: string;
  has_reference: boolean;
}
export const panelSizes = ["splash", "large", "medium", "small"] as const;
export const panelShots = [
  "establishing",
  "wide",
  "full",
  "medium",
  "closeup",
  "extreme_closeup",
] as const;
export const panelAngles = [
  "eye_level",
  "high",
  "low",
  "overhead",
  "side",
  "behind",
  "dutch",
  "pov",
] as const;
export const lineTypes = ["speech", "thought", "narration", "sfx"] as const;
export interface MangaLine {
  speaker: string;
  type: (typeof lineTypes)[number];
  text: string;
  pos?: [number, number];
}
export interface MangaCharacter {
  name: string;
  expression: string;
  pose: string;
  action: string;
  outfit: string;
}
export interface MangaPanel {
  index: number;
  size: string;
  shot: string;
  angle: string;
  setting?: string;
  lighting?: string;
  description: string;
  characters?: MangaCharacter[];
  extras?: string;
  seed?: number;
  dialogue: MangaLine[];
  natural: string;
  tags: {
    positive: string;
    negative: string;
    references: { name: string; file: string }[];
  };
}
export interface MangaBox {
  panel: number;
  x: number;
  y: number;
  w: number;
  h: number;
  position: string;
}
export interface MangaPage {
  number: number;
  scene: number;
  page_turn_hook: string;
  layout: { tiers: number; boxes: MangaBox[] };
  references: MangaReference[];
  natural: string;
  lettering: string;
  panels: MangaPanel[];
}
export interface MangaChapter {
  status: string;
  error: string;
  title: string;
  scene_count: number;
  scenes: { index: number; excerpt: string; pages: number }[];
  pages: MangaPage[];
  warnings: string[];
}
export type SettingValue = string | number | boolean;
export interface Settings {
  settings: Record<string, SettingValue>;
}
export interface StreamEvent {
  type: string;
  timestamp?: string;
  content?: string;
  payload?: string | Record<string, unknown>;
  data?: string | Record<string, unknown>;
}
export interface Activity {
  generation: boolean;
  combine: boolean;
  manual: boolean;
}
export interface ActivityEvent {
  id: number;
  timestamp: string;
  level: string;
  source: string;
  project: string;
  operation: string;
  message: string;
  details: Record<string, unknown>;
}
export interface ActivityFeed {
  events: ActivityEvent[];
  has_more: boolean;
  next_before: number | null;
  counts: Record<string, number>;
  projects: string[];
  server_time: string;
  active: {
    id: string;
    source: string;
    project: string;
    title: string;
    status: string;
    message: string;
    started: number;
    updated: number;
    details: Record<string, unknown>;
  }[];
}
