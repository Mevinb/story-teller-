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
  | "vision"
  | "settings";
export interface Character {
  description?: string;
  traits?: string[];
  [key: string]: unknown;
}
export interface StoryPageSettings {
  color: "color" | "bw";
  reading: "rtl" | "ltr";
  aspect: string;
  panels_per_page: number;
}
export interface StoryPagePrompts {
  status: "idle" | "running" | "stopping" | "stopped" | "failed" | "ready";
  settings: StoryPageSettings;
  stale: boolean;
  message?: string;
  error?: string;
  chapters?: number;
  scenes_total?: number;
  scenes_done?: number;
  warnings: string[];
  pages: {
    number: number;
    chapter: number;
    scene: number;
    prompt: string;
    adaptation: { approach: string; note: string };
    layout: { tiers: number; boxes: MangaBox[] };
    references: (MangaReference & { available: boolean })[];
  }[];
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
