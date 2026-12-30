export type ThemeId =
  | "midnight-amethyst"
  | "midnight-nitro"
  | "crimson-forest"
  | "amber-royale"
  | "velvet-gold";

export interface ThemeDefinition {
  id: ThemeId;
  name: string;
  shortName: string;
  description: string;
  swatches: [string, string, string];
  vars: {
    background: string;
    backgroundSecondary: string;
    surface: string;
    surfaceElevated: string;
    surfaceGlass: string;
    primary: string;
    primaryHover: string;
    accent: string;
    foreground: string;
    mutedForeground: string;
    border: string;
    glassHighlight: string;
    glow: string;
    chartPrimary: string;
    chartSecondary: string;
    chartGrid: string;
    cursorPrimary: string;
    cursorSecondary: string;
    shardColor: string;
    shardAccent: string;
    scrollbarThumb: string;
    scrollbarTrack: string;
    success: string;
    warning: string;
    danger: string;
  };
}

export const DEFAULT_THEME_ID: ThemeId = "midnight-amethyst";
export const THEME_STORAGE_KEY = "shopsmart-theme-id";

export const THEMES: ThemeDefinition[] = [
  {
    id: "midnight-amethyst",
    name: "Midnight Amethyst",
    shortName: "Amethyst",
    description: "Deep dark obsidian-violet with lavender illumination",
    swatches: ["#0D0B14", "#352E46", "#9280FF"],
    vars: {
      background: "#0D0B14",
      backgroundSecondary: "#14101F",
      surface: "#1E1829",
      surfaceElevated: "#352E46",
      surfaceGlass: "rgba(30, 24, 41, 0.72)",
      primary: "#9280FF",
      primaryHover: "#A596FF",
      accent: "#B8AFCC",
      foreground: "#F4F2FA",
      mutedForeground: "#9F96B5",
      border: "rgba(184, 175, 204, 0.16)",
      glassHighlight: "rgba(244, 242, 250, 0.14)",
      glow: "rgba(146, 128, 255, 0.28)",
      chartPrimary: "#9280FF",
      chartSecondary: "#B8AFCC",
      chartGrid: "rgba(184, 175, 204, 0.10)",
      cursorPrimary: "#9280FF",
      cursorSecondary: "#B8AFCC",
      shardColor: "#352E46",
      shardAccent: "#9280FF",
      scrollbarThumb: "rgba(107, 95, 132, 0.55)",
      scrollbarTrack: "rgba(13, 11, 20, 0.45)",
      success: "#34D399",
      warning: "#FBBF24",
      danger: "#F87171",
    },
  },
  {
    id: "midnight-nitro",
    name: "Midnight Nitro",
    shortName: "Nitro",
    description: "Midnight black and deep sapphire with controlled lime accents",
    swatches: ["#0B0B0C", "#093E78", "#C5F231"],
    vars: {
      background: "#0B0B0C",
      backgroundSecondary: "#0A1420",
      surface: "#101824",
      surfaceElevated: "#142A44",
      surfaceGlass: "rgba(16, 24, 36, 0.74)",
      primary: "#C5F231",
      primaryHover: "#D3F75B",
      accent: "#093E78",
      foreground: "#F2F6FA",
      mutedForeground: "#8EA4BD",
      border: "rgba(197, 242, 49, 0.15)",
      glassHighlight: "rgba(255, 255, 255, 0.12)",
      glow: "rgba(197, 242, 49, 0.22)",
      chartPrimary: "#C5F231",
      chartSecondary: "#3B82F6",
      chartGrid: "rgba(142, 164, 189, 0.11)",
      cursorPrimary: "#C5F231",
      cursorSecondary: "#1D70C9",
      shardColor: "#093E78",
      shardAccent: "#C5F231",
      scrollbarThumb: "rgba(9, 62, 120, 0.75)",
      scrollbarTrack: "rgba(11, 11, 12, 0.5)",
      success: "#4ADE80",
      warning: "#FACC15",
      danger: "#FB7185",
    },
  },
  {
    id: "crimson-forest",
    name: "Crimson Forest",
    shortName: "Crimson",
    description: "Dark charcoal forest atmosphere with refined crimson highlights",
    swatches: ["#06110C", "#171717", "#A31C1B"],
    vars: {
      background: "#06110C",
      backgroundSecondary: "#0D1512",
      surface: "#141816",
      surfaceElevated: "#1E2220",
      surfaceGlass: "rgba(20, 24, 22, 0.76)",
      primary: "#C72B2A",
      primaryHover: "#DD3C3B",
      accent: "#A31C1B",
      foreground: "#F2F4F3",
      mutedForeground: "#9AA5A0",
      border: "rgba(163, 28, 27, 0.24)",
      glassHighlight: "rgba(242, 244, 243, 0.11)",
      glow: "rgba(163, 28, 27, 0.30)",
      chartPrimary: "#D93B3A",
      chartSecondary: "#4D8B73",
      chartGrid: "rgba(154, 165, 160, 0.10)",
      cursorPrimary: "#D93B3A",
      cursorSecondary: "#2F6851",
      shardColor: "#192620",
      shardAccent: "#A31C1B",
      scrollbarThumb: "rgba(163, 28, 27, 0.52)",
      scrollbarTrack: "rgba(6, 17, 12, 0.5)",
      success: "#34D399",
      warning: "#F59E0B",
      danger: "#F87171",
    },
  },
  {
    id: "amber-royale",
    name: "Amber Royale",
    shortName: "Amber",
    description: "Deep dark mocha with champagne gold and burnt amber illumination",
    swatches: ["#1B140E", "#5B4632", "#F4D9A0"],
    vars: {
      background: "#120D09",
      backgroundSecondary: "#1C140E",
      surface: "#231911",
      surfaceElevated: "#38291D",
      surfaceGlass: "rgba(35, 25, 17, 0.76)",
      primary: "#C8792C",
      primaryHover: "#DA8E42",
      accent: "#F4D9A0",
      foreground: "#FBF5E9",
      mutedForeground: "#B9A489",
      border: "rgba(244, 217, 160, 0.17)",
      glassHighlight: "rgba(244, 217, 160, 0.15)",
      glow: "rgba(200, 121, 44, 0.28)",
      chartPrimary: "#F4D9A0",
      chartSecondary: "#C8792C",
      chartGrid: "rgba(244, 217, 160, 0.10)",
      cursorPrimary: "#F4D9A0",
      cursorSecondary: "#C8792C",
      shardColor: "#5B4632",
      shardAccent: "#F4D9A0",
      scrollbarThumb: "rgba(200, 121, 44, 0.52)",
      scrollbarTrack: "rgba(18, 13, 9, 0.5)",
      success: "#4ADE80",
      warning: "#F4D9A0",
      danger: "#F87171",
    },
  },
  {
    id: "velvet-gold",
    name: "Velvet Gold",
    shortName: "Velvet",
    description: "Luxurious charcoal-plum paired with warm metallic gold",
    swatches: ["#2C2830", "#6B587C", "#F3BF4C"],
    vars: {
      background: "#141117",
      backgroundSecondary: "#1F1B24",
      surface: "#26212C",
      surfaceElevated: "#393044",
      surfaceGlass: "rgba(38, 33, 44, 0.75)",
      primary: "#F3BF4C",
      primaryHover: "#F7CE70",
      accent: "#6B587C",
      foreground: "#F7F4FA",
      mutedForeground: "#ABA0B5",
      border: "rgba(243, 191, 76, 0.18)",
      glassHighlight: "rgba(243, 191, 76, 0.14)",
      glow: "rgba(243, 191, 76, 0.24)",
      chartPrimary: "#F3BF4C",
      chartSecondary: "#9E84B5",
      chartGrid: "rgba(171, 160, 181, 0.11)",
      cursorPrimary: "#F3BF4C",
      cursorSecondary: "#8B71A3",
      shardColor: "#6B587C",
      shardAccent: "#F3BF4C",
      scrollbarThumb: "rgba(107, 88, 124, 0.65)",
      scrollbarTrack: "rgba(20, 17, 23, 0.5)",
      success: "#34D399",
      warning: "#F3BF4C",
      danger: "#FB7185",
    },
  },
];

export function getThemeById(id: string | null | undefined): ThemeDefinition {
  return THEMES.find((t) => t.id === id) || THEMES[0];
}
