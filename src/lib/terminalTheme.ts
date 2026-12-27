import type { ITheme } from "@xterm/xterm";

// The terminal's colours, from the app's look: paper and dark text, or dark and
// light text. The sixteen colours programs pick by number are muted to match, and
// each is readable on its own background.

const ON_PAPER: ITheme = {
  black: "#2b2824",
  red: "#9c5252",
  green: "#5e7a3a",
  yellow: "#8a6a1f",
  blue: "#3f6a8a",
  magenta: "#7c5295",
  cyan: "#2f6f73",
  white: "#8a8580",
  brightBlack: "#6b665e",
  brightRed: "#b45f5f",
  brightGreen: "#6e7a3c",
  brightYellow: "#9d7a26",
  brightBlue: "#4a7aa0",
  brightMagenta: "#8e62a8",
  brightCyan: "#3a8085",
  brightWhite: "#555555",
};

const ON_DARK: ITheme = {
  black: "#3b3c40",
  red: "#e08f84",
  green: "#a9bd84",
  yellow: "#d9bc72",
  blue: "#8eabe1",
  magenta: "#c3a1dc",
  cyan: "#86c5c2",
  white: "#cbc7bd",
  brightBlack: "#96938b",
  brightRed: "#f0ada2",
  brightGreen: "#c3d6a0",
  brightYellow: "#ead28f",
  brightBlue: "#aec4ee",
  brightMagenta: "#d8bdec",
  brightCyan: "#a6dad7",
  brightWhite: "#f3f0e8",
};

/** The app is on a dark look (pictures colour the home screen only, so they do not count). */
export function terminalIsDark(): boolean {
  return "gcDark" in document.documentElement.dataset;
}

export function terminalTheme(): ITheme {
  const look = getComputedStyle(document.documentElement);
  const token = (name: string) => look.getPropertyValue(name).trim();
  return {
    ...(terminalIsDark() ? ON_DARK : ON_PAPER),
    // The page's own colour: the terminal is not a box on it.
    background: token("--cream"),
    foreground: token("--code-text"),
    cursor: token("--accent-strong"),
    cursorAccent: token("--cream"),
    selectionBackground: token("--accent-tint-strong"),
  };
}

/**
 * Tells programs which look they start on, for those that read it from the
 * environment: COLORFGBG (text;background, by colour number) is the common
 * way, and Goose has its own name for it.
 */
export function terminalLookEnv(): Record<string, string> {
  const dark = terminalIsDark();
  return { COLORFGBG: dark ? "15;0" : "0;15", GOOSE_CLI_THEME: dark ? "dark" : "light" };
}

/** "#f7f3eb" as terminals write a colour in an answer: "rgb:f7f7/f3f3/ebeb". */
function asAnswer(hex: string): string | null {
  const parts = /^#([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(hex);
  return parts && `rgb:${parts.slice(1).map((pair) => pair + pair).join("/")}`.toLowerCase();
}

/** Text as Windows key events (win32 input mode), one per character. */
function asKeyEvents(text: string): string {
  return Array.from(text, (character) => `\x1b[0;0;${character.charCodeAt(0)};1;0;1_`).join("");
}

/**
 * The report a program gets when it asked to hear about changes of look
 * (mode 2031): 1 dark, 2 light.
 *
 * Many programs then ask for the exact colours. Windows' own console keeps that
 * question to itself, so there (`keyEvents`: it takes key events) the answer is
 * sent along, in the one form it passes on.
 */
export function terminalLookReport(keyEvents: boolean): string {
  const report = `\x1b[?997;${terminalIsDark() ? 1 : 2}n`;
  const { foreground, background } = terminalTheme();
  const text = asAnswer(foreground ?? "");
  const paper = asAnswer(background ?? "");
  if (!keyEvents || !text || !paper) return report;
  return report + asKeyEvents(`\x1b]10;${text}\x1b\\\x1b]11;${paper}\x1b\\`);
}
