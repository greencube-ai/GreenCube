// What changed in this version, in the words someone who uses GreenCube would
// use. Shown once after an update (see WhatsNewCard) — never on a fresh
// install, where it would be a list of changes to an app they have never seen.
//
// Keep it SHORT and about them: what they can do now that they could not do
// before, or what stopped being annoying. No internal names, no commit talk.
// If a version changes nothing worth their attention, leave the list empty and
// nothing is shown.

import { msg } from "./i18n";
import type { Highlight } from "./components/update/Highlights";

export interface WhatsNewEntry {
  version: string;
  headline: string;
  items: string[];
  /** Up to three, shown with drawings (and "Try it" when there is a prompt).
   *  ONLY measured things: a speed or quality line needs GreenCube's own
   *  before/after number. Each text goes through msg() so it is translated. */
  highlights?: Highlight[];
}

export const WHATS_NEW: WhatsNewEntry = {
  version: "0.1.59",
  headline: msg("Faster replies, faster code edits, and instant coding-agent restarts"),
  items: [
    msg("**Faster replies on GPUs and laptops.** Code edits, structured output, and long chats run significantly faster across 4 GB to 48 GB graphics cards and CPU laptops."),
    msg("**Big models fly on 8–16 GB cards.** Larger models like Gemma 4 26B and Qwen 4 35B load smarter and answer faster without running out of graphics memory."),
    msg("**Instant coding-agent restarts.** GreenCube saves the agent's setup in the background so reopening a coding session starts in seconds instead of re-reading everything."),
    msg("**Smarter model pick on 8 GB GPUs.** PCs with 8 GB graphics cards now automatically choose the stronger 12B model instead of holding back."),
    msg("**Better Linux keyring and exact math.** Saved credentials use the system keyring on Linux, and typed price lists add up cleanly without rounding mistakes."),
  ],
};

/// Earlier versions' headlines, newest first: someone who skipped versions
/// (0.1.43 straight to 0.1.46) is told what else changed since they last
/// updated, one line each. Move WHATS_NEW here when writing the next one.
export const EARLIER: { version: string; headline: string }[] = [
  { version: "0.1.58", headline: msg("Eight coding agents, and every model set your way") },
  { version: "0.1.57", headline: msg("Tables in the chat, and an email card for every email") },
  { version: "0.1.56", headline: msg("Faster on NVIDIA cards, and more models to choose from") },
  { version: "0.1.55", headline: msg("Talk to it, code with it, and sign in with any email") },
  { version: "0.1.54", headline: msg("Up to 2x faster replies, smarter models, and bring your own") },
  { version: "0.1.53", headline: msg("Easier to ask, however you type it") },
  { version: "0.1.52", headline: msg("Your email, WhatsApp and files, handled on your PC") },
  { version: "0.1.50", headline: msg("Cards that change the way you ask") },
  { version: "0.1.49", headline: msg("Drawings that teach, and files read to the end") },
  { version: "0.1.48", headline: msg("Websites in about a minute, and real drawings") },
  { version: "0.1.47", headline: msg("Meet the turtle, and flashcards worth studying") },
  { version: "0.1.46", headline: msg("Online answers that read the whole page") },
  { version: "0.1.45", headline: msg("Online answers you can trust, and pictures that just work") },
  { version: "0.1.44", headline: msg("Slides that look great, and answers from your files") },
  { version: "0.1.43", headline: msg("Easier to read, and it knows more") },
  { version: "0.1.42", headline: msg("Better answers, in your language") },
];

/// Whether version `a` is older than `b` ("0.1.43" < "0.1.45").
export function olderVersion(a: string, b: string): boolean {
  const parts = (v: string) => v.split(".").map((n) => parseInt(n, 10) || 0);
  const [x, y] = [parts(a), parts(b)];
  for (let i = 0; i < Math.max(x.length, y.length); i++) {
    if ((x[i] ?? 0) !== (y[i] ?? 0)) return (x[i] ?? 0) < (y[i] ?? 0);
  }
  return false;
}
