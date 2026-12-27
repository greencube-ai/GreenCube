import { useEffect, useRef } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { Terminal as XTerm } from "@xterm/xterm";
import { FitAddon } from "@xterm/addon-fit";
import "@xterm/xterm/css/xterm.css";
import { terminalLookEnv, terminalLookReport, terminalTheme } from "../../lib/terminalTheme";
import { THEME_EVENT } from "../../themes/themes";

// A real shell in the project folder, like VS Code's terminal. The shell keeps
// running while the panel is hidden (a dev server started here survives a
// closed panel), and ends when the project changes or GreenCube quits.

interface TerminalOutputEvent {
  id: string;
  data: string;
}

export default function ProjectTerminal({
  folder,
  visible,
  env,
  run,
}: {
  folder: string;
  visible: boolean;
  /** Settings for the shell, such as a coding agent's server address. */
  env?: Record<string, string>;
  /** Lines typed in when the shell first starts (not when it is restarted). */
  run?: string[];
}) {
  const hostRef = useRef<HTMLDivElement>(null);
  // Read when the shell starts; a new agent or folder remounts this panel.
  const envRef = useRef(env);
  const runRef = useRef(run);
  const termRef = useRef<XTerm | null>(null);
  const fitRef = useRef<FitAddon | null>(null);
  const idRef = useRef<string | null>(null);

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    let disposed = false;
    let exited = false;
    const term = new XTerm({
      theme: terminalTheme(),
      // An agent's own pale (or dark) text is moved just far enough to be read on our background.
      minimumContrastRatio: 4.5,
      fontFamily: 'ui-monospace, "JetBrains Mono", "Cascadia Mono", Consolas, monospace',
      fontSize: 12.5,
      lineHeight: 1.25,
      cursorBlink: true,
      scrollback: 5_000,
      allowProposedApi: false,
    });
    const fit = new FitAddon();
    term.loadAddon(fit);
    term.open(host);
    termRef.current = term;
    fitRef.current = fit;
    try {
      fit.fit();
    } catch {
      // Hidden hosts have no size yet; the resize observer fits it later.
    }

    let firstStart = true;
    const start = () => {
      exited = false;
      early = [];
      starting = true;
      const run = firstStart ? runRef.current : undefined;
      firstStart = false;
      invoke<string>("terminal_start", { folder, cols: term.cols, rows: term.rows, env: { ...terminalLookEnv(), ...envRef.current }, run })
        .then((id) => {
          if (disposed) {
            void invoke("terminal_close", { id });
            return;
          }
          idRef.current = id;
          for (const output of early) if (output.id === id) term.write(output.data);
        })
        .catch((error) => term.writeln(`\r\n${String(error).replace(/^Error:\s*/, "")}`))
        .finally(() => {
          starting = false;
          early = [];
        });
    };

    // The shell can speak before its id has come back; that is kept and written then.
    let starting = false;
    let early: TerminalOutputEvent[] = [];
    const unlistenOutput = listen<TerminalOutputEvent>("terminal-output", (event) => {
      if (event.payload.id === idRef.current) term.write(event.payload.data);
      else if (starting) early.push(event.payload);
    });
    const unlistenExit = listen<{ id: string }>("terminal-exit", (event) => {
      if (event.payload.id !== idRef.current) return;
      idRef.current = null;
      exited = true;
      wantsLook = false;
      ownColours.clear();
      term.options.theme = terminalTheme();
      term.writeln("\r\n\x1b[90mThe shell ended. Press Enter to start a new one.\x1b[0m");
    });

    // The app's look can change while a program runs: the terminal changes at once,
    // and a program that asked to hear about it (mode 2031) is told.
    const send = (data: string) => {
      const id = idRef.current;
      if (id) void invoke("terminal_write", { id, data }).catch(() => {});
    };
    const tellLook = () => {
      const id = idRef.current;
      if (!id) return;
      invoke<boolean>("terminal_tell", { id, data: terminalLookReport(keyEvents) })
        .then((told) => {
          if (!told) wantsLook = false; // the program that asked is gone
        })
        .catch(() => {});
    };
    let wantsLook = false;
    let keyEvents = false; // Windows' console asks for key events (mode 9001) when it takes them
    const asked = (on: boolean) => (params: (number | number[])[]) => {
      if (params.includes(9001)) keyEvents = on;
      if (params.includes(2031)) {
        wantsLook = on;
        if (on && keyEvents) tellLook();
      }
      return false; // xterm handles the rest of the request
    };
    term.parser.registerCsiHandler({ prefix: "?", final: "h" }, asked(true));
    term.parser.registerCsiHandler({ prefix: "?", final: "l" }, asked(false));
    term.parser.registerCsiHandler({ prefix: "?", final: "n" }, (params) => {
      if (params[0] !== 996) return false;
      tellLook();
      return true;
    });
    // A program may set the text and background colour itself (10 and 11) and draw
    // for those. They stay through a change of look, until it takes them back (110, 111).
    const ownColours = new Map<number, string>();
    for (const code of [10, 11]) {
      term.parser.registerOscHandler(code, (data) => {
        if (!data.startsWith("?")) ownColours.set(code, data);
        return false;
      });
      term.parser.registerOscHandler(100 + code, () => {
        ownColours.delete(code);
        return false;
      });
    }
    const onLook = () => {
      term.options.theme = terminalTheme();
      for (const [code, colour] of ownColours) term.write(`\x1b]${code};${colour}\x1b\\`);
      if (wantsLook) tellLook();
    };
    window.addEventListener(THEME_EVENT, onLook);

    const input = term.onData((data) => {
      if (exited) {
        if (data === "\r") {
          term.clear();
          start();
        }
        return;
      }
      send(data);
    });

    const observer = new ResizeObserver(() => {
      if (!host.offsetParent) return;
      try {
        fit.fit();
      } catch {
        return;
      }
      const id = idRef.current;
      if (id) void invoke("terminal_resize", { id, cols: term.cols, rows: term.rows }).catch(() => {});
    });
    observer.observe(host);

    start();

    return () => {
      disposed = true;
      observer.disconnect();
      window.removeEventListener(THEME_EVENT, onLook);
      input.dispose();
      void unlistenOutput.then((stop) => stop());
      void unlistenExit.then((stop) => stop());
      const id = idRef.current;
      idRef.current = null;
      if (id) void invoke("terminal_close", { id });
      term.dispose();
      termRef.current = null;
      fitRef.current = null;
    };
  }, [folder]);

  // Coming back into view: fit to the panel and take the keyboard.
  useEffect(() => {
    if (!visible) return;
    const frame = requestAnimationFrame(() => {
      try {
        fitRef.current?.fit();
      } catch {
        // not laid out yet
      }
      termRef.current?.focus();
    });
    return () => cancelAnimationFrame(frame);
  }, [visible]);

  return <div ref={hostRef} className="h-full w-full px-3 pt-2" />;
}
