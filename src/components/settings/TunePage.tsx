import { useEffect, useRef, useState, type ReactNode } from "react";
import { invoke } from "@tauri-apps/api/core";
import { t } from "../../i18n";
import type { ModelStatus } from "../../types";
import { Btn, Card, Chip, Fine, Lead, LinkBtn, PageTitle, Problem, Row, Seg, gb, rawError } from "./ui";

// "Fine-tune": how one engine answers and runs, for people who want to set it
// themselves. Nobody has to open it: every setting starts on Automatic, which
// is what GreenCube decides for this PC, and one click goes back there. Each
// card shows its main setting and keeps the rest under "More".
// The other half is src-tauri/src/engine_tuning.rs.

type Cache = "f16" | "q8" | "q8_q4" | "q4";

/** Left out = automatic. */
interface Tuning {
  temperature?: number;
  top_k?: number;
  top_p?: number;
  min_p?: number;
  repeat_penalty?: number;
  presence_penalty?: number;
  seed?: number;
  window?: number;
  cache?: Cache;
  cache_in_memory?: boolean;
  flash_attention?: boolean;
  full_sliding_window?: boolean;
  gpu_layers?: number;
  threads?: number;
  reading_threads?: number;
  read_step?: number;
  helper?: boolean;
  helper_depth?: number;
  copying?: boolean;
}

interface TuningView {
  tuning: Tuning;
  paused: boolean;
  in_use: boolean;
  waiting: boolean;
  running: { window: number; cache: Cache } | null;
  automatic: Required<
    Pick<Tuning, "temperature" | "top_k" | "top_p" | "min_p" | "repeat_penalty" | "presence_penalty">
  >;
  threads: [number, number] | null;
  layers: [number, number] | null;
  limits: {
    window: number;
    layers: number | null;
    threads: number;
    graphics: boolean;
    shrunk_cache: boolean;
    helper: boolean;
    window_cost: [number, number] | null;
  };
}

/** The same number as ALL_LAYERS in engine_tuning.rs. */
const ALL_LAYERS = 999;
const EXACT = 0.2;
const CREATIVE = 1.1;
const WINDOWS = [4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024].map((k) => k * 1024);
const READ_STEPS = [64, 128, 256, 512, 1024, 2048];
const DEEPEST_GUESS = 32;

const whole = (n: number) => n.toLocaleString();
const twoPlaces = (n: number) => n.toFixed(2);

function cacheName(cache: Cache): string {
  return { f16: t("16-bit"), q8: t("8-bit"), q8_q4: t("8 and 4-bit"), q4: t("4-bit") }[cache];
}

export default function TunePage({ engine, onBack }: { engine: ModelStatus; onBack: () => void }) {
  const [view, setView] = useState<TuningView | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);
  const [more, setMore] = useState<Record<string, boolean>>({});
  // Only the answer to the newest change counts: sliders save in quick succession.
  const newest = useRef(0);

  function ask(command: string, args: Record<string, unknown> = {}): Promise<void> {
    const mine = ++newest.current;
    return invoke<TuningView>(command, { path: engine.path, ...args })
      .then((next) => {
        if (mine !== newest.current) return;
        setView(next);
        setProblem(null);
      })
      .catch((error) => {
        if (mine === newest.current) setProblem(rawError(error));
      });
  }

  useEffect(() => {
    void ask("get_engine_tuning");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [engine.path]);

  const heading = (
    <>
      <LinkBtn onClick={onBack}>{t("Back to Engine")}</LinkBtn>
      <div className="mt-2">
        <PageTitle>{t("Fine-tune")}</PageTitle>
      </div>
      <Lead>{t("Set how {engine} answers and runs. What you leave on Automatic, GreenCube picks for this PC.", { engine: engine.display_name })}</Lead>
    </>
  );

  if (!view) {
    return (
      <>
        {heading}
        {problem && <Problem detail={problem}>{t("Couldn't read this engine's settings.")}</Problem>}
      </>
    );
  }

  const { tuning, automatic, limits, running } = view;
  const changed = Object.keys(tuning).length;

  function save(next: Tuning) {
    const kept = Object.fromEntries(Object.entries(next).filter(([, value]) => value !== undefined)) as Tuning;
    setView((now) => now && { ...now, tuning: kept });
    void ask("set_engine_tuning", { tuning: kept });
  }
  const set = (change: Tuning) => save({ ...tuning, ...change });

  async function startNow() {
    setStarting(true);
    await ask("restart_tuned_engine");
    setStarting(false);
  }

  const style =
    tuning.temperature === undefined
      ? "auto"
      : tuning.temperature === EXACT
        ? "exact"
        : tuning.temperature === CREATIVE
          ? "creative"
          : null;

  const windows = WINDOWS.filter((size) => size < limits.window).concat(limits.window);
  const layerCount = limits.layers;
  const onCard = view.layers?.[0];

  function moreLink(card: string) {
    return (
      <div className="mt-3">
        <LinkBtn onClick={() => setMore((now) => ({ ...now, [card]: !now[card] }))}>
          {more[card] ? t("Less") : t("More")}
        </LinkBtn>
      </div>
    );
  }

  return (
    <>
      {heading}

      <Card>
        <div className="flex items-center justify-between gap-3.5">
          <div className="min-w-0">
            <div className="text-[14px] font-semibold text-ink">{t("Running now")}</div>
            <div className="mt-1.5 flex flex-wrap gap-y-1">
              {running && <Chip>{t("{count} tokens of chat", { count: whole(running.window) })}</Chip>}
              {running && <Chip>{t("{size} KV cache", { size: cacheName(running.cache) })}</Chip>}
              {view.layers && limits.graphics && (
                <Chip>{t("{count} of {total} layers on graphics", { count: view.layers[0], total: view.layers[1] })}</Chip>
              )}
              {view.threads && <Chip>{t("{count} threads", { count: view.threads[0] })}</Chip>}
              {!view.in_use && <Fine>{t("This engine isn't loaded. Its settings are used when it is.")}</Fine>}
              {view.in_use && !running && <Fine>{t("You'll see the numbers after its first answer.")}</Fine>}
            </div>
          </div>
          {changed > 0 && <Btn onClick={() => save({})}>{t("All to Automatic")}</Btn>}
        </div>
        {view.paused && (
          <Problem action={<Btn onClick={() => save(tuning)}>{t("Try them again")}</Btn>}>
            {t("GreenCube closed while starting with these settings, so this engine is on Automatic. Change what you like, or try them again.")}
          </Problem>
        )}
        {view.waiting && !view.paused && (
          <div className="mt-3 flex items-center justify-between gap-3.5 rounded-xl bg-[var(--surface-sunken)] px-3.5 py-2.5 text-[13px] text-ink">
            <span>{t("Saved. The engine restarts with your next message.")}</span>
            <Btn disabled={starting} onClick={() => void startNow()}>
              {starting ? t("Restarting…") : t("Restart now")}
            </Btn>
          </div>
        )}
        {problem && <Problem detail={problem}>{t("That didn't work. The engine keeps the settings it had.")}</Problem>}
      </Card>

      <Card>
        <Row label={t("Style")} sub={t("Exact stays with the likeliest words. Creative surprises more.")}>
          <Seg
            label={t("Style")}
            value={style}
            options={[
              { value: "auto", label: t("Automatic") },
              { value: "exact", label: t("Exact") },
              { value: "creative", label: t("Creative") },
            ]}
            onChange={(next) => set({ temperature: next === "auto" ? undefined : next === "exact" ? EXACT : CREATIVE })}
          />
        </Row>
        {more.answers && (
          <>
            <Slide
              label={t("Temperature")}
              sub={t("How freely it picks words. 0 always takes the likeliest one.")}
              value={tuning.temperature}
              automatic={automatic.temperature}
              steps={{ from: 0, to: 2, by: 0.05 }}
              show={twoPlaces}
              onChange={(temperature) => set({ temperature })}
            />
            <Slide
              label={t("Top K")}
              sub={t("Choose only among this many words. 0 is no limit.")}
              value={tuning.top_k}
              automatic={automatic.top_k}
              steps={{ from: 0, to: 200, by: 1 }}
              show={whole}
              onChange={(top_k) => set({ top_k })}
            />
            <Slide
              label={t("Top P")}
              sub={t("Choose only among words that together are this likely.")}
              value={tuning.top_p}
              automatic={automatic.top_p}
              steps={{ from: 0.05, to: 1, by: 0.01 }}
              show={twoPlaces}
              onChange={(top_p) => set({ top_p })}
            />
            <Slide
              label={t("Min P")}
              sub={t("Leave out words this much less likely than the best one.")}
              value={tuning.min_p}
              automatic={automatic.min_p}
              steps={{ from: 0, to: 0.5, by: 0.01 }}
              show={twoPlaces}
              onChange={(min_p) => set({ min_p })}
            />
            <Slide
              label={t("Repeat penalty")}
              sub={t("Makes words it just used less likely. 1 is off.")}
              value={tuning.repeat_penalty}
              automatic={automatic.repeat_penalty}
              steps={{ from: 1, to: 1.5, by: 0.01 }}
              show={twoPlaces}
              onChange={(repeat_penalty) => set({ repeat_penalty })}
            />
            <Slide
              label={t("Presence penalty")}
              sub={t("Pushes it towards new words. 0 is off.")}
              value={tuning.presence_penalty}
              automatic={automatic.presence_penalty}
              steps={{ from: 0, to: 2, by: 0.05 }}
              show={twoPlaces}
              onChange={(presence_penalty) => set({ presence_penalty })}
            />
            <SeedRow value={tuning.seed} onChange={(seed) => set({ seed })} />
          </>
        )}
        {moreLink("answers")}
      </Card>

      <Card>
        <Slide
          label={t("Context length")}
          sub={t("How much of a chat or document it keeps in mind. Longer takes more memory.")}
          value={tuning.window}
          automatic={tuning.window === undefined ? running?.window : undefined}
          steps={windows}
          show={(size) => t("{count} tokens", { count: whole(size) })}
          note={(size) => <WindowCost size={size} cost={limits.window_cost} />}
          onChange={(window) => set({ window })}
        />
        <Row
          label={t("KV cache")}
          sub={
            limits.shrunk_cache
              ? t("How exactly it remembers the chat. Smaller fits longer chats and can cost some quality.")
              : t("How exactly it remembers the chat. This engine only runs safely with 16-bit here.")
          }
          below={
            limits.shrunk_cache && (
              <div className="mt-2.5">
                <Seg
                  label={t("KV cache")}
                  value={tuning.cache ?? "auto"}
                  options={[
                    { value: "auto", label: t("Automatic") },
                    ...(["f16", "q8", "q8_q4", "q4"] as const).map((cache) => ({ value: cache, label: cacheName(cache) })),
                  ]}
                  onChange={(next) => set({ cache: next === "auto" ? undefined : (next as Cache) })}
                />
              </div>
            )
          }
        />
        {more.memory && (
          <>
            {limits.graphics && (
              <Choice
                label={t("Where the KV cache lives")}
                sub={t("In the PC's memory it leaves the graphics card to the engine, and is usually slower.")}
                value={tuning.cache_in_memory}
                options={[[true, t("PC memory")]]}
                onChange={(cache_in_memory) => set({ cache_in_memory })}
              />
            )}
            <Choice
              label={t("Flash attention")}
              sub={t("A faster way to read that some graphics chips handle badly. Off means a 16-bit KV cache.")}
              value={tuning.flash_attention}
              options={[[true, t("On")], [false, t("Off")]]}
              onChange={(flash_attention) =>
                // A shrunk cache needs it, so turning it off lets that choice go.
                set(flash_attention === false && tuning.cache !== "f16" ? { flash_attention, cache: undefined } : { flash_attention })
              }
            />
            <Choice
              label={t("Full sliding window")}
              sub={t("Keeps everything for layers that only look back a little. Takes more memory.")}
              value={tuning.full_sliding_window}
              options={[[true, t("On")]]}
              onChange={(full_sliding_window) => set({ full_sliding_window })}
            />
          </>
        )}
        {moreLink("memory")}
      </Card>

      <Card>
        {limits.graphics && layerCount !== null && (
          <Slide
            label={t("Layers on graphics")}
            sub={t("How much of the engine the graphics chip does. 0 leaves it all to the processor.")}
            value={tuning.gpu_layers === undefined ? undefined : Math.min(tuning.gpu_layers, layerCount)}
            automatic={tuning.gpu_layers === undefined ? onCard : undefined}
            steps={{ from: 0, to: layerCount, by: 1 }}
            show={(count) => (count >= layerCount ? t("All {total}", { total: layerCount }) : t("{count} of {total}", { count, total: layerCount }))}
            onChange={(count) => set({ gpu_layers: count !== undefined && count >= layerCount ? ALL_LAYERS : count })}
          />
        )}
        <Slide
          label={t("Threads for writing")}
          sub={t("Processor threads that write the answer. More isn't always faster.")}
          value={tuning.threads}
          automatic={tuning.threads === undefined ? view.threads?.[0] : undefined}
          steps={{ from: 1, to: limits.threads, by: 1 }}
          show={whole}
          onChange={(threads) => set({ threads })}
        />
        {more.speed && (
          <>
            <Slide
              label={t("Threads for reading")}
              sub={t("Processor threads that read your message and files.")}
              value={tuning.reading_threads}
              automatic={tuning.reading_threads === undefined ? view.threads?.[1] : undefined}
              steps={{ from: 1, to: limits.threads, by: 1 }}
              show={whole}
              onChange={(reading_threads) => set({ reading_threads })}
            />
            <Slide
              label={t("Batch size")}
              sub={t("Tokens read in one go. Bigger can read faster, takes more memory, and Stop reacts later.")}
              value={tuning.read_step}
              automatic={512}
              steps={READ_STEPS}
              show={whole}
              onChange={(read_step) => set({ read_step })}
            />
            {limits.helper && (
              <Choice
                label={t("Helper engine")}
                sub={t("A small engine guesses the next words and this one checks them. Same answers, usually faster.")}
                value={tuning.helper}
                options={[[false, t("Off")]]}
                onChange={(helper) => set({ helper })}
              />
            )}
            {limits.helper && tuning.helper !== false && (
              <Slide
                label={t("Longest guess")}
                sub={t("The most words the helper may guess at once.")}
                value={tuning.helper_depth}
                automatic={DEEPEST_GUESS}
                steps={{ from: 1, to: DEEPEST_GUESS, by: 1 }}
                show={whole}
                onChange={(helper_depth) => set({ helper_depth })}
              />
            )}
            <Choice
              label={t("Copy from the chat")}
              sub={t("Guesses ahead from text already in the chat. Helps when it edits or repeats something.")}
              value={tuning.copying}
              options={[[true, t("On")], [false, t("Off")]]}
              onChange={(copying) => set({ copying })}
            />
          </>
        )}
        {moreLink("speed")}
      </Card>
    </>
  );
}

function WindowCost({ size, cost }: { size: number; cost: [number, number] | null }) {
  if (!cost) return null;
  const [perToken, free] = cost;
  return (
    <Fine className="mt-1">
      {t("About {size} of memory. {free} is free now.", { size: gb(size * perToken), free: gb(free) })}{" "}
      {size * perToken > free && t("It will stop at what fits.")}
    </Fine>
  );
}

/** On or off, or left to GreenCube. */
function Choice({
  label,
  sub,
  value,
  options,
  onChange,
}: {
  label: string;
  sub: string;
  value: boolean | undefined;
  options: [boolean, string][];
  onChange: (value: boolean | undefined) => void;
}) {
  return (
    <Row label={label} sub={sub}>
      <Seg
        label={label}
        value={value === undefined ? "auto" : String(value)}
        options={[{ value: "auto", label: t("Automatic") }, ...options.map(([is, name]) => ({ value: String(is), label: name }))]}
        onChange={(next) => onChange(next === "auto" ? undefined : next === "true")}
      />
    </Row>
  );
}

type Steps = { from: number; to: number; by: number } | number[];

/** A number. On Automatic it is one quiet button; the slider only shows once
 *  somebody wants to move it, and nothing is saved until it is let go. */
function Slide({
  label,
  sub,
  value,
  automatic,
  steps,
  show,
  note,
  onChange,
}: {
  label: string;
  sub: string;
  value: number | undefined;
  /** What Automatic is now, when it is known. */
  automatic: number | undefined;
  steps: Steps;
  show: (value: number) => string;
  note?: (value: number) => ReactNode;
  onChange: (value: number | undefined) => void;
}) {
  const [open, setOpen] = useState(false);
  const [moving, setMoving] = useState<number | null>(null);
  const list = Array.isArray(steps) ? steps : null;
  const first = Array.isArray(steps) ? steps[0] : steps.from;
  const now = moving ?? value ?? automatic ?? first;
  // A list is moved through by its places, so 4,096 to 8,192 is as far as 64K to 96K.
  const place = list ? Math.max(0, list.findIndex((step) => step >= now)) : now;
  const range = Array.isArray(steps) ? { min: 0, max: steps.length - 1, step: 1 } : { min: steps.from, max: steps.to, step: steps.by };
  const at = (raw: number) => (list ? list[raw] : Number(raw.toFixed(2)));

  function letGo() {
    if (moving !== null && moving !== value) onChange(moving);
    setMoving(null);
  }

  const shown = value !== undefined || open;
  return (
    <Row
      label={label}
      sub={sub}
      below={
        shown && (
          <div className="mt-2">
            <input
              type="range"
              aria-label={label}
              aria-valuetext={show(now)}
              {...range}
              value={place}
              onChange={(event) => setMoving(at(Number(event.target.value)))}
              onPointerUp={letGo}
              onKeyUp={letGo}
              onBlur={letGo}
              className="block w-full cursor-pointer"
              style={{ accentColor: "var(--accent)" }}
            />
            {note?.(now)}
          </div>
        )
      }
    >
      {shown ? (
        <>
          <span className="whitespace-nowrap text-[13px] tabular-nums text-ink">{show(now)}</span>
          <LinkBtn
            onClick={() => {
              setOpen(false);
              setMoving(null);
              if (value !== undefined) onChange(undefined);
            }}
          >
            {t("Automatic")}
          </LinkBtn>
        </>
      ) : (
        <Btn onClick={() => setOpen(true)}>
          {automatic === undefined ? t("Automatic") : t("Automatic: {value}", { value: show(automatic) })}
        </Btn>
      )}
    </Row>
  );
}

function SeedRow({ value, onChange }: { value: number | undefined; onChange: (value: number | undefined) => void }) {
  const [typed, setTyped] = useState(value === undefined ? "" : String(value));
  useEffect(() => setTyped(value === undefined ? "" : String(value)), [value]);

  function keep() {
    const seed = typed.trim() === "" ? undefined : Math.min(Number(typed), 4_294_967_295);
    if (seed !== value) onChange(seed);
  }

  return (
    <Row label={t("Seed")} sub={t("The same number and the same question give the same answer. Empty is a new one each time.")}>
      <input
        aria-label={t("Seed")}
        inputMode="numeric"
        value={typed}
        placeholder={t("Automatic")}
        onChange={(event) => setTyped(event.target.value.replace(/\D/g, ""))}
        onBlur={keep}
        onKeyDown={(event) => {
          if (event.key === "Enter") keep();
        }}
        className="w-[120px] rounded-[10px] border border-[var(--border)] bg-[var(--surface-card)] px-3 py-2 text-right text-[13px] text-ink outline-none focus:border-[var(--border-selected)]"
      />
    </Row>
  );
}
