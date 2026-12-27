// The app's turtle with something in its hands for each coding agent: a small
// play on the agent's name, so no other maker's logo is used. In the dark the
// ink of the outer group turns light, as in the other turtle drawings.
const INK = "#3A3936", SKIN = "#AFCB7C", PAPER = "#FFFDF7", SUN = "#FAE289", ORANGE = "#FA9F75", BLUE = "#8EABE1", WOOD = "#C99A62";
const arm = (angle: number) => <ellipse cx="97" cy="67" rx="11" ry="6.3" fill={SKIN} transform={`rotate(${angle} 88 67)`} />;
const heart = (x: number, y: number, fill: string, s = 1) => <path transform={`translate(${x} ${y}) scale(${s})`} d="M0,11 C-15,1 -11,-11 -4,-9 C-1,-8 0,-5 0,-4 C0,-5 1,-8 4,-9 C11,-11 15,1 0,11 Z" fill={fill} />;

export default function AgentTurtle({ id, width = 130 }: { id: string; width?: number }) {
  let behind = null, front = null, hat = null, a = 34;
  if (id === "opencode") { a = 14; front = <>
    <path d="M98,100 L142,100 L137,93 L102,93 Z" fill="#C9C4B9" /><path d="M102,93 L137,93 L144,56 L109,56 Z" fill={INK} />
    <path d="M115,65 l6,5 l-7,5 M124,77 h9" fill="none" stroke={SUN} strokeWidth="2.6" strokeLinecap="round" /></>; }
  if (id === "crush") { a = -22; behind = <>
    <path d="M106,62 Q108,34 114,16 M106,62 Q124,48 135,27 M106,62 Q106,20 122,-8" fill="none" strokeWidth="1.5" />
    {heart(122, -18, BLUE, 1.05)}{heart(114, 6, ORANGE, 1.1)}{heart(135, 16, SUN, 1.05)}</>; }
  if (id === "pi") { a = -6; front = <>
    <path d="M104,34 q-4,-6 0,-11 M117,32 q-4,-6 0,-11 M130,34 q-4,-6 0,-11" fill="none" strokeWidth="1.8" strokeLinecap="round" />
    <path d="M94,60 Q96,40 117,40 Q138,40 140,60 Z" fill={WOOD} />
    <path d="M110,49 h14 M114,49 v8 M120.5,49 v6 q0,2 2.5,1.6" fill="none" strokeWidth="2.2" strokeLinecap="round" />
    <path d="M91,60 h52 l-6,13 h-40 Z" fill={BLUE} /></>; }
  if (id === "claude") { a = -26; hat = <><path d="M57,19 q23,-19 46,0 q-23,5 -46,0 z" fill={BLUE} /><path d="M80,8 l1,-4" strokeWidth="2.2" strokeLinecap="round" /></>; behind = <>
    <path d="M122,60 L112,102 M136,60 L146,102" strokeWidth="2.6" strokeLinecap="round" stroke={WOOD} /><rect x="111" y="22" width="37" height="42" rx="2" fill={PAPER} />
    <path d="M114,56 q8,-13 15,-4 q6,-10 16,1 v8 h-31 z" fill={SKIN} strokeWidth="1.4" /><circle cx="137" cy="33" r="4.5" fill={ORANGE} strokeWidth="1.4" /></>; front = <g transform="translate(102 61) rotate(-34)" strokeWidth="1.7"><rect x="-6" y="-2" width="20" height="4" rx="2" fill={WOOD} /><path d="M14,-3 q8,-1 12,3 q-4,4 -12,3 z" fill={ORANGE} /></g>; }
  if (id === "codex") { a = 14; front = <>
    <path d="M98,58 Q108,53 119,60 L119,88 Q108,81 98,86 Z" fill={PAPER} /><path d="M119,60 Q130,53 140,58 L140,86 Q130,81 119,88 Z" fill={PAPER} />
    <path d="M103,65 q6,-2 11,1 M103,72 q6,-2 11,1 M124,66 q6,-3 11,-1 M124,73 q6,-3 11,-1" fill="none" strokeWidth="1.5" strokeLinecap="round" />
    <path d="M129,56 v13 l3,-3 l3,3 v-12" fill={ORANGE} strokeWidth="1.5" /></>; }
  if (id === "goose") { behind = <>
    <path d="M118,94 v7 h5 M128,94 v7 h5" fill="none" stroke={ORANGE} strokeWidth="2.6" strokeLinecap="round" />
    <path d="M106,80 Q100,72 104,68 Q112,76 124,72 L125,48 Q125,38 134,38 Q143,39 142,48 Q140,54 137,56 Q141,74 138,84 Q133,96 119,95 Q108,94 106,80 Z" fill={PAPER} strokeLinejoin="round" />
    <path d="M142,44 l11,4 l-11,4 z" fill={ORANGE} strokeWidth="1.8" strokeLinejoin="round" /><path d="M112,80 q9,8 17,-1" fill="none" strokeWidth="1.8" strokeLinecap="round" /><circle cx="136" cy="45" r="1.4" fill={INK} /></>; }
  if (id === "qwen") { a = -16; front = <><path d="M104,68 L114,52" strokeWidth="8.5" strokeLinecap="round" /><path d="M104,68 L114,52" stroke={WOOD} strokeWidth="4.5" strokeLinecap="round" />
    <circle cx="122" cy="38" r="17" fill="#DCE7F8" strokeWidth="2.6" /><path d="M112,36 q3,-8 10,-9" fill="none" stroke="#fff" strokeWidth="3" strokeLinecap="round" /></>; }
  if (id === "kilo") { a = -4; front = <>
    <path d="M113,71 V64 Q113,56 121,56 Q129,56 129,64 V71" fill="none" strokeWidth="7.5" /><path d="M113,71 V64 Q113,56 121,56 Q129,56 129,64 V71" fill="none" stroke={BLUE} strokeWidth="3.4" />
    <path d="M106,71 H136 L144,101 H98 Z" fill={BLUE} strokeLinejoin="round" />
    <path d="M113,79 v14 M120,83 l-6,5 l6,5 M131,84 q-6,-2 -6,3 q0,5 6,2 v-5 v9 q-1,3 -6,2" fill="none" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" /></>; }
  if (id === "other") { a = -26; front = <>
    <path d="M106,56 Q116,58 110,74 Q104,98 128,92 Q146,88 148,104" fill="none" strokeWidth="2.8" strokeLinecap="round" />
    <g transform="translate(107 50) rotate(24)"><rect x="-9" y="-13" width="18" height="17" rx="4" fill={SUN} /><path d="M-4.5,-13 v-8 M4.5,-13 v-8" strokeWidth="3" strokeLinecap="round" /></g></>; }
  return (
    <svg width={width} viewBox="8 -34 148 140" aria-hidden="true" style={{ overflow: "visible", display: "block" }}>
      <g stroke={INK} strokeWidth="2.3">
        {behind}
        <ellipse cx="40" cy="91" rx="12" ry="8" fill={SKIN} /><ellipse cx="80" cy="92" rx="12" ry="8" fill={SKIN} />
        <g stroke={INK} transform="rotate(15 40 64)"><ellipse cx="40" cy="64" rx="15" ry="27" fill="#6F8B52" /><ellipse cx="42" cy="64" rx="10" ry="20" fill="#8EA674" strokeWidth="1.8" /></g>
        <ellipse cx="68" cy="69" rx="24" ry="22" fill={SKIN} /><ellipse cx="74" cy="73" rx="13" ry="15" fill="#F4ECD6" strokeWidth="1.8" />
        <ellipse cx="80" cy="37" rx="25" ry="25" fill={SKIN} />{hat}{front}{arm(a)}
      </g>
      <circle cx="89" cy="34" r="3.4" fill={INK} /><circle cx="101.5" cy="33.5" r="2.5" fill={INK} /><circle cx="90.2" cy="32.8" r="1" fill="#fff" />
      <ellipse cx="95" cy="43" rx="4.5" ry="2.6" fill={ORANGE} opacity=".55" /><path d="M91,46 q4,3.5 8,0" fill="none" stroke={INK} strokeWidth="2" strokeLinecap="round" />
    </svg>
  );
}
