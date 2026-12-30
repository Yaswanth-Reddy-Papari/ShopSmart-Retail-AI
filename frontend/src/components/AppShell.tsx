"use client";

import { useEffect, useState } from "react";
import { AmbientBackground } from "./AmbientBackground";
import { ArcCursorLayer } from "./ArcCursorLayer";
import { MorphingSidebar } from "./MorphingSidebar";

const PIN_KEY = "shopsmart-sidebar-pinned";

export function AppShell({ children }: { children: React.ReactNode }) {
  const [pinned, setPinned] = useState(true);
  const [hovered, setHovered] = useState(false);

  useEffect(() => {
    try {
      const saved = window.localStorage.getItem(PIN_KEY);
      if (saved === "false") setPinned(false);
    } catch {
      // ignore
    }
  }, []);

  const expanded = pinned || hovered;

  return (
    <div className="relative min-h-screen bg-[var(--background)] text-[var(--foreground)]">
      {/* Persistent AeroShards-inspired ambient glass background (never remounts across routes) */}
      <AmbientBackground />

      {/* Persistent subtle cursor glow fallback (official Arc Cursor requires REACTBITS_LICENSE_KEY) */}
      <ArcCursorLayer />

      {/* Floating morphing glass navigation dock */}
      <MorphingSidebar
        expanded={expanded}
        pinned={pinned}
        onPinnedChange={setPinned}
        onHoverChange={setHovered}
      />

      {/* Main content workspace with smooth margin sync on desktop */}
      <main
        className={`relative z-20 min-w-0 px-3 pb-10 pt-2 transition-[padding-left] duration-300 sm:px-5 lg:pt-6 lg:pr-7 ${
          expanded ? "lg:pl-[308px]" : "lg:pl-[116px]"
        }`}
      >
        <div className="mx-auto w-full min-w-0 max-w-[1280px]">{children}</div>
      </main>
    </div>
  );
}
