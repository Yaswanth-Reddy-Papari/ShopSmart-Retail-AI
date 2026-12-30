"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import AeroShards from "./vendor/AeroShards.jsx";
import { useTheme } from "./ThemeProvider";

interface Shard {
  hx: number;
  hy: number;
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  ox: number;
  oy: number;
  ovx: number;
  ovy: number;
  size: number;
  angle: number;
  spin: number;
  aspect: number;
  accent: boolean;
  alpha: number;
}

interface DustParticle {
  x: number;
  y: number;
  vx: number;
  vy: number;
  size: number;
  life: number;
  maxLife: number;
  accent: boolean;
}

function hexToRgba(hex: string, alpha: number): string {
  const clean = hex.replace("#", "");
  const full = clean.length === 3 ? clean.split("").map((c) => c + c).join("") : clean;
  const num = parseInt(full, 16);
  return `rgba(${(num >> 16) & 255}, ${(num >> 8) & 255}, ${num & 255}, ${alpha})`;
}

/**
 * Graceful Canvas2D diamond/shard fallback used only when WebGPU or a GPU adapter
 * is unavailable or errors. Shares increased density and smooth cursor-following
 * attraction + trailing crystalline particles.
 */
function FallbackCanvasShards({
  shardHex,
  accentHex,
  paused,
}: {
  shardHex: string;
  accentHex: string;
  paused: boolean;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const colorsRef = useRef({ shard: shardHex, accent: accentHex });
  useEffect(() => {
    colorsRef.current = { shard: shardHex, accent: accentHex };
  }, [shardHex, accentHex]);

  useEffect(() => {
    if (paused) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let w = window.innerWidth;
    let h = window.innerHeight;
    const resize = () => {
      w = window.innerWidth;
      h = window.innerHeight;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    resize();

    const shardCount = w >= 1280 ? 148 : w >= 768 ? 105 : 68;
    const shards: Shard[] = Array.from({ length: shardCount }, (_, i) => {
      const z = 0.22 + Math.random() * 0.78;
      const x = Math.random() * w;
      const y = Math.random() * h;
      return {
        hx: x,
        hy: y,
        x,
        y,
        z,
        vx: (Math.random() - 0.5) * 0.24 * z,
        vy: (Math.random() - 0.5) * 0.18 * z - 0.04 * z,
        ox: 0,
        oy: 0,
        ovx: 0,
        ovy: 0,
        size: (11 + Math.random() * 28) * (0.42 + z * 0.68),
        angle: Math.random() * Math.PI * 2,
        spin: (Math.random() - 0.5) * 0.0045,
        aspect: 0.34 + Math.random() * 0.28,
        accent: i % 4 === 0,
        alpha: 0.16 + z * 0.26,
      };
    });

    const pointer = { x: w * 0.5, y: h * 0.5, vx: 0, vy: 0, inside: false, active: 0 };
    const dust: DustParticle[] = [];

    const onMove = (e: PointerEvent) => {
      if (pointer.inside) {
        pointer.vx = e.clientX - pointer.x;
        pointer.vy = e.clientY - pointer.y;
      }
      pointer.x = e.clientX;
      pointer.y = e.clientY;
      pointer.inside = true;
      const speed = Math.hypot(pointer.vx, pointer.vy);
      if (speed > 2.5 && dust.length < 48) {
        dust.push({
          x: e.clientX + (Math.random() - 0.5) * 20,
          y: e.clientY + (Math.random() - 0.5) * 20,
          vx: -pointer.vx * 0.08 + (Math.random() - 0.5) * 0.4,
          vy: -pointer.vy * 0.08 + (Math.random() - 0.5) * 0.4,
          size: 2.2 + Math.random() * 3.8,
          life: 0,
          maxLife: 38 + Math.random() * 28,
          accent: Math.random() > 0.35,
        });
      }
    };
    const onLeave = () => {
      pointer.inside = false;
    };

    window.addEventListener("pointermove", onMove, { passive: true });
    document.documentElement.addEventListener("pointerleave", onLeave);

    let raf = 0;
    const tick = () => {
      raf = requestAnimationFrame(tick);
      if (document.hidden) return;
      ctx.clearRect(0, 0, w, h);

      pointer.active += ((pointer.inside ? 1 : 0) - pointer.active) * 0.08;
      pointer.vx *= 0.88;
      pointer.vy *= 0.88;

      const { shard, accent } = colorsRef.current;
      const reach = w >= 1024 ? 260 : 180;

      for (const s of shards) {
        s.hx += s.vx;
        s.hy += s.vy;
        s.angle += s.spin;
        if (s.hx < -80) s.hx = w + 70;
        if (s.hx > w + 80) s.hx = -70;
        if (s.hy < -80) s.hy = h + 70;
        if (s.hy > h + 80) s.hy = -70;

        // Smooth attraction + directional slipstream toward cursor
        let fx = -s.ox * 0.045;
        let fy = -s.oy * 0.045;
        let extraGlow = 0;
        if (pointer.active > 0.02) {
          const px = s.hx + s.ox;
          const py = s.hy + s.oy;
          const dx = pointer.x - px;
          const dy = pointer.y - py;
          const dist = Math.hypot(dx, dy);
          if (dist < reach && dist > 1) {
            const falloff = Math.exp(-(dist * dist) / (reach * reach * 0.42)) * pointer.active;
            const pull = falloff * (0.28 + s.z * 0.55);
            fx += (dx / dist) * pull * 3.6 + pointer.vx * falloff * 0.045;
            fy += (dy / dist) * pull * 3.6 + pointer.vy * falloff * 0.045;
            extraGlow = falloff;
          }
        }
        s.ovx = (s.ovx + fx) * 0.86;
        s.ovy = (s.ovy + fy) * 0.86;
        s.ox = Math.max(-96, Math.min(96, s.ox + s.ovx));
        s.oy = Math.max(-96, Math.min(96, s.oy + s.ovy));

        s.x = s.hx + s.ox;
        s.y = s.hy + s.oy;

        ctx.save();
        ctx.translate(s.x, s.y);
        ctx.rotate(s.angle + extraGlow * 0.35);
        const hw = s.size;
        const hh = s.size * s.aspect;
        ctx.beginPath();
        ctx.moveTo(-hw, 0);
        ctx.lineTo(-hw * 0.1, -hh);
        ctx.lineTo(hw, 0);
        ctx.lineTo(hw * 0.1, hh);
        ctx.closePath();

        const g = ctx.createLinearGradient(-hw, -hh, hw, hh);
        const baseAlpha = Math.min(0.75, s.alpha + extraGlow * 0.24);
        g.addColorStop(0, hexToRgba(s.accent ? accent : shard, baseAlpha * 0.82));
        g.addColorStop(1, hexToRgba(accent, s.accent ? 0.1 + extraGlow * 0.2 : 0.14 + extraGlow * 0.18));
        ctx.fillStyle = g;
        ctx.fill();
        ctx.strokeStyle = hexToRgba(
          s.accent || extraGlow > 0.2 ? accent : "#ffffff",
          s.accent ? 0.32 + extraGlow * 0.32 : 0.12 + extraGlow * 0.26
        );
        ctx.lineWidth = 0.8 + extraGlow * 0.45;
        ctx.stroke();
        ctx.restore();
      }

      // Draw tiny fading trailing diamond particles
      for (let i = dust.length - 1; i >= 0; i--) {
        const d = dust[i];
        d.life++;
        if (d.life >= d.maxLife) {
          dust.splice(i, 1);
          continue;
        }
        d.x += d.vx;
        d.y += d.vy;
        const p = 1 - d.life / d.maxLife;
        ctx.save();
        ctx.translate(d.x, d.y);
        ctx.rotate(Math.PI / 4 + d.life * 0.03);
        const r = d.size * (0.4 + p * 0.6);
        ctx.fillStyle = hexToRgba(d.accent ? accent : "#ffffff", p * 0.42);
        ctx.fillRect(-r / 2, -r / 2, r, r);
        ctx.restore();
      }
    };
    tick();

    window.addEventListener("resize", resize);
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("resize", resize);
      window.removeEventListener("pointermove", onMove);
      document.documentElement.removeEventListener("pointerleave", onLeave);
    };
  }, [paused]);

  return <canvas ref={canvasRef} className="block h-full w-full opacity-95" />;
}

/**
 * Persistent global background integrating the ORIGINAL supplied AeroShards (vgpu WebGPU)
 * component with higher adaptive diamond density and smooth cursor-following attraction,
 * falling back cleanly to Canvas2D if WebGPU / a GPU adapter is unavailable.
 */
export function AmbientBackground() {
  const { theme, reducedMotion } = useTheme();
  const [useFallback, setUseFallback] = useState(false);
  const [docHidden, setDocHidden] = useState(false);
  const [mounted, setMounted] = useState(false);
  const [shardCount, setShardCount] = useState(1500);

  useEffect(() => {
    setMounted(true);
    const cores = navigator.hardwareConcurrency || 4;
    const vw = window.innerWidth;
    setShardCount(vw >= 1280 && cores >= 4 ? 1650 : vw >= 768 ? 1300 : 750);
    if (typeof navigator === "undefined" || !("gpu" in navigator) || !navigator.gpu) {
      setUseFallback(true);
    }
    const onVis = () => setDocHidden(document.hidden);
    document.addEventListener("visibilitychange", onVis);
    return () => document.removeEventListener("visibilitychange", onVis);
  }, []);

  const handleWebGpuError = useCallback(() => {
    setUseFallback(true);
  }, []);

  const aeroShardColor =
    theme.id === "midnight-amethyst" ? "#896ABD" : theme.vars.shardColor;
  const aeroAccentColor =
    theme.id === "midnight-amethyst" ? "#A855F7" : theme.vars.shardAccent;

  return (
    <div
      className="pointer-events-none fixed inset-0 z-0 overflow-hidden"
      aria-hidden="true"
      data-bg-engine={!mounted ? "static" : useFallback || reducedMotion ? "fallback-canvas2d" : "aeroshards-webgpu"}
      style={{
        background: `
          radial-gradient(62% 52% at 14% 12%, color-mix(in srgb, var(--shard-accent) 18%, transparent) 0%, transparent 70%),
          radial-gradient(50% 48% at 88% 18%, color-mix(in srgb, var(--shard-color) 42%, transparent) 0%, transparent 72%),
          radial-gradient(60% 55% at 72% 88%, color-mix(in srgb, var(--shard-accent) 14%, transparent) 0%, transparent 70%),
          linear-gradient(160deg, var(--background) 0%, var(--background-secondary) 52%, var(--background) 100%)
        `,
      }}
    >
      {mounted && !reducedMotion && !useFallback && (
        <AeroShards
          shardColor={aeroShardColor}
          accentColor={aeroAccentColor}
          backgroundColor="transparent"
          lightMode={false}
          placement="full"
          material="glass"
          markers="plus"
          count={shardCount}
          depthOfField={0.75}
          vignette={0.3}
          glow={0.38}
          speed={0.62}
          mouseInteraction
          mouseStrength={0.55}
          attractCursor
          parallax={0.28}
          pulseOnClick
          holdToGather
          paused={docHidden}
          dpr={1.75}
          onError={handleWebGpuError}
          className="h-full w-full"
        />
      )}

      {mounted && !reducedMotion && useFallback && (
        <FallbackCanvasShards
          shardHex={theme.vars.shardColor}
          accentHex={theme.vars.shardAccent}
          paused={docHidden}
        />
      )}

      <div
        className="absolute inset-0"
        style={{
          background:
            "radial-gradient(circle at 50% 46%, transparent 38%, rgba(0, 0, 0, 0.36) 100%)",
        }}
      />
    </div>
  );
}
